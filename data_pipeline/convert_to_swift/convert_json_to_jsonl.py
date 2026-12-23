#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将文件夹中的JSON文件转换为JSONL格式
"""

import json
import os
import sys
import re
from pathlib import Path
from urllib.parse import urlparse
import urllib.request
import hashlib
import urllib.error


def extract_filename_without_ext(filepath):
    """从文件路径中提取文件名（不含扩展名）"""
    return Path(filepath).stem


def download_image(url, download_dir, base_dir):
    """
    下载图片到指定目录，如果文件已存在则跳过
    支持代理轮换重试：先尝试使用代理（重试3次），失败后尝试不使用代理（重试3次）
    返回相对于base_dir的相对路径
    """
    # 确保下载目录存在
    os.makedirs(download_dir, exist_ok=True)
    
    # 从URL中提取文件名
    parsed = urlparse(url)
    filename = os.path.basename(parsed.path)
    
    # 如果文件名为空，使用URL的hash作为文件名
    if not filename or '.' not in filename:
        url_hash = hashlib.md5(url.encode('utf-8')).hexdigest()
        filename = f"{url_hash}.jpg"
    
    # 构建本地文件路径
    local_file_path = os.path.join(download_dir, filename)
    
    # 如果文件已存在，直接返回相对路径
    if os.path.exists(local_file_path):
        relative_path = os.path.relpath(local_file_path, base_dir)
        return relative_path
    
    # 可选代理配置（通过环境变量 IMAGE_PROXY 开启，默认直连）
    proxy_url = os.environ.get("IMAGE_PROXY", "")
    try_strategies = ([(True, "使用代理"), (False, "不使用代理")] if proxy_url else [(False, "直连")])
    
    # 每个策略最多重试3次
    max_retries = 3
    last_error = None
    
    for use_proxy, description in try_strategies:
        # 对当前策略重试最多3次
        for attempt in range(1, max_retries + 1):
            try:
                # 根据策略创建opener
                if use_proxy:
                    # 使用代理
                    proxy_handler = urllib.request.ProxyHandler({
                        'http': proxy_url,
                        'https': proxy_url
                    })
                    opener = urllib.request.build_opener(proxy_handler)
                else:
                    # 不使用代理，使用空的ProxyHandler
                    proxy_handler = urllib.request.ProxyHandler({})
                    opener = urllib.request.build_opener(proxy_handler)
                
                # 下载文件
                with opener.open(url) as response:
                    with open(local_file_path, 'wb') as out_file:
                        out_file.write(response.read())
                
                # 计算相对于base_dir的相对路径
                relative_path = os.path.relpath(local_file_path, base_dir)
                return relative_path
            
            except (urllib.error.URLError, urllib.error.HTTPError, Exception) as e:
                last_error = e
                # 如果文件被部分下载，删除它
                if os.path.exists(local_file_path):
                    try:
                        os.remove(local_file_path)
                    except:
                        pass
                
                # 如果不是最后一次尝试，继续重试
                if attempt < max_retries:
                    continue
                else:
                    # 当前策略的所有尝试都失败了，尝试下一个策略
                    break
    
    # 所有策略都失败（每个策略尝试了3次，共6次尝试）
    print(f"下载图片失败 {url} (已尝试所有策略，每个策略重试3次，共{len(try_strategies) * max_retries}次): {last_error}", file=sys.stderr)
    return None


def is_image_url(url):
    """
    判断URL是否是图片URL
    通过文件扩展名识别
    """
    if not url or not isinstance(url, str):
        return False
    
    # 常见的图片文件扩展名
    image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.svg', 
                       '.tiff', '.tif', '.ico', '.heic', '.heif']
    
    # 解析URL，获取路径部分
    parsed = urlparse(url)
    path_lower = parsed.path.lower()
    
    # 检查路径是否以图片扩展名结尾
    for ext in image_extensions:
        if path_lower.endswith(ext):
            return True
    
    return False


def is_video_url(url):
    """
    判断URL是否是视频URL
    通过文件扩展名识别
    """
    if not url or not isinstance(url, str):
        return False
    
    # 常见的视频文件扩展名
    video_extensions = ['.mp4', '.avi', '.mov', '.wmv', '.flv', '.mkv', '.webm', 
                       '.m4v', '.mpg', '.mpeg', '.3gp', '.rm', '.rmvb', '.vob']
    
    # 解析URL，获取路径部分
    parsed = urlparse(url)
    path_lower = parsed.path.lower()
    
    # 检查路径是否以视频扩展名结尾
    for ext in video_extensions:
        if path_lower.endswith(ext):
            return True
    
    return False


def url_to_local_path(url, input_folder):
    """
    将URL转换为本地路径
    基于input文件夹路径进行转换
    """
    # 如果URL已经是本地路径，直接返回
    if not url.startswith('http'):
        return url
    
    # 从URL中提取文件名
    parsed = urlparse(url)
    filename = os.path.basename(parsed.path)
    
    # 如果input文件夹存在，尝试在input文件夹中查找
    if input_folder and os.path.exists(input_folder):
        local_path = os.path.join(input_folder, filename)
        if os.path.exists(local_path):
            return local_path
    
    # 如果找不到，返回文件名
    return filename


def convert_single_quotes_to_double_quotes(text):
    """
    将文本中 <tool_call> 和 <tool_response> 标签内的单引号 JSON 转换为双引号 JSON
    
    Args:
        text: 要处理的文本
        
    Returns:
        处理后的文本
    """
    if not text or not isinstance(text, str):
        return text
    
    # 匹配 <tool_call>...</tool_call> 和 <tool_response>...</tool_response> 标签
    # 分别处理两种标签
    patterns = [
        (r'(<tool_call>)(.*?)(</tool_call>)', 'tool_call'),
        (r'(<tool_response>)(.*?)(</tool_response>)', 'tool_response')
    ]
    
    result = text
    for pattern, tag_name in patterns:
        def replace_json(match):
            tag_start = match.group(1)
            json_content = match.group(2)
            tag_end = match.group(3)
            
            # 尝试将单引号 JSON 转换为双引号 JSON
            try:
                # 使用 ast.literal_eval 安全地解析单引号字符串表示的字典
                import ast
                # 尝试解析为 Python 对象
                try:
                    obj = ast.literal_eval(json_content)
                    # 转换为 JSON 字符串（使用双引号）
                    # 注意：json.dumps() 返回的字符串中的双引号是普通双引号
                    # 当整个消息对象被序列化时，json.dumps() 会自动转义这些双引号为 \"
                    json_str = json.dumps(obj, ensure_ascii=False)
                    return tag_start + json_str + tag_end
                except (ValueError, SyntaxError):
                    # 如果解析失败，尝试使用 json_repair 修复
                    try:
                        import json_repair
                        # 先尝试修复可能的 JSON 问题
                        repaired = json_repair.repair_json(json_content)
                        obj = json.loads(repaired)
                        json_str = json.dumps(obj, ensure_ascii=False)
                        return tag_start + json_str + tag_end
                    except:
                        # 如果都失败了，返回原内容
                        return match.group(0)
            except Exception:
                # 如果转换失败，返回原内容
                return match.group(0)
        
        # 替换所有匹配的内容
        result = re.sub(pattern, replace_json, result, flags=re.DOTALL)
    
    return result


def process_urls_in_text(text, download_dir=None, base_dir=None):
    """
    处理文本中的URL，下载图片并在图片URL前加上<image>标签
    
    Args:
        text: 要处理的文本
        download_dir: 图片下载目录
        base_dir: 基础目录（用于计算相对路径）
        
    Returns:
        tuple: (processed_text, matched_urls, should_skip, offending_urls)
        processed_text: 处理后的文本
        matched_urls: 匹配到的图片URL列表（相对路径）
        should_skip: 是否应该跳过这个JSON（如果包含非图片URL）
        offending_urls: 被判定为非图片的URL列表（用于调试，仅当 should_skip 时非空）
    """
    if not text or not isinstance(text, str):
        return text, [], False, []
    
    # 改进的URL匹配模式，能够正确处理JSON字符串中的URL
    # 只匹配ASCII可打印字符（URL不应包含非ASCII字符如中文标点），排除空白、引号、逗号、括号等分隔符
    url_pattern = r'(https?://[^\s;\'",\)\]\}\\<>\x00-\x1f\x7f-\uffff]+)'
    url_matches = list(re.finditer(url_pattern, text))
    
    if not url_matches:
        return text, [], False, []
    
    # 收集所有匹配到的URL，并清理可能的尾随字符
    urls = []
    url_info = []  # 存储 (start, end, original_url, cleaned_url, is_image)
    
    for match in url_matches:
        original_url = match.group(0)
        # 清理URL：去除尾随的引号、逗号、右括号、反斜杠、尖括号等字符
        cleaned_url = original_url.rstrip("'\"\",)]}\\<>")
        # 如果清理后的URL不再以http开头，说明清理过度了，使用原始URL
        if not cleaned_url.startswith('http'):
            cleaned_url = original_url
        
        is_img = is_image_url(cleaned_url)
        urls.append(cleaned_url)
        url_info.append((match.start(), match.end(), original_url, cleaned_url, is_img))
    
    # 检查是否有非图片URL（如视频URL），收集所有触发的 URL 便于打印
    offending_urls = []
    for url in urls:
        if is_video_url(url) or (not is_image_url(url) and url.startswith('http')):
            offending_urls.append(url)
    if offending_urls:
        return None, [], True, offending_urls
    
    # 只处理图片URL
    image_urls = [url for url in urls if is_image_url(url)]
    matched_urls = []
    
    # 如果提供了下载目录，则下载图片
    if download_dir and base_dir and image_urls:
        for url in image_urls:
            relative_path = download_image(url, download_dir, base_dir)
            if relative_path:
                matched_urls.append(relative_path)
    
    # 只对图片URL前加上<image>标签
    # 从后往前替换，避免位置偏移问题
    processed_text = text
    for start, end, original_url, cleaned_url, is_img in reversed(url_info):
        if is_img:
            # 如果清理后的URL长度不同，说明有尾随字符被清理了，需要调整end位置
            if len(cleaned_url) != len(original_url):
                # 计算清理后的URL的实际结束位置
                actual_end = start + len(cleaned_url)
            else:
                actual_end = end
            # 替换原始URL为带<image>标签的清理后的URL
            processed_text = processed_text[:start] + f'<image>{cleaned_url}' + processed_text[actual_end:]
    
    return processed_text, matched_urls, False, []


def process_messages(messages, input_folder, system_content_replace=None, download_dir=None, base_dir=None):
    """处理messages列表，返回处理后的messages、匹配到的URL列表、以及若跳过时的非图片URL列表"""
    processed_messages = []
    matched_urls = []  # 存储第二个message中匹配到的URL
    
    for idx, msg in enumerate(messages):
        role = msg.get("role", "")
        content = msg.get("content", [])
        
        if idx == 0:
            # 第一个message: role改为"system"，content取content[0]["text"]
            # 如果提供了system_content_replace，则使用它替换content
            if system_content_replace is not None:
                text_content = system_content_replace
            elif isinstance(content, list) and len(content) > 0:
                text_content = content[0].get("text", "")
            else:
                # 如果content不是列表，直接使用
                text_content = str(content) if content else ""
            
            processed_messages.append({
                "role": "system",
                "content": text_content
            })
        
        elif idx == 1:
            # 第二个message: role保持为"user"，只取content中type为text的text，并在图片url前加上<image>
            if isinstance(content, list):
                text_content = ""
                for item in content:
                    if item.get("type") == "text":
                        text = item.get("text", "")
                        # 使用辅助函数处理URL
                        processed_text, urls_found, should_skip, offending_urls = process_urls_in_text(
                            text, download_dir, base_dir
                        )
                        if should_skip:
                            return None, [], offending_urls
                        
                        # 将匹配到的URL添加到matched_urls
                        matched_urls.extend(urls_found)
                        text_content = processed_text  # 只取第一个text类型的内容
                        break  # 找到text类型后就不再处理其他类型
                
                processed_messages.append({
                    "role": "user",
                    "content": text_content
                })
            else:
                # content不是列表的情况，也需要检查是否有非图片URL
                content_str = str(content) if content else ""
                # 使用辅助函数处理URL
                processed_text, urls_found, should_skip, offending_urls = process_urls_in_text(
                    content_str, download_dir, base_dir
                )
                if should_skip:
                    return None, [], offending_urls
                
                # 将匹配到的URL添加到matched_urls
                matched_urls.extend(urls_found)
                
                processed_messages.append({
                    "role": "user",
                    "content": processed_text
                })
        
        else:
            # 之后的messages
            if role == "assistant":
                # assistant: content换成content[0]["text"]
                if isinstance(content, list) and len(content) > 0:
                    text_content = content[0].get("text", "")
                    # 将 tool_call 和 tool_response 中的单引号 JSON 转换为双引号 JSON
                    text_content = convert_single_quotes_to_double_quotes(text_content)
                    processed_messages.append({
                        "role": "assistant",
                        "content": text_content
                    })
                else:
                    text_content = str(content) if content else ""
                    # 将 tool_call 和 tool_response 中的单引号 JSON 转换为双引号 JSON
                    text_content = convert_single_quotes_to_double_quotes(text_content)
                    processed_messages.append({
                        "role": "assistant",
                        "content": text_content
                    })
            
            elif role == "user":
                # user: 改为tool_response，并处理其中的URL
                if isinstance(content, list) and len(content) > 0:
                    # 尝试提取text内容
                    text_content = content[0].get("text", "")
                    if not text_content:
                        # 如果没有text，尝试转换为JSON字符串
                        text_content = json.dumps(content[0], ensure_ascii=False)
                    
                    # 处理URL
                    processed_text, urls_found, should_skip, offending_urls = process_urls_in_text(
                        text_content, download_dir, base_dir
                    )
                    if should_skip:
                        return None, [], offending_urls
                    
                    # 将 tool_call 和 tool_response 中的单引号 JSON 转换为双引号 JSON
                    processed_text = convert_single_quotes_to_double_quotes(processed_text)
                    
                    # 将匹配到的URL添加到matched_urls
                    matched_urls.extend(urls_found)
                    
                    processed_messages.append({
                        "role": "tool_response",
                        "content": processed_text
                    })
                else:
                    content_str = str(content) if content else ""
                    # 处理URL
                    processed_text, urls_found, should_skip, offending_urls = process_urls_in_text(
                        content_str, download_dir, base_dir
                    )
                    if should_skip:
                        return None, [], offending_urls
                    
                    # 将 tool_call 和 tool_response 中的单引号 JSON 转换为双引号 JSON
                    processed_text = convert_single_quotes_to_double_quotes(processed_text)
                    
                    # 将匹配到的URL添加到matched_urls
                    matched_urls.extend(urls_found)
                    
                    processed_messages.append({
                        "role": "tool_response",
                        "content": processed_text
                    })
            
            else:
                # 其他role保持不变，但如果role是tool_response，也需要处理URL
                if isinstance(content, list) and len(content) > 0:
                    text_content = content[0].get("text", "")
                    # 如果role是tool_response，处理URL
                    if role == "tool_response":
                        processed_text, urls_found, should_skip, offending_urls = process_urls_in_text(
                            text_content, download_dir, base_dir
                        )
                        if should_skip:
                            return None, [], offending_urls
                        matched_urls.extend(urls_found)
                        text_content = processed_text
                    
                    # 将 tool_call 和 tool_response 中的单引号 JSON 转换为双引号 JSON
                    text_content = convert_single_quotes_to_double_quotes(text_content)
                    
                    processed_messages.append({
                        "role": role,
                        "content": text_content
                    })
                else:
                    content_str = str(content) if content else ""
                    # 如果role是tool_response，处理URL
                    if role == "tool_response":
                        processed_text, urls_found, should_skip, offending_urls = process_urls_in_text(
                            content_str, download_dir, base_dir
                        )
                        if should_skip:
                            return None, [], offending_urls
                        matched_urls.extend(urls_found)
                        content_str = processed_text
                    
                    # 将 tool_call 和 tool_response 中的单引号 JSON 转换为双引号 JSON
                    content_str = convert_single_quotes_to_double_quotes(content_str)
                    
                    processed_messages.append({
                        "role": role,
                        "content": content_str
                    })
    
    return processed_messages, matched_urls, []


def process_json_file(json_file_path, input_folder, system_content_replace=None, download_dir=None, base_dir=None, tools_list=None):
    """处理单个JSON文件"""
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 检查JSON文件中是否包含"官方API报错"字眼
        data_str = json.dumps(data, ensure_ascii=False)
        if "官方API报错" in data_str:
            print(f"跳过文件 {os.path.basename(json_file_path)}: 包含\"官方API报错\"字眼", file=sys.stderr)
            return None
        
        # 1. 根据json文件名设置session_id
        session_id = extract_filename_without_ext(json_file_path)
        
        # 2. 将tools列表转换成json字符串
        # 如果提供了tools_list，使用它；否则使用原始JSON文件中的tools
        if tools_list is not None:
            tools_str = json.dumps(tools_list, ensure_ascii=False)
        else:
            tools_str = json.dumps(data.get("tools", []), ensure_ascii=False)
        
        # 3-6. 处理messages，同时下载匹配到的URL
        processed_messages, matched_urls, offending_urls = process_messages(
            data.get("messages", []), 
            input_folder, 
            system_content_replace,
            download_dir=download_dir,
            base_dir=base_dir
        )
        
        # 如果processed_messages为None，说明user message中有非图片URL，跳过这个JSON
        if processed_messages is None:
            print(f"跳过文件 {os.path.basename(json_file_path)}: message中包含非图片URL（如视频URL）", file=sys.stderr)
            if offending_urls:
                for u in offending_urls:
                    print(f"  非图片URL: {u}", file=sys.stderr)
                    print(f"  repr:      {repr(u)}", file=sys.stderr)
                    print(f"  is_image={is_image_url(u)}, is_video={is_video_url(u)}, path={urlparse(u).path[-40:]}", file=sys.stderr)
            return None
        
        # 7. 处理images, videos, audios
        # 使用从第二个message中匹配并下载的URL作为images
        processed_images = matched_urls
        
        # 如果images列表为空，填充默认值
        if not processed_images:
            processed_images = ["datas/default.jpeg"]
        
        # videos统一使用固定值
        videos = ["datas/default.mp4"]
        
        # audios统一使用固定值
        audios = ["datas/default.mp3"]
        
        # 构建输出数据
        output_data = {
            "session_id": session_id,
            "tools": tools_str,
            "messages": processed_messages,
            "images": processed_images,
            "videos": videos,
            "audios": audios
        }
        
        return output_data
    
    except Exception as e:
        print(f"处理文件 {json_file_path} 时出错: {e}", file=sys.stderr)
        return None


def main():
    default_folder_path = os.environ.get("INPUT_TRAJ_DIR", "./trajectories")
    
    # 支持两种调用方式：
    # 1. python convert_json_to_jsonl.py <输出jsonl文件路径> [system_content文件路径] [tools文件路径] - 使用默认输入文件夹
    # 2. python convert_json_to_jsonl.py <文件夹路径> <输出jsonl文件路径> [system_content文件路径] [tools文件路径] - 指定输入文件夹
    if len(sys.argv) < 2:
        print("用法: python convert_json_to_jsonl.py <输出jsonl文件路径> [system_content文件路径] [tools文件路径]", file=sys.stderr)
        print("或者: python convert_json_to_jsonl.py <文件夹路径> <输出jsonl文件路径> [system_content文件路径] [tools文件路径]", file=sys.stderr)
        sys.exit(1)
    elif len(sys.argv) == 2:
        # 只有一个参数，应该是输出文件路径，使用默认输入文件夹
        folder_path = default_folder_path
        output_jsonl_path = sys.argv[1]
        system_content_file = None
        tools_file = None
    elif len(sys.argv) >= 3:
        # 检查第一个参数是否是目录（存在且是目录）
        if os.path.isdir(sys.argv[1]):
            # 第一个参数是文件夹路径
            folder_path = sys.argv[1]
            output_jsonl_path = sys.argv[2]
            system_content_file = sys.argv[3] if len(sys.argv) >= 4 else None
            tools_file = sys.argv[4] if len(sys.argv) >= 5 else None
        else:
            # 第一个参数不是文件夹，应该是输出文件路径，使用默认输入文件夹
            folder_path = default_folder_path
            output_jsonl_path = sys.argv[1]
            system_content_file = sys.argv[2] if len(sys.argv) >= 3 else None
            tools_file = sys.argv[3] if len(sys.argv) >= 4 else None
    
    if not os.path.isdir(folder_path):
        print(f"错误: {folder_path} 不是一个有效的文件夹", file=sys.stderr)
        sys.exit(1)
    
    # 读取system_content文件内容（如果提供了）
    system_content_replace = None
    if system_content_file:
        if not os.path.isfile(system_content_file):
            print(f"警告: {system_content_file} 文件不存在，将使用原始content", file=sys.stderr)
        else:
            try:
                with open(system_content_file, 'r', encoding='utf-8') as f:
                    system_content_replace = f.read()
                print(f"已读取system_content文件: {system_content_file}")
            except Exception as e:
                print(f"警告: 读取system_content文件失败: {e}，将使用原始content", file=sys.stderr)
    
    # 读取tools文件内容（如果提供了）
    tools_list = None
    if tools_file:
        if not os.path.isfile(tools_file):
            print(f"警告: {tools_file} 文件不存在，将使用原始JSON文件中的tools", file=sys.stderr)
        else:
            try:
                with open(tools_file, 'r', encoding='utf-8') as f:
                    tools_data = json.load(f)
                    # 如果JSON文件包含"tools"键，则使用它；否则假设整个文件就是tools列表
                    if isinstance(tools_data, dict) and "tools" in tools_data:
                        tools_list = tools_data["tools"]
                    elif isinstance(tools_data, list):
                        tools_list = tools_data
                    else:
                        print(f"警告: {tools_file} 格式不正确，将使用原始JSON文件中的tools", file=sys.stderr)
                if tools_list:
                    print(f"已读取tools文件: {tools_file}，包含 {len(tools_list)} 个工具")
            except Exception as e:
                print(f"警告: 读取tools文件失败: {e}，将使用原始JSON文件中的tools", file=sys.stderr)
    
    # 获取所有JSON文件
    json_files = []
    for file in os.listdir(folder_path):
        if file.endswith('.json'):
            json_files.append(os.path.join(folder_path, file))
    
    if not json_files:
        print(f"警告: 在 {folder_path} 中没有找到JSON文件", file=sys.stderr)
        return
    
    # 配置下载目录和基础目录（通过环境变量覆盖）
    base_dir = os.environ.get("ROOT_IMAGE_DIR", "./sft_images")
    download_dir = os.environ.get("IMAGE_DOWNLOAD_DIR", os.path.join(base_dir, "images"))
    
    # 处理每个JSON文件并写入JSONL
    # 每处理一条数据就立即保存到磁盘
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    # 以写入模式打开文件（如果文件已存在会被覆盖）
    with open(output_jsonl_path, 'w', encoding='utf-8') as fout:
        for json_file in sorted(json_files):
            try:
                output_data = process_json_file(
                    json_file, 
                    folder_path, 
                    system_content_replace,
                    download_dir=download_dir,
                    base_dir=base_dir,
                    tools_list=tools_list
                )
                if output_data:
                    # 写入数据
                    fout.write(json.dumps(output_data, ensure_ascii=False) + '\n')
                    # 立即刷新到磁盘，确保数据已保存
                    fout.flush()
                    print(f"已处理并保存: {os.path.basename(json_file)}")
                    processed_count += 1
                elif output_data is None:
                    # 被跳过的文件（返回None）
                    skipped_count += 1
                else:
                    # 处理出错的文件（返回False或其他值，虽然当前代码不会返回False）
                    error_count += 1
            except Exception as e:
                print(f"处理文件 {os.path.basename(json_file)} 时出错: {e}", file=sys.stderr)
                error_count += 1
                # 即使出错也继续处理下一个文件
                continue
    
    print(f"\n完成! 共读取 {len(json_files)} 个文件，成功处理 {processed_count} 个，跳过 {skipped_count} 个，错误 {error_count} 个")
    print(f"输出到: {output_jsonl_path}")


if __name__ == "__main__":
    main()

