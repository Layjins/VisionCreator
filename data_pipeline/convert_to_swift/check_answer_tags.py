#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查JSON文件中messages列表最后一个元素的content是否包含<answer>和</answer>标签
"""

import json
import shutil
import os
import glob
from pathlib import Path

def check_answer_tags_in_json(file_path):
    """
    检查单个JSON文件的最后一个消息是否包含<answer>和</answer>标签
    
    Args:
        file_path (str): JSON文件路径
        
    Returns:
        tuple: (has_answer_tags, last_message_content, error_msg)
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 检查是否有messages字段
        if 'messages' not in data:
            return False, None, "没有找到messages字段"
        
        messages = data['messages']
        if not messages:
            return False, None, "messages列表为空"
        
        # 获取最后一个消息
        last_message = messages[-1]
        
        # 检查是否有content字段
        if 'content' not in last_message:
            return False, None, "最后一个消息没有content字段"
        
        content = last_message['content']
        
        # 如果content是字符串
        if isinstance(content, str):
            has_answer_tags = '<answer>' in content and '</answer>' in content
            return has_answer_tags, content, None
        
        # 如果content是列表（包含多个部分）
        elif isinstance(content, list):
            # 将所有文本部分合并
            full_content = ""
            for item in content:
                if isinstance(item, dict) and 'text' in item:
                    full_content += item['text']
                elif isinstance(item, str):
                    full_content += item
            
            has_answer_tags = '<answer>' in full_content and '</answer>' in full_content
            return has_answer_tags, full_content, None
        
        else:
            return False, None, f"content字段类型不支持: {type(content)}"
            
    except json.JSONDecodeError as e:
        return False, None, f"JSON解析错误: {str(e)}"
    except Exception as e:
        return False, None, f"处理文件时出错: {str(e)}"

def main():
    import sys
    
    # 从命令行参数获取目标目录
    if len(sys.argv) > 1:
        target_dir = sys.argv[1]
    else:
        print("用法: python3 check_answer_tags.py <input_dir> [output_dir]", file=sys.stderr)
        sys.exit(1)
    
    if not os.path.isdir(target_dir):
        print(f"错误: {target_dir} 不是一个有效的文件夹", file=sys.stderr)
        sys.exit(1)
    
    # 获取所有JSON文件
    json_files = glob.glob(os.path.join(target_dir, "*.json"))
    
    if not json_files:
        print(f"在目录 {target_dir} 中没有找到JSON文件")
        return
    
    print(f"找到 {len(json_files)} 个JSON文件")
    print("=" * 80)
    
    # 统计结果
    total_files = len(json_files)
    files_with_answer_tags = 0
    files_without_answer_tags = 0
    error_files = 0
    deleted_files = 0
    
    # 详细结果
    results = []
    files_to_delete = []
    
    for file_path in sorted(json_files):
        filename = os.path.basename(file_path)
        has_answer_tags, content, error_msg = check_answer_tags_in_json(file_path)
        
        if error_msg:
            print(f"❌ {filename}: 错误 - {error_msg}")
            error_files += 1
            results.append((filename, False, error_msg))
            files_to_delete.append(file_path)
        elif has_answer_tags:
            print(f"✅ {filename}: 包含<answer>和</answer>标签")
            files_with_answer_tags += 1
            results.append((filename, True, "包含answer标签"))
        else:
            print(f"❌ {filename}: 不包含<answer>和</answer>标签")
            files_without_answer_tags += 1
            results.append((filename, False, "不包含answer标签"))
            files_to_delete.append(file_path)
    
    print("=" * 80)
    print("统计结果:")
    print(f"总文件数: {total_files}")
    print(f"包含<answer>和</answer>标签的文件: {files_with_answer_tags}")
    print(f"不包含<answer>和</answer>标签的文件: {files_without_answer_tags}")
    print(f"处理错误的文件: {error_files}")
    print(f"包含标签的比例: {files_with_answer_tags/total_files*100:.1f}%")
    
    # 显示不包含标签的文件详情
    if files_without_answer_tags > 0:
        print("\n不包含<answer>和</answer>标签的文件:")
        for filename, has_tags, reason in results:
            if not has_tags and "不包含answer标签" in reason:
                print(f"  - {filename}")
    
    # 显示处理错误的文件
    if error_files > 0:
        print("\n处理错误的文件:")
        for filename, has_tags, reason in results:
            if "错误" in reason:
                print(f"  - {filename}: {reason}")
    
    # 复制包含answer标签的文件到输出文件夹
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        files_to_copy = []
        for filename, has_tags, reason in results:
            if has_tags:
                file_path = os.path.join(target_dir, filename)
                files_to_copy.append((file_path, filename))
        
        if files_to_copy:
            print("\n" + "=" * 80)
            print(f"开始复制包含<answer>标签的文件到输出文件夹: {output_dir}")
            print("=" * 80)
            
            copied_files = 0
            for file_path, filename in files_to_copy:
                try:
                    dest_path = os.path.join(output_dir, filename)
                    shutil.copy2(file_path, dest_path)
                    print(f"✅ 已复制: {filename}")
                    copied_files += 1
                except Exception as e:
                    print(f"❌ 复制失败 {filename}: {str(e)}")
            
            print("\n" + "=" * 80)
            print("复制操作完成:")
            print(f"成功复制文件数: {copied_files}")
            print(f"输出文件夹: {output_dir}")
            print("=" * 80)
        else:
            print("\n没有包含<answer>标签的文件需要复制。")
    else:
        print("\n未指定输出文件夹，跳过复制操作。")

if __name__ == "__main__":
    main()
