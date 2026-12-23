#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
删除包含"Unknown tool"、"官方API报错"或"tool_code"的JSON文件
"""

import json
import os
import glob
from typing import List, Tuple

def check_error_keywords_in_json(file_path: str) -> Tuple[bool, str]:
    """
    检查JSON文件中是否包含"Unknown tool"、"官方API报错"或"tool_code"
    
    Args:
        file_path: JSON文件路径
        
    Returns:
        tuple: (has_error, error_msg)
        has_error: 是否包含错误关键词
        error_msg: 错误信息或None
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 将整个JSON对象转换为字符串进行搜索
        json_str = json.dumps(data, ensure_ascii=False)
        
        # 检查是否包含错误关键词
        has_unknown_tool = "Unknown tool" in json_str
        has_api_error = "官方API报错" in json_str
        has_tool_code = "tool_code" in json_str
        
        # 收集所有匹配的错误关键词
        error_keywords = []
        if has_unknown_tool:
            error_keywords.append("Unknown tool")
        if has_api_error:
            error_keywords.append("官方API报错")
        if has_tool_code:
            error_keywords.append("tool_code")
        
        if error_keywords:
            error_msg = "包含'" + "'、'".join(error_keywords) + "'"
            return True, error_msg
        else:
            return False, None
            
    except json.JSONDecodeError as e:
        return False, f"JSON解析错误: {str(e)}"
    except Exception as e:
        return False, f"处理文件时出错: {str(e)}"

def main():
    import sys
    
    # 从命令行参数获取目标目录
    if len(sys.argv) > 1:
        target_dir = sys.argv[1]
    else:
        print("用法: python3 delete_error_files.py <target_dir>", file=sys.stderr)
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
    files_with_errors = 0
    files_without_errors = 0
    error_files = []
    files_to_delete = []
    
    # 遍历所有JSON文件
    for file_path in sorted(json_files):
        filename = os.path.basename(file_path)
        has_error, error_msg = check_error_keywords_in_json(file_path)
        
        if has_error:
            print(f"❌ {filename}: {error_msg}")
            files_with_errors += 1
            files_to_delete.append(file_path)
        elif error_msg and "JSON解析错误" in error_msg:
            print(f"⚠️  {filename}: {error_msg}")
            error_files.append((filename, error_msg))
        else:
            print(f"✅ {filename}: 正常")
            files_without_errors += 1
    
    print("=" * 80)
    print("统计结果:")
    print(f"总文件数: {total_files}")
    print(f"包含错误关键词的文件: {files_with_errors}")
    print(f"正常文件: {files_without_errors}")
    if error_files:
        print(f"JSON解析错误的文件: {len(error_files)}")
    
    # 显示包含错误关键词的文件详情
    if files_with_errors > 0:
        print("\n包含错误关键词的文件:")
        for file_path in files_to_delete:
            filename = os.path.basename(file_path)
            has_error, error_msg = check_error_keywords_in_json(file_path)
            if has_error:
                print(f"  - {filename}: {error_msg}")
    
    # 显示JSON解析错误的文件
    if error_files:
        print("\nJSON解析错误的文件:")
        for filename, error_msg in error_files:
            print(f"  - {filename}: {error_msg}")
    
    # 删除包含错误关键词的文件
    if files_to_delete:
        print("\n" + "=" * 80)
        print("开始删除包含错误关键词的文件...")
        print("=" * 80)
        
        deleted_count = 0
        failed_count = 0
        
        for file_path in files_to_delete:
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    filename = os.path.basename(file_path)
                    print(f"🗑️  已删除: {filename}")
                    deleted_count += 1
                else:
                    filename = os.path.basename(file_path)
                    print(f"⚠️  文件不存在，跳过: {filename}")
            except Exception as e:
                filename = os.path.basename(file_path)
                print(f"❌ 删除失败 {filename}: {str(e)}")
                failed_count += 1
        
        print("\n" + "=" * 80)
        print("删除操作完成:")
        print(f"成功删除文件数: {deleted_count}")
        print(f"删除失败文件数: {failed_count}")
        print(f"剩余文件数: {total_files - deleted_count}")
        print("=" * 80)
    else:
        print("\n没有需要删除的文件。")

if __name__ == "__main__":
    main()

