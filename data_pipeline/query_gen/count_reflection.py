#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计JSONL文件或文件夹中JSON文件的messages字段中role为"assistant"的消息里出现<reflection>标签的次数分布
"""

import json
import sys
import os
import glob
from collections import Counter
from pathlib import Path


def count_reflection_in_single_json(json_file):
    """
    统计单个JSON文件的messages字段中role为"assistant"的消息里<reflection>标签的出现次数
    
    Args:
        json_file: JSON文件路径
        
    Returns:
        int: <reflection>标签出现次数，如果处理失败返回0
    """
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取messages字段
        messages = data.get('messages', [])
        
        # 只统计role为"assistant"的messages中<reflection>标签的总次数
        total_count = 0
        for message in messages:
            # 只处理role为"assistant"的消息
            if message.get('role') == 'assistant':
                content = message.get('content', [])
                # 处理content可能是列表或字符串的情况
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get('type') == 'text':
                            text = item.get('text', '')
                            if isinstance(text, str):
                                count = text.count('<reflection>')
                                total_count += count
                elif isinstance(content, str):
                    count = content.count('<reflection>')
                    total_count += count
        
        return total_count
    except json.JSONDecodeError as e:
        print(f"警告: {json_file} JSON解析失败: {e}")
        return 0
    except Exception as e:
        print(f"警告: {json_file} 处理失败: {e}")
        return 0


def count_reflection_in_messages(input_path):
    """
    统计JSONL文件或文件夹中JSON文件的messages字段中role为"assistant"的消息里<reflection>标签的出现次数
    
    Args:
        input_path: JSONL文件路径或文件夹路径
        
    Returns:
        list: 每条数据的<reflection>标签出现次数列表
    """
    reflection_counts = []
    input_path = Path(input_path)
    
    if input_path.is_file():
        # 处理JSONL文件
        if input_path.suffix == '.jsonl':
            with open(input_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        data = json.loads(line.strip())
                        
                        # 获取messages字段
                        messages = data.get('messages', [])
                        
                        # 只统计role为"assistant"的messages中<reflection>标签的总次数
                        total_count = 0
                        for message in messages:
                            # 只处理role为"assistant"的消息
                            if message.get('role') == 'assistant':
                                content = message.get('content', '')
                                if isinstance(content, str):
                                    # 统计<reflection>标签的出现次数
                                    count = content.count('<reflection>')
                                    total_count += count
                        
                        reflection_counts.append(total_count)
                        
                    except json.JSONDecodeError as e:
                        print(f"警告: 第{line_num}行JSON解析失败: {e}")
                        continue
                    except Exception as e:
                        print(f"警告: 第{line_num}行处理失败: {e}")
                        continue
        else:
            # 处理单个JSON文件
            count = count_reflection_in_single_json(input_path)
            reflection_counts.append(count)
    elif input_path.is_dir():
        # 处理文件夹
        json_files = glob.glob(str(input_path / "*.json"))
        if not json_files:
            print(f"警告: 文件夹 {input_path} 中没有找到JSON文件")
            return reflection_counts
        
        print(f"找到 {len(json_files)} 个JSON文件")
        for json_file in sorted(json_files):
            count = count_reflection_in_single_json(json_file)
            reflection_counts.append(count)
    else:
        print(f"错误: {input_path} 既不是文件也不是文件夹")
        return reflection_counts
    
    return reflection_counts


def print_distribution(counts):
    """
    打印<reflection>标签次数的分布统计
    
    Args:
        counts: 每条数据的<reflection>标签出现次数列表
    """
    if not counts:
        print("没有数据可统计")
        return
    
    # 统计分布
    distribution = Counter(counts)
    
    # 按次数排序
    sorted_dist = sorted(distribution.items())
    
    total_count = len(counts)
    total_reflections = sum(counts)
    avg_reflections = total_reflections / total_count
    max_count = max(counts)
    min_count = min(counts)
    
    # 按照用户要求的格式输出
    print(f"总数据条数：{total_count}")
    print()
    print(f"总 <reflection> 标签数：{total_reflections}")
    print()
    print(f"平均每条数据：{avg_reflections:.2f} 个标签")
    print()
    print(f"最大次数：{max_count}，最小次数：{min_count}")
    print()
    print("分布情况：")
    print()
    
    # 计算1-4个标签的占比
    count_1 = distribution.get(1, 0)
    count_2 = distribution.get(2, 0)
    count_3 = distribution.get(3, 0)
    count_4 = distribution.get(4, 0)
    
    percentage_1 = (count_1 / total_count) * 100
    percentage_2 = (count_2 / total_count) * 100
    percentage_3 = (count_3 / total_count) * 100
    percentage_4 = (count_4 / total_count) * 100
    
    print(f"{percentage_1:.2f}% 的数据只有 1 个 <reflection> 标签")
    print()
    print(f"{percentage_2:.2f}% 有 2 个")
    print()
    print(f"{percentage_3:.2f}% 有 3 个")
    print()
    print(f"{percentage_4:.2f}% 有 4 个")
    print()
    
    # 计算5次及以上的数据
    count_5plus = sum(num_records for count, num_records in sorted_dist if count >= 5)
    if count_5plus > 0 and max_count >= 5:
        # 找出最大次数的数据条数
        max_count_records = distribution.get(max_count, 0)
        print(f"其余分布在 5-{max_count} 次之间（包括 {max_count_records} 条数据有 {max_count} 个标签）")


def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 count_reflection.py <jsonl_file_or_trajectory_dir>")
        return
    input_path = Path(sys.argv[1])
    
    # 兼容字符串和Path对象两种格式
    if isinstance(input_path, str):
        input_path = Path(input_path)
    elif isinstance(input_path, Path):
        pass  # 已经是Path对象，无需转换
    else:
        print(f"错误: 不支持的路径类型: {type(input_path)}")
        return
    
    # 如果路径不是绝对路径，则相对于脚本所在目录
    if not input_path.is_absolute():
        input_path = Path(__file__).parent / input_path
    
    if not input_path.exists():
        print(f"错误: 路径不存在: {input_path}")
        return
    
    # 自动识别是文件还是文件夹
    if input_path.is_file():
        print(f"正在读取文件: {input_path}")
        print(f"文件大小: {input_path.stat().st_size / 1024 / 1024:.2f} MB\n")
    elif input_path.is_dir():
        print(f"正在读取文件夹: {input_path}\n")
    else:
        print(f"错误: {input_path} 既不是文件也不是文件夹")
        return
    
    # 统计<reflection>标签次数
    reflection_counts = count_reflection_in_messages(input_path)
    
    # 打印分布统计
    print_distribution(reflection_counts)


if __name__ == "__main__":
    main()

