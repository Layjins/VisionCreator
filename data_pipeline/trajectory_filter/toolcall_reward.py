# -*- coding: utf-8 -*-
import re
import json


def compute_toolcall_reward(traj_json_path: str) -> dict:
    """
    对轨迹中的tool call执行情况进行打分

    评分规则：
    1. 中间错，最后对：0.8分
    2. 中间对，最后对：1.0分
    3. 中间对，最后错：0.1分
    4. 中间错，最后错：0.0分

    参数:
        traj_json_path: 轨迹JSON文件路径

    返回:
        dict: 包含tool call分数和详细信息
            - toolcall_score: tool call分数 (0.0-1.0)
            - details: 详细信息
    """

    def tool_ans_is_right(tool_response_text: str) -> bool:
        """判断tool response是否正确（不包含error）"""
        if "error" in tool_response_text.lower():
            return False
        else:
            return True

    # 1. 读取轨迹JSON文件
    with open(traj_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    messages = data.get('messages', [])

    # 2. 拼接完整的轨迹文本（包含role标记）
    trajectory_text = ""
    for msg in messages:
        role = msg.get('role', '')
        content_items = msg.get('content', [])

        # 添加role标记
        trajectory_text += f"{role}\n"

        # 拼接content
        for item in content_items:
            if item.get('type') == 'text':
                text = item.get('text', '')
                trajectory_text += text + "\n"

    # 3. 提取所有 <tool_response> 内容
    pattern = re.compile(r"user\n<tool_response>.*?</tool_response>", re.DOTALL)
    tool_responses = pattern.findall(trajectory_text)

    # 4. 根据tool_response数量和结果计算分数
    score = 0.0
    details = {
        'total_tool_responses': len(tool_responses),
        'tool_response_results': []
    }

    if len(tool_responses) == 0:
        # 没有tool response，分数为0
        score = 0.0
        details['reason'] = 'No tool responses found'

    elif len(tool_responses) == 1:
        # 只有一个tool response
        match = tool_responses[0]
        is_right = tool_ans_is_right(match)
        details['tool_response_results'].append({
            'index': 0,
            'is_right': is_right
        })

        if is_right:
            score = 1.0
            details['reason'] = 'Single tool response is correct'
        else:
            score = 0.0
            details['reason'] = 'Single tool response has error'

    else:
        # 多个tool response
        score_list = []
        score_mul = 1
        score_flag = 0  # 标记是否有任何一个正确的响应

        for idx, match in enumerate(tool_responses):
            is_right = tool_ans_is_right(match)
            details['tool_response_results'].append({
                'index': idx,
                'is_right': is_right
            })

            if is_right:
                score_list.append(1)
                score_mul = score_mul  # 保持不变
                score_flag = 1
            else:
                score_list.append(0)
                score_mul = 0

        # 判断最终分数
        if score_mul == 1:
            # 全部正确
            score = 1.0
            details['reason'] = 'All tool responses are correct'
        elif score_mul == 0 and score_list[-1] == 1:
            # 中间有错，最后正确
            score = 0.8
            details['reason'] = 'Some errors in middle, but last response is correct'
        elif score_mul == 0 and score_list[-1] == 0 and score_flag == 1:
            # 中间有正确，最后错误
            score = 0.1
            details['reason'] = 'Some correct in middle, but last response has error'
        else:
            # 全部错误
            score = 0.0
            details['reason'] = 'All tool responses have errors'

    return {
        'toolcall_score': score,
        'details': details
    }


if __name__ == "__main__":
    import sys
    traj_path = sys.argv[1] if len(sys.argv) > 1 else "./example_traj.json"

    result = compute_toolcall_reward(traj_path)

    print("=" * 60)
    print("Tool Call Reward Result:")
    print("=" * 60)
    print(f"Tool Call Score: {result['toolcall_score']:.4f}")
    print(f"Details: {result['details']}")
    print("=" * 60)
