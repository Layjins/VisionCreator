import re
import json
from typing import Dict, Any, List, Union
from enum import Enum


class FormatType(Enum):
    """预定义的格式类型"""
    THINK_PLAN_THINK_TOOL = "think_plan_think_tool"  # <think><plan><think><tool_call>
    REFLECTION_THINK_TOOL = "reflection_think_tool"  # <reflection><think><tool_call>
    REFLECTION_THINK_ANSWER = "reflection_think_answer"  # <reflection><think><answer>
    CUSTOM = "custom"  # 自定义格式


def unified_format_reward(
    response: str,
    format_type: Union[FormatType, str] = FormatType.THINK_PLAN_THINK_TOOL,
    custom_format: List[str] = None,
    validate_json: bool = True
) -> Dict[str, Any]:
    """
    统一的格式奖励函数，支持自定义格式配置

    注意：所有标签每个只能在文本中出现一次，没有出现或次数更多则不给分

    Args:
        response: 模型的输出响应文本
        format_type: 格式类型，可以是预定义类型或"custom"
        custom_format: 自定义格式列表，当format_type为"custom"时使用
                      例如: ["think", "plan", "think", "tool_call"]
        validate_json: 是否验证tool_call中的JSON格式

    Returns:
        Dict包含：
        - score: 格式得分 (0.0-1.0)
        - details: 详细的检查结果
        - passed: 是否通过格式检查
        - format_used: 使用的格式配置
    """

    # 处理格式类型
    if isinstance(format_type, str):
        if format_type == "custom":
            format_type = FormatType.CUSTOM
        else:
            try:
                format_type = FormatType(format_type)
            except ValueError:
                format_type = FormatType.CUSTOM

    # 根据格式类型设置要检查的组件
    if format_type == FormatType.THINK_PLAN_THINK_TOOL:
        required_components = ["think", "plan", "think", "tool_call"]
    elif format_type == FormatType.REFLECTION_THINK_TOOL:
        required_components = ["reflection", "think", "tool_call"]
    elif format_type == FormatType.REFLECTION_THINK_ANSWER:
        required_components = ["reflection", "think", "answer"]
    elif format_type == FormatType.CUSTOM:
        if not custom_format:
            raise ValueError("当format_type为CUSTOM时，必须提供custom_format参数")
        required_components = custom_format
    else:
        raise ValueError(f"不支持的格式类型: {format_type}")

    # 初始化结果
    result = {
        'score': 0.0,
        'details': {},
        'passed': False,
        'format_used': required_components.copy()
    }

    # 动态生成检查项
    checks = {}
    component_matches = {}

    # 初始化检查项
    unique_components = list(set(required_components))
    for component in unique_components:
        checks[component] = 0  # 记录找到的数量
    checks['correct_order'] = False

    # 检查各个组件 - 每个标签只能出现一次
    for component in unique_components:
        if component == "think":
            pattern = r'<think>(.*?)</think>'
            matches = re.findall(pattern, response, re.DOTALL)
            required_count = required_components.count("think")

            # 验证内容不为空（去除空白字符后）
            valid_matches = [match for match in matches if match.strip()]

            # 严格检查：标签总数必须等于要求数量，且内容都不为空
            if len(matches) == required_count and len(valid_matches) == required_count:
                checks['think'] = required_count
                result['details']['think'] = f"Found exactly {required_count} valid <think> blocks with content ✓"
                component_matches['think'] = valid_matches
            else:
                checks['think'] = 0  # 不符合要求则不给分
                if len(matches) != required_count:
                    result['details']['think'] = f"Found {len(matches)} <think> blocks, need exactly {required_count} ✗"
                elif len(valid_matches) != required_count:
                    empty_count = len(matches) - len(valid_matches)
                    result['details']['think'] = f"Found {len(matches)} <think> blocks but {empty_count} are empty, need all {required_count} with content ✗"
                component_matches['think'] = []

        elif component == "plan":
            pattern = r'<plan>(.*?)</plan>'
            matches = re.findall(pattern, response, re.DOTALL)
            required_count = required_components.count("plan")

            # 验证内容不为空（去除空白字符后）
            valid_matches = [match for match in matches if match.strip()]

            # 严格检查：标签总数必须等于要求数量，且内容都不为空
            if len(matches) == required_count and len(valid_matches) == required_count:
                checks['plan'] = required_count
                result['details']['plan'] = f"Found exactly {required_count} valid <plan> blocks with content ✓"
                component_matches['plan'] = valid_matches
            else:
                checks['plan'] = 0  # 不符合要求则不给分
                if len(matches) != required_count:
                    result['details']['plan'] = f"Found {len(matches)} <plan> blocks, need exactly {required_count} ✗"
                elif len(valid_matches) != required_count:
                    empty_count = len(matches) - len(valid_matches)
                    result['details']['plan'] = f"Found {len(matches)} <plan> blocks but {empty_count} are empty, need all {required_count} with content ✗"
                component_matches['plan'] = []

        elif component == "tool_call":
            pattern = r'<tool_call>(.*?)</tool_call>'
            matches = re.findall(pattern, response, re.DOTALL)
            required_count = required_components.count("tool_call")

            # 验证内容不为空（去除空白字符后）
            non_empty_matches = [match for match in matches if match.strip()]

            if validate_json:
                valid_matches = []
                for match in non_empty_matches:
                    try:
                        json.loads(match.strip())
                        valid_matches.append(match)
                    except json.JSONDecodeError:
                        # 尝试使用json_repair修复（如果可用）
                        try:
                            from json_repair import repair_json
                            repaired = repair_json(match.strip())
                            json.loads(repaired)
                            valid_matches.append(match)
                        except:
                            continue

                # 严格检查：标签总数必须等于要求数量，且内容都不为空且JSON有效
                if len(matches) == required_count and len(valid_matches) == required_count:
                    checks['tool_call'] = required_count
                    result['details']['tool_call'] = f"Found exactly {required_count} valid <tool_call> blocks with content and valid JSON ✓"
                    component_matches['tool_call'] = valid_matches
                else:
                    checks['tool_call'] = 0  # 不符合要求则不给分
                    if len(matches) != required_count:
                        result['details']['tool_call'] = f"Found {len(matches)} <tool_call> blocks, need exactly {required_count} ✗"
                    elif len(non_empty_matches) != len(matches):
                        empty_count = len(matches) - len(non_empty_matches)
                        result['details']['tool_call'] = f"Found {len(matches)} <tool_call> blocks but {empty_count} are empty ✗"
                    elif len(valid_matches) != required_count:
                        invalid_count = len(non_empty_matches) - len(valid_matches)
                        result['details']['tool_call'] = f"Found {len(matches)} <tool_call> blocks but {invalid_count} have invalid JSON ✗"
                    component_matches['tool_call'] = []
            else:
                # 严格检查：标签总数必须等于要求数量，且内容都不为空
                if len(matches) == required_count and len(non_empty_matches) == required_count:
                    checks['tool_call'] = required_count
                    result['details']['tool_call'] = f"Found exactly {required_count} valid <tool_call> blocks with content ✓"
                    component_matches['tool_call'] = non_empty_matches
                else:
                    checks['tool_call'] = 0  # 不符合要求则不给分
                    if len(matches) != required_count:
                        result['details']['tool_call'] = f"Found {len(matches)} <tool_call> blocks, need exactly {required_count} ✗"
                    elif len(non_empty_matches) != required_count:
                        empty_count = len(matches) - len(non_empty_matches)
                        result['details']['tool_call'] = f"Found {len(matches)} <tool_call> blocks but {empty_count} are empty, need all {required_count} with content ✗"
                    component_matches['tool_call'] = []

        elif component == "answer":
            pattern = r'<answer>(.*?)</answer>'
            matches = re.findall(pattern, response, re.DOTALL)
            required_count = required_components.count("answer")

            # 验证内容不为空（去除空白字符后）
            valid_matches = [match for match in matches if match.strip()]

            # 严格检查：标签总数必须等于要求数量，且内容都不为空
            if len(matches) == required_count and len(valid_matches) == required_count:
                checks['answer'] = required_count
                result['details']['answer'] = f"Found exactly {required_count} valid <answer> blocks with content ✓"
                component_matches['answer'] = valid_matches
            else:
                checks['answer'] = 0  # 不符合要求则不给分
                if len(matches) != required_count:
                    result['details']['answer'] = f"Found {len(matches)} <answer> blocks, need exactly {required_count} ✗"
                elif len(valid_matches) != required_count:
                    empty_count = len(matches) - len(valid_matches)
                    result['details']['answer'] = f"Found {len(matches)} <answer> blocks but {empty_count} are empty, need all {required_count} with content ✗"
                component_matches['answer'] = []

        elif component == "reflection":
            pattern = r'<reflection>(.*?)</reflection>'
            matches = re.findall(pattern, response, re.DOTALL)
            required_count = required_components.count("reflection")

            # 验证内容不为空（去除空白字符后）
            valid_matches = [match for match in matches if match.strip()]

            # 严格检查：标签总数必须等于要求数量，且内容都不为空
            if len(matches) == required_count and len(valid_matches) == required_count:
                checks['reflection'] = required_count
                result['details']['reflection'] = f"Found exactly {required_count} valid <reflection> blocks with content ✓"
                component_matches['reflection'] = valid_matches
            else:
                checks['reflection'] = 0  # 不符合要求则不给分
                if len(matches) != required_count:
                    result['details']['reflection'] = f"Found {len(matches)} <reflection> blocks, need exactly {required_count} ✗"
                elif len(valid_matches) != required_count:
                    empty_count = len(matches) - len(valid_matches)
                    result['details']['reflection'] = f"Found {len(matches)} <reflection> blocks but {empty_count} are empty, need all {required_count} with content ✗"
                component_matches['reflection'] = []

    # 检查顺序
    if all(checks[comp] == required_components.count(comp) for comp in unique_components if comp != 'correct_order'):
        positions = []

        # 找到所有组件的位置 - 只处理每种组件类型一次
        processed_components = set()

        for component in unique_components:
            if component in processed_components:
                continue
            processed_components.add(component)

            if component == "think":
                # 找到所有think标签的位置
                think_positions = []
                start = 0
                while True:
                    pos = response.find('<think>', start)
                    if pos == -1:
                        break
                    think_positions.append(pos)
                    start = pos + 1

                # 按需要的数量添加位置
                think_count = required_components.count("think")
                for i in range(min(len(think_positions), think_count)):
                    positions.append((f"think_{i+1}", think_positions[i]))

            elif component == "plan":
                plan_positions = []
                start = 0
                while True:
                    pos = response.find('<plan>', start)
                    if pos == -1:
                        break
                    plan_positions.append(pos)
                    start = pos + 1

                plan_count = required_components.count("plan")
                for i in range(min(len(plan_positions), plan_count)):
                    positions.append((f"plan_{i+1}", plan_positions[i]))

            elif component == "tool_call":
                tool_call_positions = []
                start = 0
                while True:
                    pos = response.find('<tool_call>', start)
                    if pos == -1:
                        break
                    tool_call_positions.append(pos)
                    start = pos + 1

                tool_call_count = required_components.count("tool_call")
                for i in range(min(len(tool_call_positions), tool_call_count)):
                    positions.append((f"tool_call_{i+1}", tool_call_positions[i]))

            elif component == "answer":
                answer_positions = []
                start = 0
                while True:
                    pos = response.find('<answer>', start)
                    if pos == -1:
                        break
                    answer_positions.append(pos)
                    start = pos + 1

                answer_count = required_components.count("answer")
                for i in range(min(len(answer_positions), answer_count)):
                    positions.append((f"answer_{i+1}", answer_positions[i]))

            elif component == "reflection":
                reflection_positions = []
                start = 0
                while True:
                    pos = response.find('<reflection>', start)
                    if pos == -1:
                        break
                    reflection_positions.append(pos)
                    start = pos + 1

                reflection_count = required_components.count("reflection")
                for i in range(min(len(reflection_positions), reflection_count)):
                    positions.append((f"reflection_{i+1}", reflection_positions[i]))

        # 按位置排序
        positions.sort(key=lambda x: x[1])

        # 生成期望的顺序
        expected_order = []
        component_counters = {}
        for component in required_components:
            if component not in component_counters:
                component_counters[component] = 0
            component_counters[component] += 1
            expected_order.append(f"{component}_{component_counters[component]}")

        actual_order = [item[0] for item in positions if item[1] != -1]

        if actual_order == expected_order:
            checks['correct_order'] = True
            result['details']['order'] = "Components appear in correct order"
        else:
            result['details']['order'] = f"Incorrect order. Expected: {expected_order}, Got: {actual_order}"
    else:
        result['details']['order'] = "Cannot check order due to missing components"

    # 计算总分
    total_required = sum(required_components.count(comp) for comp in unique_components) + 1  # +1 for order
    total_found = sum(checks[comp] for comp in unique_components) + (1 if checks['correct_order'] else 0)

    result['score'] = total_found / total_required
    result['passed'] = result['score'] == 1.0

    # 添加总结信息
    result['details']['summary'] = f"Passed {total_found}/{total_required} format checks"
    missing_components = []
    for comp in unique_components:
        required_count = required_components.count(comp)
        found_count = checks[comp]
        if found_count < required_count:
            missing_components.append(f"{comp}({found_count}/{required_count})")
    if not checks['correct_order']:
        missing_components.append("correct_order")

    result['details']['missing_components'] = missing_components

    return result


def compute_format_reward(traj_json_path: str) -> Dict[str, Any]:
    """
    计算轨迹JSON的格式奖励分数（使用新的format reward逻辑）

    检查各轮对话的格式是否符合要求：
    - 第一轮: <think><plan><think><tool_call>
    - 中间轮: <reflection><think><tool_call>
    - 最后一轮: <reflection><think><answer>
    
    逻辑：以user为间隔，将相邻的assistant内容合并

    参数:
        traj_json_path: 轨迹JSON文件路径

    返回:
        dict: 包含格式分数和详细信息
            - format_score: 最终格式分数 (0.0-1.0)
            - response_scores: 每个响应的分数列表
            - num_responses: 响应数量
            - details: 详细检查结果
    """
    with open(traj_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    messages = data.get('messages', [])

    # 以user为间隔，将相邻的assistant内容合并
    response_list = []
    current_assistant_content = []
    
    for item in messages:
        role = item.get('role', '')
        
        if role == 'user':
            # 遇到user时，如果有累积的assistant内容，则合并并添加到response_list
            if current_assistant_content:
                merged_content = '\n'.join(current_assistant_content)
                response_list.append(merged_content)
                current_assistant_content = []
        
        elif role == 'assistant':
            # 提取assistant的文本内容
            content = item.get('content', [])
            if isinstance(content, list):
                # 提取所有text类型的内容
                text_parts = [c.get('text', '') for c in content if isinstance(c, dict) and c.get('type') == 'text']
                if text_parts:
                    current_assistant_content.append(''.join(text_parts))
            elif isinstance(content, str):
                current_assistant_content.append(content)
    
    # 处理最后可能剩余的assistant内容
    if current_assistant_content:
        merged_content = '\n'.join(current_assistant_content)
        response_list.append(merged_content)

    if not response_list:
        return {
            'format_score': 0.0,
            'response_scores': [],
            'num_responses': 0,
            'details': {'error': 'No assistant responses found'}
        }

    # 计算每轮的格式分数
    response_scores = []
    response_details = []

    if len(response_list) == 1:
        # 只有一轮对话，检查第一轮格式
        result = unified_format_reward(response_list[0], FormatType.THINK_PLAN_THINK_TOOL)
        response_scores.append(result['score'])
        response_details.append({
            'response_index': 0,
            'type': 'single',
            'format_type': 'THINK_PLAN_THINK_TOOL',
            **result
        })
    else:
        # 多轮对话
        # 第一轮: <think><plan><think><tool_call>
        result = unified_format_reward(response_list[0], FormatType.THINK_PLAN_THINK_TOOL)
        response_scores.append(result['score'])
        response_details.append({
            'response_index': 0,
            'type': 'first',
            'format_type': 'THINK_PLAN_THINK_TOOL',
            **result
        })

        # 中间轮: <reflection><think><tool_call>
        for i in range(1, len(response_list) - 1):
            result = unified_format_reward(response_list[i], FormatType.REFLECTION_THINK_TOOL)
            response_scores.append(result['score'])
            response_details.append({
                'response_index': i,
                'type': 'middle',
                'format_type': 'REFLECTION_THINK_TOOL',
                **result
            })

        # 最后轮: <reflection><think><answer>
        result = unified_format_reward(response_list[-1], FormatType.REFLECTION_THINK_ANSWER)
        response_scores.append(result['score'])
        response_details.append({
            'response_index': len(response_list) - 1,
            'type': 'last',
            'format_type': 'REFLECTION_THINK_ANSWER',
            **result
        })

    # 最终分数是所有响应分数的最小值
    format_score = min(response_scores) if response_scores else 0.0

    return {
        'format_score': format_score,
        'response_scores': response_scores,
        'num_responses': len(response_list),
        'details': response_details
    }


if __name__ == "__main__":
    import sys
    traj_path = sys.argv[1] if len(sys.argv) > 1 else "./example_traj.json"

    result = compute_format_reward(traj_path)

    print("=" * 60)
    print("Format Reward Result:")
    print("=" * 60)
    print(f"Format Score: {result['format_score']:.4f}")
    print(f"Number of Responses: {result['num_responses']}")
    print(f"Response Scores: {result['response_scores']}")
    print("=" * 60)
    print(f"\nDetails:\n{json.dumps(result['details'], indent=2, ensure_ascii=False)}")
