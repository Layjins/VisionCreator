# -*- coding: utf-8 -*-
import os
import re
import time
from pathlib import Path
from openai import OpenAI

# ===================== 配置 =====================
_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "rl" / "verl" / "utils" / "reward_score" / "prompts"
SYSTEM_PROMPT = (_PROMPTS_DIR / "plan_estimate_new.md").read_text(encoding="utf-8")
TOOLS = (_PROMPTS_DIR / "tool.md").read_text(encoding="utf-8")
PLAN = (_PROMPTS_DIR / "ref_plan_new.md").read_text(encoding="utf-8")

model_name = os.environ.get("PLAN_JUDGE_MODEL", "Qwen3-30B-A3B")
base_url = os.environ.get("PLAN_JUDGE_API_BASE", "http://127.0.0.1:8001/v1")
api_key = os.environ.get("PLAN_JUDGE_API_KEY", "EMPTY")
qwen_client = OpenAI(api_key=api_key, base_url=base_url)


# ===================== 核心函数 =====================

def plan_estimate_qwen3_30b_a3b(gt_str: str, solution_str: str, reference_plan: str = '', max_retries: int = 3):
    """
    使用Qwen模型对plan进行评分
    
    参数:
        gt_str: 用户需求/问题
        solution_str: 包含<plan>标签的文本
        reference_plan: 参考规划（可选）
        max_retries: 最大重试次数
    
    返回:
        (score, explanation): 分数(0-6)和评分说明
    """
    score = 0
    # 使用正则表达式匹配<plan></plan>标签内的内容
    plan_match = re.search(r'<plan>(.*?)</plan>', solution_str, re.DOTALL)

    if plan_match:
        candidate_plan = plan_match.group(1).strip()
    else:
        return score, f'[ERROR] 没有找到<plan>标签'
    if candidate_plan.strip() == '':
        return score, f'[ERROR] <plan>标签为空'
    
    user_query = gt_str
    tools = TOOLS
    system_prompt = SYSTEM_PROMPT.format(tools, PLAN)

    if reference_plan.strip() == '':
        text = '''
        **************************************
        【用户的需求】: {} \n
        **************************************
        【任务规划】: {} \n\n
        '''.format(user_query, candidate_plan)
    else:
        text = '''
        **************************************
        【用户的需求】: {} \n
        **************************************
        【任务规划】: {} \n\n
        **************************************
        【参考规划】: {} \n
        '''.format(user_query, candidate_plan, reference_plan)

    # 重试逻辑
    for attempt in range(max_retries):
        try:
            response = qwen_client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
                stream=False
            )
            result = response.choices[0].message.content
            # 检查响应是否包含预期的字段
            if result:
                score_match = re.search(r'<score>(.*?)</score>', result, re.DOTALL)
                explain_match = re.search(r'<explain>(.*?)</explain>', result, re.DOTALL)
                if score_match:
                    score = score_match.group(1).strip()
                    explain = explain_match.group(1).strip()
                    return float(score), explain
                else:
                    time.sleep(1)
                    continue
            else:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                else:
                    print(f"[ERROR] 重试 {max_retries} 次后仍无法获取有效响应")
                    return score, f"[ERROR] 重试 {max_retries} 次后仍无法获取有效响应"

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            else:
                print(f"[ERROR] 重试 {max_retries} 次后仍然失败: {str(e)}")
                return score, f"[ERROR] 重试 {max_retries} 次后仍然失败: {str(e)}"

    return score, f"[ERROR]"


def compute_plan_reward(traj_json_path: str, user_question: str, reference_plan: str = '') -> dict:
    """
    从轨迹JSON中提取plan并进行打分
    
    参数:
        traj_json_path: 轨迹JSON文件路径
        user_question: 用户问题/需求
        reference_plan: 参考规划（可选）
    
    返回:
        dict: 包含plan分数和详细信息
            - plan_score: plan分数，直接使用<score>标签中的原始分数 (0-6)
            - explanation: 评分说明
            - plan_content: 提取的plan内容
    """
    import json
    
    # 1. 读取轨迹JSON文件
    with open(traj_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    messages = data.get('messages', [])
    
    # 2. 提取第一个assistant响应中的plan
    plan_content = None
    for msg in messages:
        if msg.get('role') == 'assistant':
            content = msg.get('content', [])
            for item in content:
                if item.get('type') == 'text':
                    text = item.get('text', '')
                    plan_match = re.search(r'<plan>(.*?)</plan>', text, re.DOTALL)
                    if plan_match:
                        plan_content = plan_match.group(0)  # 包含<plan>标签
                        break
            if plan_content:
                break
    
    # 3. 如果没有找到plan，返回0分
    if not plan_content:
        return {
            'plan_score': 0.0,
            'explanation': 'No <plan> tag found in trajectory',
            'plan_content': None
        }
    
    # 4. 调用plan_estimate_qwen3_30b_a3b进行打分
    try:
        raw_score, explanation = plan_estimate_qwen3_30b_a3b(
            gt_str=user_question,
            solution_str=plan_content,
            reference_plan=reference_plan
        )

        # 直接使用<score>标签中的原始分数
        plan_score = float(raw_score) if raw_score else 0.0

        return {
            'plan_score': plan_score,
            'explanation': explanation,
            'plan_content': plan_content
        }
    except Exception as e:
        return {
            'plan_score': 0.0,
            'explanation': f'Error during scoring: {str(e)}',
            'plan_content': plan_content
        }


if __name__ == "__main__":
    import json
    import sys

    traj_path = sys.argv[1] if len(sys.argv) > 1 else "./example_traj.json"
    
    # 从轨迹JSON中读取用户问题
    with open(traj_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 提取用户问题：第二个user消息才是实际的用户query
    user_question = ""
    user_count = 0
    for msg in data.get('messages', []):
        if msg.get('role') == 'user':
            user_count += 1
            # 第二个user消息才是实际的用户query
            if user_count == 2:
                content = msg.get('content', [])
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get('type') == 'text':
                            user_question = item.get('text', '')
                            break
                elif isinstance(content, str):
                    user_question = content
                break
    
    # 如果没有找到第二个user消息，尝试返回第一个（向后兼容）
    if not user_question and user_count == 1:
        for msg in data.get('messages', []):
            if msg.get('role') == 'user':
                content = msg.get('content', [])
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get('type') == 'text':
                            user_question = item.get('text', '')
                            break
                elif isinstance(content, str):
                    user_question = content
                break
    
    result = compute_plan_reward(traj_path, user_question)
    
    print("=" * 60)
    print("Plan Reward Result:")
    print("=" * 60)
    print(f"Plan Score: {result['plan_score']:.4f}")
    print(f"Explanation: {result['explanation']}")
    print("=" * 60)
