import re
import json
import requests
import math
from typing import Optional
import tempfile
import os


def extract_urls_from_answer(traj_json_path: str) -> list:
    """从轨迹JSON的<answer>标签中提取URL"""
    with open(traj_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    messages = data.get('messages', [])
    for msg in messages:
        if msg.get('role') == 'assistant':
            content = msg.get('content', [])
            for item in content:
                if item.get('type') == 'text':
                    text = item.get('text', '')
                    match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
                    if match:
                        answer_content = match.group(1)
                        urls = re.findall(r'https?://[^\s\{\}<>]+\.(?:mp4|png|jpg|jpeg|gif|webp)', answer_content)
                        return urls
    return []


def _get_proxies():
    proxy = os.environ.get("IMAGE_PROXY", "")
    return {"http": proxy, "https": proxy} if proxy else None


def check_url_exists(url: str) -> bool:
    """检查URL是否可以下载"""
    proxies = _get_proxies()
    try:
        response = requests.head(url, timeout=10, proxies=proxies, allow_redirects=True)
        return response.status_code == 200
    except Exception:
        try:
            response = requests.get(url, stream=True, timeout=10, proxies=proxies)
            return response.status_code == 200
        except Exception:
            return False


def get_video_duration(url: str) -> Optional[float]:
    """获取视频时长(秒)"""
    proxies = _get_proxies()
    retry = 3
    while retry > 0:
        try:
            response = requests.get(url, stream=True, timeout=60, proxies=proxies)
            response.raise_for_status()

            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_file:
                for chunk in response.iter_content(chunk_size=8192):
                    temp_file.write(chunk)
                temp_path = temp_file.name

            from moviepy import VideoFileClip
            with VideoFileClip(temp_path) as video:
                duration = video.duration

            os.unlink(temp_path)
            return float(duration)
        except Exception as e:
            retry -= 1
            if retry == 0:
                return None
    return None


def get_file_format(url: str) -> Optional[str]:
    """从URL提取文件格式"""
    match = re.search(r'\.([a-z0-9]+)(?:\?|$)', url, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None


def duration_score_gaussian(actual_duration: float, expected_duration: float, threshold: float) -> float:
    """
    根据视频时长计算分数（正态衰减）
    - 正好等于expected_duration: 1分
    - 在threshold范围内: 正态衰减到0分
    - 超过threshold: 0分
    """
    diff = abs(actual_duration - expected_duration)

    if diff == 0:
        return 1.0
    elif diff <= threshold:
        sigma = threshold / 3.0
        score = math.exp(-(diff ** 2) / (2 * sigma ** 2))
        return max(0.0, min(1.0, score))
    else:
        return 0.0


def check_url_count(urls: list, expected_count: Optional[int]) -> float:
    """检查URL数量是否符合预期，返回1或0"""
    if expected_count is None:
        return 1.0
    return 1.0 if len(urls) == expected_count else 0.0


def compute_result_reward(
    traj_json_path: str,
    expected_format: str,
    expected_count: Optional[int] = None,
    expected_duration: Optional[float] = None,
    duration_threshold: Optional[float] = None
) -> dict:
    """
    计算结果奖励的各项分数

    参数:
        traj_json_path: 轨迹JSON文件路径
        expected_format: 期望的格式 ('mp4', 'png', 'jpg', etc.)
        expected_count: 期望的URL数量，None或-1表示不检查数量
        expected_duration: 期望的视频时长(秒)，None或-1表示不检查时长
        duration_threshold: 时长阈值(秒)，超过此范围分数衰减到0

    返回:
        dict: 包含5个检查项的分数
            - url_extraction_score: URL提取分数 (0或1)
            - format_score: 模态格式正确分数 (0或1)
            - download_score: 能否下载分数 (0或1)
            - count_score: 数量分数 (0或1)
            - duration_score: 时长分数 (0-1)
    """
    result = {
        'url_extraction_score': 0.0,
        'format_score': 0.0,
        'download_score': 0.0,
        'count_score': 0.0,
        'duration_score': 0.0,
        'details': {}
    }

    # 1. URL提取检查
    urls = extract_urls_from_answer(traj_json_path)
    result['details']['urls_found'] = urls

    if urls:
        result['url_extraction_score'] = 1.0
    else:
        return result

    # 2. 格式检查
    format_matched_urls = []
    for url in urls:
        file_format = get_file_format(url)
        if file_format == expected_format.lower():
            format_matched_urls.append(url)

    result['details']['format_matched_urls'] = format_matched_urls
    if format_matched_urls:
        result['format_score'] = 1.0
    else:
        return result

    # 3. 下载检查
    downloadable_urls = []
    for url in format_matched_urls:
        if check_url_exists(url):
            downloadable_urls.append(url)

    result['details']['downloadable_urls'] = downloadable_urls
    if downloadable_urls:
        result['download_score'] = 1.0
    else:
        return result

    # 4. 数量检查
    if expected_count is None or expected_count == -1:
        result['count_score'] = 1.0
        result['details']['count_check'] = 'skipped (expected_count is None or -1)'
    else:
        if len(downloadable_urls) == expected_count:
            result['count_score'] = 1.0
        else:
            result['count_score'] = 0.0
        result['details']['count_check'] = {
            'expected': expected_count,
            'actual': len(downloadable_urls)
        }

    # 5. 时长检查（仅视频格式）
    if expected_format.lower() in ['mp4', 'avi', 'mov', 'mkv']:
        if expected_duration is None or expected_duration == -1:
            result['duration_score'] = 1.0
            result['details']['duration_check'] = 'skipped (expected_duration is None or -1)'
        elif duration_threshold is None or duration_threshold == -1:
            result['duration_score'] = 1.0
            result['details']['duration_check'] = 'skipped (duration_threshold is None or -1)'
        else:
            last_video_url = downloadable_urls[-1]
            actual_duration = get_video_duration(last_video_url)

            if actual_duration is None:
                result['duration_score'] = 0.0
                result['details']['duration_check'] = {
                    'url': last_video_url,
                    'expected': expected_duration,
                    'actual': None,
                    'threshold': duration_threshold,
                    'error': 'Failed to get duration'
                }
            else:
                result['duration_score'] = duration_score_gaussian(actual_duration, expected_duration, duration_threshold)
                result['details']['duration_check'] = {
                    'url': last_video_url,
                    'expected': expected_duration,
                    'actual': actual_duration,
                    'threshold': duration_threshold
                }
    else:
        result['duration_score'] = 1.0
        result['details']['duration_check'] = 'skipped (not video format)'

    return result


if __name__ == "__main__":
    import sys
    traj_path = sys.argv[1] if len(sys.argv) > 1 else "./example_traj.json"

    # 视频任务示例
    result = compute_result_reward(
        traj_json_path=traj_path,
        expected_format='mp4',
        expected_count=1,
        expected_duration=30.0,
        duration_threshold=10.0
    )

    print("=" * 60)
    print("Result Reward Scores:")
    print("=" * 60)
    print(f"1. URL Extraction Score: {result['url_extraction_score']}")
    print(f"2. Format Score:         {result['format_score']}")
    print(f"3. Download Score:       {result['download_score']}")
    print(f"4. Count Score:          {result['count_score']}")
    print(f"5. Duration Score:       {result['duration_score']:.4f}")
    print("=" * 60)
    print(f"\nDetails:\n{json.dumps(result['details'], indent=2, ensure_ascii=False)}")
