import re
import random
from uuid import uuid4
import requests
import json
import math
import os
try:
    import regex
except ImportError:
    import re as regex
from json_repair import repair_json
import base64
from openai import OpenAI
from PIL import Image
import io
try:
    from .plan_estimate_reward_e64 import plan_estimate_qwen3_30b_a3b
except:
    from plan_estimate_reward_e64 import plan_estimate_qwen3_30b_a3b
from datetime import datetime
import pdb
import difflib
from typing import Dict, Any, Union, List
from enum import Enum
import threading
import time as time_module

# ==================== VLM配置参数 ====================
# API配置（通过环境变量配置，避免硬编码）
VLM_API_BASE = os.environ.get("REFLECT_JUDGE_API_BASE", "http://127.0.0.1:8000/v1")
VLM_API_KEY = os.environ.get("REFLECT_JUDGE_API_KEY", "EMPTY")
VLM_MODEL = os.environ.get("REFLECT_JUDGE_MODEL", "Qwen3-VL-32B-Thinking")
ENABLE_PLAN_REWARD = os.environ.get("ENABLE_PLAN_REWARD", "1").lower() not in ("0", "false", "no")
REWARD_LOG_DIR = os.environ.get("REWARD_LOG_DIR", "")


RESULT_SCORE_MODE = "gt"  # 使用GT模式（快速）,直接读取gt_str中image_count对应的图片数量，然后计算result_score
# RESULT_SCORE_MODE = "vlm"  # 使用VLM模式（灵活但较慢）


# 超时与熔断配置
VLM_TIMEOUT = int(os.environ.get("VLM_TIMEOUT", "600"))  # VLM调用超时时间（秒）
VLM_CIRCUIT_BREAKER_DURATION = 300  # 熔断持续时间（秒）= 5分钟
VLM_FAILURE_SCORE = 0.5  # VLM调用失败时的默认得分

# 图片下载配置（可选代理，默认直连）
IMAGE_PROXY = os.environ.get("IMAGE_PROXY", "")
IMAGE_PROXY_TIMEOUT = 10  # 代理下载超时（秒）
IMAGE_DIRECT_TIMEOUT = 20  # 直连下载超时（秒）
IMAGE_MAX_SIZE = 224  # 图片最大尺寸（像素）
IMAGE_MAX_COUNT = int(os.environ.get("IMAGE_MAX_COUNT", "2"))  # 每次评估最大图片数量

# 并发配置（每个进程内的本地限制）
# 总并发数 ≈ VLM_CONCURRENCY × worker进程数
# 3机8卡(24GPU)，假设24个worker，VLM_CONCURRENCY=1 → 总并发≈24
VLM_CONCURRENCY = 1  # 每个进程允许的VLM并发数（建议1-2）

# ==================== 单样本超时配置 ====================
# 如果单个样本的reward计算超过此时间，直接跳过返回默认分数
# 超时时间与图片数量线性相关：IMAGE_MAX_COUNT张图片对应SAMPLE_TIMEOUT_BASE时间
SAMPLE_TIMEOUT_BASE = 300  # 基准超时时间（秒）= 5分钟，对应 IMAGE_MAX_COUNT 张图片
SAMPLE_TIMEOUT_MIN = 300   # 最小超时时间（秒）= 5分钟，防止图片少时超时过短
SAMPLE_TIMEOUT_SCORE = 0.5  # 超时时返回的默认分数
ENABLE_SAMPLE_TIMEOUT = True  # 是否启用单样本超时检测

# ==================== 活动监控配置 ====================
# 用于检测训练是否卡住，超时后进入debug模式
ACTIVITY_TIMEOUT = 7200  # 活动超时时间（秒）= 2小时
ACTIVITY_CHECK_INTERVAL = 300  # 检查间隔（秒）= 5分钟
ENABLE_ACTIVITY_MONITOR = True  # 是否启用活动监控
DEBUG_MODE_DURATION = 600  # debug模式持续时间（秒）= 10分钟，超过此时间后自动继续训练



def calculate_sample_timeout(image_count: int) -> float:
    """根据图片数量计算动态超时时间
    
    线性关系：IMAGE_MAX_COUNT张图片 对应 SAMPLE_TIMEOUT_BASE 时间
    
    Args:
        image_count: 实际图片数量
        
    Returns:
        计算后的超时时间（秒）
    """
    if image_count <= 0:
        return SAMPLE_TIMEOUT_MIN
    
    # 线性计算：timeout = (image_count / IMAGE_MAX_COUNT) * SAMPLE_TIMEOUT_BASE
    timeout = (image_count / IMAGE_MAX_COUNT) * SAMPLE_TIMEOUT_BASE
    
    # 确保不低于最小超时时间
    return max(timeout, SAMPLE_TIMEOUT_MIN)

# ==================== 活动监控器 ====================
class ActivityMonitor:
    """
    活动监控器：检测训练是否卡住
    - 记录最后一次活动时间
    - 后台线程定期检查是否超时
    - 超时后进入debug模式（打印警告信息）
    - debug模式持续指定时间（默认10分钟）后自动恢复训练
    """
    
    def __init__(self, timeout: int = ACTIVITY_TIMEOUT, check_interval: int = ACTIVITY_CHECK_INTERVAL, debug_duration: int = DEBUG_MODE_DURATION):
        self._lock = threading.Lock()
        self._last_activity_time = time_module.time()
        self._timeout = timeout
        self._check_interval = check_interval
        self._debug_duration = debug_duration
        self._monitor_thread = None
        self._stop_flag = False
        self._debug_triggered = False
        self._debug_start_time = None
        self._activity_count = 0
    
    def update_activity(self):
        """更新活动时间（每次调用compute_score时调用）"""
        with self._lock:
            self._last_activity_time = time_module.time()
            self._activity_count += 1
    
    def get_idle_time(self) -> float:
        """获取空闲时间（秒）"""
        with self._lock:
            return time_module.time() - self._last_activity_time
    
    def get_activity_count(self) -> int:
        """获取活动计数"""
        with self._lock:
            return self._activity_count
    
    def _monitor_loop(self):
        """监控循环（后台线程）"""
        print(f"[活动监控] 启动监控线程，超时阈值: {self._timeout}秒 ({self._timeout/3600:.1f}小时)")
        print(f"[活动监控] debug模式持续时间: {self._debug_duration}秒 ({self._debug_duration/60:.1f}分钟)")
        
        while not self._stop_flag:
            time_module.sleep(self._check_interval)
            
            idle_time = self.get_idle_time()
            activity_count = self.get_activity_count()
            
            # 每10分钟打印一次状态
            if int(idle_time) % 600 < self._check_interval:
                print(f"[活动监控] 空闲时间: {idle_time/60:.1f}分钟, 活动计数: {activity_count}")
            
            # 检查是否已经在debug模式中
            if self._debug_triggered:
                with self._lock:
                    if self._debug_start_time is not None:
                        debug_elapsed = time_module.time() - self._debug_start_time
                        remaining = self._debug_duration - debug_elapsed
                        
                        # 每次检查都打印debug模式状态（因为检查间隔是5分钟）
                        print(f"[活动监控] debug模式中，已持续: {debug_elapsed/60:.1f}分钟，剩余: {max(0, remaining)/60:.1f}分钟")
                        
                        # 如果超过debug持续时间，自动恢复
                        if debug_elapsed >= self._debug_duration:
                            print("\n" + "!" * 80)
                            print(f"[活动监控] ⚠️ debug模式已持续 {debug_elapsed/60:.1f} 分钟，自动恢复训练...")
                            print("!" * 80 + "\n")
                            self._debug_triggered = False
                            self._debug_start_time = None
                            self._last_activity_time = time_module.time()  # 重置活动时间
                            print("[活动监控] debug标志已重置，监控继续")
                continue
            
            # 检查是否超时
            if idle_time >= self._timeout:
                with self._lock:
                    self._debug_triggered = True
                    self._debug_start_time = time_module.time()
                
                print("\n" + "!" * 80)
                print(f"[活动监控] ⚠️ 警告：已超过 {self._timeout/3600:.1f} 小时没有新的活动！")
                print(f"[活动监控] 最后活动时间: {datetime.fromtimestamp(self._last_activity_time).strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"[活动监控] 当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"[活动监控] 活动计数: {activity_count}")
                print(f"[活动监控] 进入debug模式，将在 {self._debug_duration/60:.1f} 分钟后自动恢复训练...")
                print(f"[活动监控] 在debug模式中可以检查：")
                print(f"[活动监控]   - _vlm_circuit_breaker.is_open() 熔断器状态")
                print(f"[活动监控]   - _vlm_semaphore._value 信号量状态")
                print(f"[活动监控]   - threading.enumerate() 所有线程")
                print("!" * 80 + "\n")
    
    def start(self):
        """启动监控"""
        if self._monitor_thread is None or not self._monitor_thread.is_alive():
            self._stop_flag = False
            self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self._monitor_thread.start()
    
    def stop(self):
        """停止监控"""
        self._stop_flag = True
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=5)
    
    def reset_debug_flag(self):
        """重置debug标志（手动调用）"""
        with self._lock:
            self._debug_triggered = False
            self._debug_start_time = None
            self._last_activity_time = time_module.time()
            print("[活动监控] debug标志已手动重置，监控继续")

# 全局活动监控器实例
_activity_monitor = ActivityMonitor()

# 启动活动监控（如果启用）
if ENABLE_ACTIVITY_MONITOR:
    _activity_monitor.start()

# ==================== 简单熔断器 ====================
# 超时就熔断5分钟，期间所有VLM调用直接返回默认分数

class SimpleCircuitBreaker:
    """
    最简单的熔断器：
    - 发生任何错误（超时/异常）就立即熔断
    - 熔断期间直接返回默认分数，不发送请求
    - 5分钟后自动恢复
    """
    
    def __init__(self, duration: int = VLM_CIRCUIT_BREAKER_DURATION):
        self._lock = threading.Lock()
        self._is_open = False
        self._open_time = None
        self._duration = duration
        self._error_count = 0
    
    def is_open(self) -> bool:
        """检查熔断器是否打开"""
        with self._lock:
            if not self._is_open:
                return False
            
            # 检查是否已经过了熔断时间
            elapsed = time_module.time() - self._open_time
            if elapsed >= self._duration:
                self._is_open = False
                self._open_time = None
                self._error_count = 0
                print(f"[VLM熔断器] 熔断恢复！已等待 {elapsed:.1f}s")
                return False
            
            return True
    
    def get_remaining_time(self) -> float:
        """获取剩余熔断时间"""
        with self._lock:
            if not self._is_open or self._open_time is None:
                return 0
            elapsed = time_module.time() - self._open_time
            return max(0, self._duration - elapsed)
    
    def on_error(self):
        """发生错误时调用，立即触发熔断"""
        with self._lock:
            self._error_count += 1
            if not self._is_open:
                self._is_open = True
                self._open_time = time_module.time()
                print(f"[VLM熔断器] 触发熔断！将在 {self._duration}s ({self._duration/60:.1f}分钟) 后恢复")
                print(f"[VLM熔断器] 熔断期间所有VLM调用将返回默认分数 {VLM_FAILURE_SCORE}")
    
    def on_success(self):
        """成功时调用，重置错误计数"""
        with self._lock:
            self._error_count = 0
    
    def reset(self):
        """手动重置熔断器"""
        with self._lock:
            self._is_open = False
            self._open_time = None
            self._error_count = 0
            print("[VLM熔断器] 已手动重置")

# 全局熔断器实例
_vlm_circuit_breaker = SimpleCircuitBreaker()

# 全局信号量（简单的本地并发限制，每个进程独立）
_vlm_semaphore = threading.Semaphore(VLM_CONCURRENCY)

def vlm_circuit_breaker_is_open() -> bool:
    """检查熔断器是否打开"""
    return _vlm_circuit_breaker.is_open()

def vlm_on_error():
    """VLM调用出错时调用"""
    _vlm_circuit_breaker.on_error()

def vlm_on_success():
    """VLM调用成功时调用"""
    _vlm_circuit_breaker.on_success()

# ==================== 简单同步VLM调用 ====================

def call_vlm_sync(messages: list, timeout: int = VLM_TIMEOUT) -> str:
    """
    同步VLM调用，带信号量限制和熔断保护
    
    Args:
        messages: OpenAI格式的消息列表
        timeout: 超时时间（秒）
        
    Returns:
        VLM返回的内容，失败返回None
    """
    # 检查熔断器
    if _vlm_circuit_breaker.is_open():
        remaining = _vlm_circuit_breaker.get_remaining_time()
        print(f"[VLM熔断器] 熔断中，跳过VLM调用，剩余 {remaining:.1f}s")
        return None
    
    # 获取信号量（限制本进程内的并发数）
    _vlm_semaphore.acquire()
    try:
        client = OpenAI(api_key=VLM_API_KEY, base_url=VLM_API_BASE, timeout=timeout)
        response = client.chat.completions.create(
            model=VLM_MODEL,
            messages=messages,
            temperature=0.1,
        )
        content = response.choices[0].message.content
        vlm_on_success()
        return content
        
    except Exception as e:
        print(f"[VLM调用失败] 错误: {e}")
        vlm_on_error()
        return None
    finally:
        # 无论成功失败都释放信号量
        _vlm_semaphore.release()

def download_image_sync(image_url: str, max_size: int = IMAGE_MAX_SIZE) -> str:
    """
    同步下载图片并转为base64
    
    Args:
        image_url: 图片URL
        max_size: 最大尺寸
        
    Returns:
        base64编码的图片，失败返回None
    """
    try:
        # 优先直连；若显式配置了 IMAGE_PROXY 则先尝试代理
        response = None
        if IMAGE_PROXY:
            proxy = {"http": IMAGE_PROXY, "https": IMAGE_PROXY}
            try:
                response = requests.get(image_url, proxies=proxy, timeout=IMAGE_PROXY_TIMEOUT)
            except Exception:
                response = None
        if response is None:
            response = requests.get(image_url, timeout=IMAGE_DIRECT_TIMEOUT)
        
        if response.status_code != 200:
            return None
        
        image_data = response.content
        
        # 确定格式
        if image_url.endswith(('.jpg', '.jpeg')):
            image_format = 'jpeg'
        elif image_url.endswith('.png'):
            image_format = 'png'
        else:
            image_format = 'png'
        
        # Resize
        image = Image.open(io.BytesIO(image_data))
        width, height = image.size
        if max(width, height) > max_size:
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # 转base64
        buffered = io.BytesIO()
        if image_format == 'jpeg' and image.mode in ('RGBA', 'LA', 'P'):
            rgb_image = Image.new('RGB', image.size, (255, 255, 255))
            if image.mode == 'P':
                image = image.convert('RGBA')
            rgb_image.paste(image, mask=image.split()[-1] if image.mode in ('RGBA', 'LA') else None)
            rgb_image.save(buffered, format='JPEG', quality=95)
        else:
            image.save(buffered, format=image_format.upper(), quality=95 if image_format == 'jpeg' else None)
        
        base64_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return f"data:image/{image_format};base64,{base64_str}"
        
    except Exception as e:
        print(f"[图片下载失败] {image_url}: {e}")
        return None


# 全局计数器，用于跟踪轨迹打印
_trajectory_counter = 0
_first_perfect_score_printed = False
_trajectory_counter_lock = threading.Lock()


def _print_detailed_reward_log(
    trajectory_id: int,
    reward_score: float,
    plan_reward: float,
    format_reward: float,
    tool_call_score: float,
    result_reward: float,
    reflection_reward: float,
    reflection_result: dict,
    explain_match: str,
    ratios: dict,
    log_type: str = "first_trajectory"
):
    """打印详细的reward打分细节"""
    separator = "=" * 80
    
    if log_type == "first_trajectory":
        header = f"[第一个轨迹详细打分] 轨迹ID: {trajectory_id}"
    else:
        header = f"[第一个满分轨迹详细打分] 轨迹ID: {trajectory_id}"
    
    print(f"\n{separator}")
    print(header)
    print(separator)
    print(f"最终奖励得分: {reward_score:.4f}")
    print("-" * 40)
    print("各项得分明细:")
    print(f"  - plan_reward (计划奖励):        {plan_reward:.4f}")
    print(f"  - format_reward (格式奖励):      {format_reward:.4f}")
    print(f"  - tool_call_score (工具调用):    {tool_call_score:.4f}")
    print(f"  - result_reward (结果奖励):      {result_reward:.4f}")
    print(f"  - reflection_reward (反思奖励):  {reflection_reward:.4f}")
    print("-" * 40)
    print(f"奖励权重配置: {ratios}")
    print("-" * 40)
    print(f"Plan评估说明: {explain_match[:200] if explain_match else '无'}...")
    
    if reflection_result:
        print("-" * 40)
        print("Reflection评估详情:")
        is_success = reflection_result.get('success', False)
        print(f"  - 成功: {is_success}")
        
        if not is_success:
            # 错误场景，只打印错误信息
            print(f"  - 错误: {reflection_result.get('error', '未知错误')}")
        else:
            # 成功场景，打印详细信息
            print(f"  - 通过率: {reflection_result.get('pass_rate', 0)}")
            print(f"  - 通过数/总数: {reflection_result.get('accept_count', 0)}/{reflection_result.get('total_count', 0)}")
            print(f"  - 图片数量: {reflection_result.get('image_count', 0)}")
            print(f"  - 批次数: {reflection_result.get('total_batches', 0)}")
            print(f"  - 每批最大图片数: {reflection_result.get('batch_size', 0)}")
            
            # 打印每个考点的详细结果
            detailed_results = reflection_result.get('detailed_results', [])
            if detailed_results:
                print(f"  - 考点评估详情 (共{len(detailed_results)}个):")
                for i, result in enumerate(detailed_results[:5], 1):  # 最多显示5个
                    conclusion = result.get('conclusion', '未知')
                    question = result.get('question', '')[:50]
                    batch_accept = result.get('batch_accept_count', 0)
                    total_batches = result.get('total_batches', 0)
                    print(f"      [{i}] {conclusion}: {question}...")
                    print(f"          批次通过: {batch_accept}/{total_batches}")
                    
                    # 打印各批次详情
                    batch_results = result.get('batch_results', [])
                    if batch_results:
                        for batch in batch_results[:3]:  # 最多显示3个批次
                            batch_idx = batch.get('batch_idx', 0)
                            image_range = batch.get('image_range', '')
                            batch_conclusion = batch.get('conclusion', '未知')
                            reason = batch.get('reason', '')[:80] if batch.get('reason') else ''
                            print(f"            批次{batch_idx}(图片{image_range}): {batch_conclusion} - {reason}...")
                        if len(batch_results) > 3:
                            print(f"            ... 还有{len(batch_results) - 3}个批次未显示")
                if len(detailed_results) > 5:
                    print(f"      ... 还有{len(detailed_results) - 5}个考点结果未显示")
    
    print(separator + "\n")


def compute_score(solution_str: str, gt_str: str) -> float:
    """
    计算综合奖励分数

    Args:
        solution_str: 模型生成的解决方案
        gt_str: ground truth 字符串，包含：
            {
                "question": question_raw,
                "answer_format": answer_format,
                "image_count": image_count,
                "image_urls": [],
                "video_urls": [],
                "audio_urls": []
            }

    Returns:
        float: 综合奖励分数
    """
    global _trajectory_counter, _first_perfect_score_printed

    # 记录开始时间（用于超时检测）
    _sample_start_time = time_module.time()
    
    # 先提取图片数量，用于计算动态超时时间
    url_pattern_for_count = r'https?://[^\s]+\.(?:png|jpg|jpeg)'
    all_image_urls_for_count = re.findall(url_pattern_for_count, solution_str, re.IGNORECASE) if solution_str else []
    unique_image_count = len(list(dict.fromkeys(all_image_urls_for_count)))
    _dynamic_sample_timeout = calculate_sample_timeout(unique_image_count)
    
    def _check_sample_timeout(step_name: str, gt_str: str = None, solution_str: str = None) -> bool:
        """检查是否超时，如果超时返回True并打印样本详细信息
        
        超时时间根据图片数量动态计算：IMAGE_MAX_COUNT张图片对应SAMPLE_TIMEOUT_BASE时间
        """
        if not ENABLE_SAMPLE_TIMEOUT:
            return False
        elapsed = time_module.time() - _sample_start_time
        if elapsed >= _dynamic_sample_timeout:
            print("\n" + "!" * 80)
            print(f"[样本超时] ⚠️ 样本处理超时！")
            print("!" * 80)
            print(f"[样本超时] 已用时: {elapsed:.2f}秒 ({elapsed/60:.2f}分钟)")
            print(f"[样本超时] 动态超时阈值: {_dynamic_sample_timeout:.1f}秒 ({_dynamic_sample_timeout/60:.2f}分钟)")
            print(f"[样本超时] 图片数量: {unique_image_count}, 基准: {IMAGE_MAX_COUNT}张={SAMPLE_TIMEOUT_BASE}秒")
            print(f"[样本超时] 超时发生在步骤: {step_name}")
            print(f"[样本超时] 返回默认分数: {SAMPLE_TIMEOUT_SCORE}")
            
            # 打印样本详细信息
            print("-" * 60)
            print("[样本超时] 样本详细信息:")
            
            # 解析并打印gt_str信息
            if gt_str:
                try:
                    gt_dict = json.loads(gt_str)
                    question = gt_dict.get('question', '')
                    prompt_list = gt_dict.get('prompt_list', [])
                    print(f"  📋 Question (前200字符): {question[:200]}..." if len(question) > 200 else f"  📋 Question: {question}")
                    print(f"  📝 Prompt List ({len(prompt_list)}个考点):")
                    for i, prompt in enumerate(prompt_list[:3], 1):  # 最多显示3个
                        print(f"      [{i}] {prompt[:80]}..." if len(prompt) > 80 else f"      [{i}] {prompt}")
                    if len(prompt_list) > 3:
                        print(f"      ... 还有{len(prompt_list) - 3}个考点")
                except Exception as e:
                    print(f"  ❌ 解析gt_str失败: {e}")
                    print(f"  📄 gt_str (前300字符): {gt_str[:300]}...")
            
            # 打印solution_str信息
            if solution_str:
                print("-" * 40)
                # 提取answer标签内容
                answer_pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
                answer_matches = answer_pattern.findall(solution_str)
                
                # 提取图片URL
                url_pattern = r'https?://[^\s]+\.(?:png|jpg|jpeg)'
                all_image_urls = re.findall(url_pattern, solution_str, re.IGNORECASE)
                unique_image_urls = list(dict.fromkeys(all_image_urls))
                
                # 提取工具调用数量
                tool_call_pattern = re.compile(r'<tool_call>.*?</tool_call>', re.DOTALL)
                tool_calls = tool_call_pattern.findall(solution_str)
                
                print(f"  🔧 工具调用次数: {len(tool_calls)}")
                print(f"  🖼️  图片URL数量: {len(unique_image_urls)}")
                if unique_image_urls:
                    print(f"  🖼️  图片URL列表:")
                    for i, url in enumerate(unique_image_urls[:5], 1):  # 最多显示5个
                        print(f"      [{i}] {url}")
                    if len(unique_image_urls) > 5:
                        print(f"      ... 还有{len(unique_image_urls) - 5}个URL")
                
                print(f"  📤 Answer标签数量: {len(answer_matches)}")
                if answer_matches:
                    answer_preview = answer_matches[-1][:200]  # 取最后一个answer的前200字符
                    print(f"  📤 最后Answer (前200字符): {answer_preview}...")
                
                print(f"  📏 Solution总长度: {len(solution_str)} 字符")
            
            print("!" * 80 + "\n")
            return True
        return False

    # 更新活动监控（用于检测训练是否卡住）
    if ENABLE_ACTIVITY_MONITOR:
        _activity_monitor.update_activity()

    # 更新轨迹计数器
    with _trajectory_counter_lock:
        _trajectory_counter += 1
        current_trajectory_id = _trajectory_counter

    try:
        # 奖励权重（Stage 1: ENABLE_PLAN_REWARD=0 -> W1={reflect, format, tool, result}; Stage 3: ENABLE_PLAN_REWARD=1 -> W3=W1∪{plan}）
        ratios = {
            'tool_call': 1,
            'format': 1,
            'result': 1,
            'reflection': 1,
            'plan': 1 if ENABLE_PLAN_REWARD else 0,
        }

        sum_ratio = sum(ratios.values())

        # 提取工具调用列表
        tool_call_list = extract_tool_calls(solution_str)

        # 1. plan奖励
        if ratios['plan'] > 0:
            plan_reward, explain_match = plan_simi_score(solution_str, gt_str)
            plan_reward = ratios['plan'] * min(1.0, max(0.0, plan_reward))
        else:
            plan_reward, explain_match = 0.0, "Plan reward disabled (RPCO Stage 1)"
        
        # 检查超时
        if _check_sample_timeout("plan_simi_score", gt_str, solution_str):
            return SAMPLE_TIMEOUT_SCORE

        # 2. 格式奖励
        format_reward = ratios['format'] * new_format_reward(solution_str)
        
        # 检查超时
        if _check_sample_timeout("format_reward", gt_str, solution_str):
            return SAMPLE_TIMEOUT_SCORE

        # 3. 工具调用打分
        tool_call_score = ratios['tool_call'] * tool_call_reward(solution_str)
        
        # 检查超时
        if _check_sample_timeout("tool_call_reward", gt_str, solution_str):
            return SAMPLE_TIMEOUT_SCORE

        # 4. 结果奖励
        result_reward = ratios['result'] * result_score(solution_str, gt_str, tool_call_list)
        
        # 检查超时
        if _check_sample_timeout("result_score", gt_str, solution_str):
            return SAMPLE_TIMEOUT_SCORE

        # # 5. 轨迹和plan的一致性打分
        # trajectory_reward, trajectory_explain_match = trajectory_estimate_score(solution_str, gt_str)
        #trajectory_reward = ratios['trajectory'] * trajectory_reward

        # 6. 反思奖励
        reflection_reward, reflection_result = reflection_score(solution_str, gt_str)
        reflection_reward = ratios['reflection'] * reflection_reward
        
        # 检查超时
        if _check_sample_timeout("reflection_score", gt_str, solution_str):
            return SAMPLE_TIMEOUT_SCORE

        # 计算最终奖励
        # reward_score = plan_reward * ((tool_call_score + format_reward + result_reward  + reflection_reward) / sum_ratio)
        reward_score = plan_reward + tool_call_score + format_reward + result_reward + reflection_reward
        reward_score = reward_score / sum_ratio

        # 打印第一个轨迹的详细打分细节
        if current_trajectory_id == 1:
            _print_detailed_reward_log(
                trajectory_id=current_trajectory_id,
                reward_score=reward_score,
                plan_reward=plan_reward,
                format_reward=format_reward,
                tool_call_score=tool_call_score,
                result_reward=result_reward,
                reflection_reward=reflection_reward,
                reflection_result=reflection_result,
                explain_match=explain_match,
                ratios=ratios,
                log_type="first_trajectory"
            )

        # 打印第一个满分(1.0)轨迹的详细打分细节
        with _trajectory_counter_lock:
            if not _first_perfect_score_printed and abs(reward_score - 1.0) < 1e-6:
                _first_perfect_score_printed = True
                _print_detailed_reward_log(
                    trajectory_id=current_trajectory_id,
                    reward_score=reward_score,
                    plan_reward=plan_reward,
                    format_reward=format_reward,
                    tool_call_score=tool_call_score,
                    result_reward=result_reward,
                    reflection_reward=reflection_reward,
                    reflection_result=reflection_result,
                    explain_match=explain_match,
                    ratios=ratios,
                    log_type="first_perfect_score"
                )

        # 可选日志记录（设置环境变量 REWARD_LOG_DIR 开启）
        if REWARD_LOG_DIR:
            base_path = REWARD_LOG_DIR
            os.makedirs(base_path, exist_ok=True)
            now = datetime.now()
            formatted = now.strftime("%m_%d_%H_%M")
            uuids = uuid4().hex
            show_data = {
                "solution_str": solution_str,
                "gt_str": gt_str,
                "final_reward_score": reward_score,
                "format_reward": format_reward,
                "plan_reward": plan_reward,
                "tool_call_score": tool_call_score,
                "result_reward": result_reward,
                #"trajectory_reward": trajectory_reward,
                "reflection_reward": reflection_reward,
                "reflection_result": reflection_result,
                "explain_match": explain_match,
                #"trajectory_explain_match": trajectory_explain_match,
                "ratios": ratios,
            }
            try:
                with open(f"{base_path}/{formatted}_{uuids}.json", mode="w", encoding="utf-8") as f:
                    json.dump(show_data, f, ensure_ascii=False, indent=2)

                # 保存reflection详细结果
                if reflection_result:
                    reflection_log_path = f"{base_path}/{formatted}_{uuids}_reflection.json"
                    with open(reflection_log_path, mode="w", encoding="utf-8") as f:
                        json.dump(reflection_result, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"写入日志文件失败: {e}")

        return reward_score
    
    except Exception as e:
        # 捕获所有未预期的异常，返回默认分数以保证训练继续
        print(f"[compute_score] 严重异常，返回默认分数 {VLM_FAILURE_SCORE}: {e}")
        import traceback
        traceback.print_exc()
        return VLM_FAILURE_SCORE


# 工具调用打分
def tool_call_reward(solution_str: str) -> float:
    """
    工具调用奖励函数

    四种情况：
    1. 在中间错，最后对，给0.8分
    2. 在中间对，最后对，给1分
    3. 在中间对，最后错，给0.1分
    4. 在中间错，最后错，给0分
    """
    def tool_ans_is_right(match: str):
        if "error" in match and 'busy' not in match:
            return False
        else:
            return True

    score = 0.0
    pattern = re.compile(r"user\n<tool_response>.*?</tool_response>", re.DOTALL)
    result_match_results = pattern.findall(solution_str)

    if len(result_match_results) == 0:
        return 0.0
    elif len(result_match_results) == 1:
        match = result_match_results[0]
        if tool_ans_is_right(match):
            score = 1.0
        else:
            score = 0.0
    else:
        score_list = []
        score_mul = 1
        score_flag = 0
        for match in result_match_results:
            if tool_ans_is_right(match):
                score_list.append(1)
                score_mul = score_mul
                score_flag = 1
            else:
                score_list.append(0)
                score_mul = 0

        if score_mul == 1:
            score = 1.0
        elif score_mul == 0 and score_list[-1] == 1:
            score = 0.8
        elif score_mul == 0 and score_list[-1] == 0 and score_flag == 1:
            score = 0.1
        else:
            score = 0.0

    return score


# plan打分
def plan_simi_score(solution_str: str, gt_str: str) -> float:
    """
    Plan相似度打分

    Returns:
        (score, explain_match): score范围0-1，explain_match为解释文本
    """
    try:
        score = 0.0
        pattern = re.compile(r"<plan>.*?</plan>", re.DOTALL)
        plan_match_results = pattern.findall(solution_str)

        if len(plan_match_results) != 1:
            return 0.0, '未找到plan标签'
        else:
            plan = plan_match_results[0]

        try:
            plan_gt = json.loads(gt_str).get('question', '')
        except Exception as e:
            print(f"[plan_simi_score] JSON解析失败: {e}")
            return 0.0, f'JSON解析失败: {e}'
        
        plan_score, explain_match = plan_estimate_qwen3_30b_a3b(solution_str=plan, gt_str=plan_gt)

        try:
            plan_score = float(plan_score) / 6.0
        except:
            plan_score = 0.0

        return plan_score, explain_match
    except Exception as e:
        print(f"[plan_simi_score] 异常: {e}")
        return 0.0, f'异常: {e}'


def extract_tool_calls(text):
    """提取文本中的所有工具调用"""
    tool_call_start_token = "<tool_call>"
    tool_call_end_token = "</tool_call>"

    if tool_call_start_token not in text or tool_call_end_token not in text:
        return []

    pattern = regex.compile(r"<tool_call>(.*?)</tool_call>", regex.DOTALL)
    matches = pattern.findall(text)
    function_calls = []

    for match in matches:
        try:
            function_call = json.loads(match)
            name, arguments = function_call["name"], function_call["arguments"]
            function_calls.append((name, arguments))
        except Exception as e:
            print(f"Failed to decode tool call: {e}")

    return function_calls


# 结果导向打分，看最终做没做到
def result_score(solution_str: str, gt_str: str, tool_call_list: list) -> float:
    """
    结果奖励函数（简化版，纯同步）

    评估用户要求生成的图片和视频数量是否与实际输出一致
    
    支持两种模式（通过RESULT_SCORE_MODE配置）：
    1. "vlm": 通过VLM识别prompt中的image_count（需要调用VLM，较慢但更灵活）
    2. "gt": 直接从gt中读取image_count（快速，但需要gt中包含image_count字段）
    """
    try:
        gt_dict = json.loads(gt_str)
    except Exception as e:
        print(f"[result_score] JSON解析失败: {e}")
        return VLM_FAILURE_SCORE

    # 提取answer标签内容
    pattern = re.compile(r"<answer>.*?</answer>", re.DOTALL)
    result_match_results = pattern.findall(solution_str)

    if len(result_match_results) != 1:
        return 0.0
    else:
        result = result_match_results[0]

    # 提取所有图片URL（排除标点与XML闭合符）
    image_url_pattern = r"https?://[^\s'\"<>\]\)}]+\.(?:png|jpg|jpeg|webp)"
    image_urls = re.findall(image_url_pattern, result, re.IGNORECASE)
    unique_image_urls = list(dict.fromkeys(image_urls))

    # 提取所有视频URL
    video_url_pattern = r'https?://[^\s]+\.(?:mp4|mov|avi|webm)'
    video_urls = re.findall(video_url_pattern, result, re.IGNORECASE)
    unique_video_urls = list(dict.fromkeys(video_urls))

    if not unique_image_urls and not unique_video_urls:
        return 0.0

    # 检查URL是否在tool_response中出现过
    tool_response_pattern = re.compile(r"<tool_response>.*?</tool_response>", re.DOTALL)
    tool_response_contents = tool_response_pattern.findall(solution_str)
    
    real_image_urls = []
    for url in unique_image_urls:
        for tool_response_content in tool_response_contents:
            if url in tool_response_content:
                real_image_urls.append(url)
                break

    real_video_urls = []
    for url in unique_video_urls:
        for tool_response_content in tool_response_contents:
            if url in tool_response_content:
                real_video_urls.append(url)
                break

    if not real_image_urls and not real_video_urls:
        return 0.0

    # 根据配置的模式选择评估方式
    actual_image_count = len(real_image_urls)
    actual_video_count = len(real_video_urls)
    
    if RESULT_SCORE_MODE == "gt":
        # 模式2：直接从gt中读取image_count
        expected_image_count = gt_dict.get('image_count', None)
        expected_video_count = gt_dict.get('video_count', None)
        
        # 如果gt中没有image_count字段，回退到VLM模式
        if expected_image_count is None and expected_video_count is None:
            print(f"[result_score] gt中未找到image_count/video_count，回退到VLM模式")
            return _result_score_vlm_mode(solution_str, gt_dict, actual_image_count, actual_video_count)
        
        # 比较数量
        image_match = True
        video_match = True
        
        if expected_image_count is not None:
            try:
                expected_image_count = int(expected_image_count)
                image_match = (actual_image_count == expected_image_count)
            except (ValueError, TypeError):
                print(f"[result_score] image_count格式错误: {expected_image_count}，回退到VLM模式")
                return _result_score_vlm_mode(solution_str, gt_dict, actual_image_count, actual_video_count)
        
        if expected_video_count is not None:
            try:
                expected_video_count = int(expected_video_count)
                video_match = (actual_video_count == expected_video_count)
            except (ValueError, TypeError):
                print(f"[result_score] video_count格式错误: {expected_video_count}，回退到VLM模式")
                return _result_score_vlm_mode(solution_str, gt_dict, actual_image_count, actual_video_count)
        
        # 如果只检查图片，视频匹配为True；如果只检查视频，图片匹配为True
        if expected_image_count is None:
            image_match = True
        if expected_video_count is None:
            video_match = True
        
        if image_match and video_match:
            return 1.0
        else:
            print(f"[result_score] 数量不匹配: 期望图片{expected_image_count if expected_image_count is not None else 'N/A'}张/视频{expected_video_count if expected_video_count is not None else 'N/A'}个, 实际图片{actual_image_count}张/视频{actual_video_count}个")
            return 0.0
    
    else:
        # 模式1：通过VLM识别prompt中的image_count（默认或RESULT_SCORE_MODE == "vlm"）
        return _result_score_vlm_mode(solution_str, gt_dict, actual_image_count, actual_video_count)


def _result_score_vlm_mode(solution_str: str, gt_dict: dict, actual_image_count: int, actual_video_count: int) -> float:
    """
    使用VLM模式评估result_score（内部辅助函数）
    
    Args:
        solution_str: 模型生成的解决方案
        gt_dict: 解析后的gt字典
        actual_image_count: 实际图片数量
        actual_video_count: 实际视频数量
        
    Returns:
        评估分数（0.0或1.0）
    """
    # 如果熔断器打开，直接返回默认分数
    if vlm_circuit_breaker_is_open():
        return VLM_FAILURE_SCORE
    
    query = gt_dict.get('question', '')
    
    # 使用简单同步VLM调用评估
    evaluation_prompt = f"""请分析以下用户查询，判断用户要求生成的图片和视频数量是否与实际输出一致。

用户查询：
{query}

实际输出：
- 图片数量：{actual_image_count}张
- 视频数量：{actual_video_count}个

请判断实际输出的数量是否满足用户查询的要求。
如果满足返回 {{"match": true}}，否则返回 {{"match": false}}
"""

    messages = [{"role": "user", "content": evaluation_prompt}]
    content = call_vlm_sync(messages)
    
    if content is None:
        # VLM调用失败，返回默认分数
        return VLM_FAILURE_SCORE
    
    # 解析结果
    try:
        if '"match": true' in content.lower() or '"match":true' in content.lower():
            return 1.0
        else:
            return 0.0
    except:
        return VLM_FAILURE_SCORE


# (旧的异步函数已删除，使用简单同步方式)


def reflection_score(solution_str: str, gt_str: str) -> tuple:
    """
    反思奖励函数（简化版，纯同步）：使用VLM对生成的图片进行考点评分
    
    多图分批评估逻辑：
    - 每次最多取 IMAGE_MAX_COUNT (4) 张图进行评估
    - 如果有超过4张图，则分批评估
    - 评估时给出图片的顺序信息（如"第1-4张图，共8张"）
    """
    # 如果熔断器打开，直接返回默认分数
    if vlm_circuit_breaker_is_open():
        return VLM_FAILURE_SCORE, {"success": False, "error": "Circuit breaker open"}
    
    try:
        gt_dict = json.loads(gt_str)
        prompt_list = gt_dict.get('prompt_list')
        if not prompt_list and isinstance(gt_dict.get('points'), list):
            prompt_list = [
                p['question'] if isinstance(p, dict) and 'question' in p else str(p)
                for p in gt_dict['points']
            ]
        prompt_list = prompt_list or []

        if not prompt_list or not isinstance(prompt_list, list):
            return 1.0, None

        pattern = re.compile(r"<answer>.*?</answer>", re.DOTALL)
        answer_match = pattern.findall(solution_str)

        if len(answer_match) != 1:
            return 0.0, {"success": False, "error": "Missing or multiple answer tags"}

        answer_content = answer_match[0]
        url_pattern = r'https?://[^\s]+\.(?:png|jpg|jpeg)'
        image_urls = re.findall(url_pattern, answer_content, re.IGNORECASE)
        unique_image_urls = list(dict.fromkeys(image_urls))

        if not unique_image_urls:
            return 0.0, {"success": False, "error": "No image URL found in answer"}

        # 下载所有图片
        all_image_base64_list = []
        for url in unique_image_urls:
            img_b64 = download_image_sync(url)
            if img_b64:
                all_image_base64_list.append(img_b64)
        
        if not all_image_base64_list:
            return 0.0, {"success": False, "error": "Failed to download images"}
        
        total_images = len(all_image_base64_list)
        
        # 将图片分批，每批最多 IMAGE_MAX_COUNT 张
        image_batches = []
        for i in range(0, total_images, IMAGE_MAX_COUNT):
            batch = all_image_base64_list[i:i + IMAGE_MAX_COUNT]
            batch_start = i + 1  # 从1开始计数
            batch_end = min(i + IMAGE_MAX_COUNT, total_images)
            image_batches.append({
                "images": batch,
                "start_idx": batch_start,
                "end_idx": batch_end
            })
        
        total_batches = len(image_batches)
        print(f"[reflection_score] 共{total_images}张图片，分{total_batches}批评估，每批最多{IMAGE_MAX_COUNT}张")

        # 对每个考点进行评估
        accept_count = 0
        detailed_results = []
        
        for i, question in enumerate(prompt_list):
            # 循环内再次检查熔断状态，熔断后立即退出，不再构建请求
            if vlm_circuit_breaker_is_open():
                return VLM_FAILURE_SCORE, {"success": False, "error": "Circuit breaker open during evaluation"}
            
            # 对每个批次进行评估
            batch_results = []
            batch_accept_count = 0
            
            for batch_idx, batch_info in enumerate(image_batches):
                batch_images = batch_info["images"]
                batch_start = batch_info["start_idx"]
                batch_end = batch_info["end_idx"]
                
                # 构建包含图片的消息
                content = []
                
                # 添加批次信息说明
                if total_batches > 1:
                    batch_header = f"【本批次为第{batch_start}-{batch_end}张图片，共{total_images}张图片，当前第{batch_idx + 1}/{total_batches}批】\n"
                    content.append({"type": "text", "text": batch_header})
                
                for idx, img_b64 in enumerate(batch_images):
                    # 使用全局图片序号
                    global_idx = batch_start + idx
                    content.append({"type": "text", "text": f"【第{global_idx}张图片】"})
                    content.append({"type": "image_url", "image_url": {"url": img_b64}})
                
                content.append({
                    "type": "text",
                    "text": f"""{question}

请判断以上图片是否满足要求。只返回JSON格式：
{{"conclusion": "accept"}} 或 {{"conclusion": "refuse"}}
"""
                })
                
                messages = [{"role": "user", "content": content}]
                response = call_vlm_sync(messages)
                
                if response is None:
                    # VLM调用失败（可能是熔断），立即返回默认分数
                    return VLM_FAILURE_SCORE, {"success": False, "error": f"VLM call failed for question {i+1}, batch {batch_idx+1}"}
                
                # 解析结果
                batch_conclusion = "unknown"
                reason = ""
                
                # 尝试解析JSON格式的响应
                try:
                    import json as json_module
                    # 尝试从响应中提取JSON
                    if "{" in response and "}" in response:
                        start = response.find("{")
                        end = response.rfind("}") + 1
                        json_str = response[start:end]
                        result_json = json_module.loads(json_str)
                        batch_conclusion = result_json.get("conclusion", "unknown").lower()
                        reason = result_json.get("reason", "")
                except:
                    pass
                
                # 如果JSON解析失败，从文本中判断
                if batch_conclusion == "unknown":
                    if '"accept"' in response.lower():
                        batch_conclusion = "accept"
                    elif '"refuse"' in response.lower() or '"reject"' in response.lower():
                        batch_conclusion = "refuse"
                
                if batch_conclusion == "accept":
                    batch_accept_count += 1
                
                batch_results.append({
                    "batch_idx": batch_idx + 1,
                    "image_range": f"{batch_start}-{batch_end}",
                    "conclusion": batch_conclusion,
                    "reason": reason if reason else response[:150],
                    "raw_response": response[:200]
                })
            
            # 汇总该考点的所有批次结果
            # 策略：只有所有批次都accept，该考点才算accept
            question_conclusion = "accept" if batch_accept_count == total_batches else "refuse"
            
            if question_conclusion == "accept":
                accept_count += 1
            
            detailed_results.append({
                "question": question,
                "conclusion": question_conclusion,
                "batch_accept_count": batch_accept_count,
                "total_batches": total_batches,
                "batch_results": batch_results
            })
        
        total_count = len(prompt_list)
        pass_rate = accept_count / total_count if total_count > 0 else 0
        
        return pass_rate, {
            "success": True,
            "pass_rate": round(pass_rate, 2),
            "accept_count": accept_count,
            "total_count": total_count,
            "image_count": total_images,  # 实际下载成功的图片数量
            "image_urls_found": len(unique_image_urls),  # answer中发现的图片URL数量
            "total_batches": total_batches,  # 分批数量
            "batch_size": IMAGE_MAX_COUNT,  # 每批最大图片数
            "detailed_results": detailed_results
        }

    except Exception as e:
        print(f"[reflection_score] 异常: {e}")
        return VLM_FAILURE_SCORE, {"success": False, "error": str(e)}


# (旧的异步VLM函数已删除，使用简单同步方式)


# ==================== 以下是保留的格式检查代码 ====================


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
                import json
                valid_matches = []
                for match in non_empty_matches:
                    try:
                        json.loads(match.strip())
                        valid_matches.append(match)
                    except json.JSONDecodeError:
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


# 格式奖励
def new_format_reward(solution_str: str) -> float:
    """
    格式奖励函数

    检查各轮对话的格式是否符合要求：
    - 第一轮: <think><plan><think><tool_call>
    - 中间轮: <reflection><think><tool_call>
    - 最后一轮: <reflection><think><answer>
    """
    solution_list = solution_str.split('user\n')
    response_list = [i.split('assistant\n')[-1] for i in solution_list]

    if len(response_list) == 1:
        return 0

    score_first = unified_format_reward(response_list[0], FormatType.THINK_PLAN_THINK_TOOL)['score']
    score_last = unified_format_reward(response_list[-1], FormatType.REFLECTION_THINK_ANSWER)['score']
    score_list = [unified_format_reward(i, FormatType.REFLECTION_THINK_TOOL)['score'] for i in response_list[1:-1]]
    score_list = [score_first] + score_list + [score_last]

    print('score_list', score_list)
    min_score = min(score_list)

    return min_score

# 格式奖励
def new_format_reward_bak2(solution_str: str) -> float:
    """
    格式奖励函数

    检查各轮对话的格式是否符合要求：
    - 第一轮: <think><plan><tool_call>
    - 中间轮: <reflection><think><tool_call> 或 <think><reflection><think><tool_call>
    - 最后一轮: <reflection><think><answer> 或 <think><reflection><think><answer>
    """
    solution_list = solution_str.split('user\n')
    response_list = [i.split('assistant\n')[-1] for i in solution_list]

    if len(response_list) == 1:
        return 0

    # 第一轮支持两种格式
    # 尝试格式1: <think><plan><tool_call>
    score_first_1 = unified_format_reward(
        response_list[0], 
        format_type=FormatType.CUSTOM,
        custom_format=["think", "plan", "tool_call"]
    )['score']
    
    # 尝试格式2: <think><plan><think><tool_call>
    score_first_2 = unified_format_reward(
        response_list[0],
        format_type=FormatType.CUSTOM,
        custom_format=["think", "plan", "think", "tool_call"]
    )['score']
    
    # 取两种格式中的最高分
    score_first = max(score_first_1, score_first_2)
    
    # 最后一轮支持两种格式
    # 尝试格式1: <reflection><think><answer>
    score_last_1 = unified_format_reward(response_list[-1], FormatType.REFLECTION_THINK_ANSWER)['score']
    
    # 尝试格式2: <think><reflection><think><answer>
    score_last_2 = unified_format_reward(
        response_list[-1],
        format_type=FormatType.CUSTOM,
        custom_format=["think", "reflection", "think", "answer"]
    )['score']
    
    # 取两种格式中的最高分
    score_last = max(score_last_1, score_last_2)
    
    # 中间轮支持两种格式
    score_list = []
    for response in response_list[1:-1]:
        # 尝试格式1: <reflection><think><tool_call>
        score1 = unified_format_reward(response, FormatType.REFLECTION_THINK_TOOL)['score']
        
        # 尝试格式2: <think><reflection><think><tool_call>
        score2 = unified_format_reward(
            response,
            format_type=FormatType.CUSTOM,
            custom_format=["think", "reflection", "think", "tool_call"]
        )['score']
        
        # 取两种格式中的最高分
        score_list.append(max(score1, score2))
    
    score_list = [score_first] + score_list + [score_last]

    print('score_list', score_list)
    min_score = min(score_list)

    return min_score


def read_json(file_path: str):
    """读取JSON文件"""
    with open(file_path, mode='r', encoding='utf-8') as f:
        data = json.load(f)
    return data


if __name__ == "__main__":
    json_file_path = './test_reward_data.json'
    data = read_json(json_file_path)
    gt_str = data['gt_str']
    solution_str = data['solution_str']
    tool_call_list = extract_tool_calls(solution_str)

    print("="*80)
    print("测试 reflection_score 函数")
    print("="*80)

    # 测试 reflection_score
    score, reflection_result = reflection_score(solution_str, gt_str)
    print(f"\nReflection Score: {score:.4f}")
    print(reflection_result)

    if reflection_result:
        is_success = reflection_result.get('success', False)
        print(f"Success: {is_success}")
        
        if not is_success:
            # 错误场景
            print(f"Error: {reflection_result.get('error', '未知错误')}")
        else:
            # 成功场景
            print(f"Pass Rate: {reflection_result.get('pass_rate', 0):.2%}")
            print(f"Total Questions: {reflection_result.get('total_count', 0)}")
            print(f"Passed Questions: {reflection_result.get('accept_count', 0)}")
            print(f"Total Images: {reflection_result.get('image_count', 0)}")
            print(f"Total Batches: {reflection_result.get('total_batches', 0)}")
            print(f"Batch Size: {reflection_result.get('batch_size', 0)}")

            print("\n详细评估结果:")
            print("-"*80)
            for i, result in enumerate(reflection_result.get('detailed_results', []), 1):
                print(f"\n问题 {i}:")
                print(f"  Question: {result.get('question', '')[:100]}...")
                print(f"  Conclusion: {result.get('conclusion', '未知')}")
                print(f"  Batch Accept: {result.get('batch_accept_count', 0)}/{result.get('total_batches', 0)}")
                
                # 打印各批次结果
                batch_results = result.get('batch_results', [])
                if batch_results:
                    print(f"  Batch Results:")
                    for batch in batch_results:
                        batch_idx = batch.get('batch_idx', 0)
                        image_range = batch.get('image_range', '')
                        batch_conclusion = batch.get('conclusion', '未知')
                        reason = batch.get('reason', '')[:100] if batch.get('reason') else ''
                        print(f"    - Batch {batch_idx} (图片{image_range}): {batch_conclusion}")
                        print(f"      Reason: {reason}...")

    print("\n" + "="*80)
    print("测试其他奖励函数")
    print("="*80)
    print(f"\nResult Score: {result_score(solution_str, gt_str, tool_call_list):.4f}")
    print(f"Final Score: {compute_score(solution_str, gt_str):.4f}")
