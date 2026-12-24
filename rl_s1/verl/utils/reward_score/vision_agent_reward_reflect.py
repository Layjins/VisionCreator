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
    regex = re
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
# API配置（全部通过环境变量配置，避免硬编码）
VLM_API_BASE = os.environ.get("REFLECT_JUDGE_API_BASE", "http://127.0.0.1:8000/v1")
VLM_API_KEY = os.environ.get("REFLECT_JUDGE_API_KEY", "EMPTY")
VLM_MODEL = os.environ.get("REFLECT_JUDGE_MODEL", "Qwen3-VL-32B-Thinking")


RESULT_SCORE_MODE = "gt"  # 使用GT模式（快速）,直接读取gt_str中image_count对应的图片数量，然后计算result_score
# RESULT_SCORE_MODE = "vlm"  # 使用VLM模式（灵活但较慢）


# 超时与熔断配置
VLM_TIMEOUT = int(os.environ.get("VLM_TIMEOUT", "600"))  # VLM调用超时时间（秒）
VLM_CIRCUIT_BREAKER_DURATION = 300  # 熔断持续时间（秒）= 5分钟
VLM_FAILURE_SCORE = 1.0  # VLM调用失败时的默认得分

# 测试模式配置
TEST_MODE_TIMEOUT = 300  # 测试模式下的超时时间（秒）= 5分钟
TEST_MODE_CIRCUIT_BREAKER_DURATION = 60  # 测试模式下熔断持续时间（秒）= 1分钟
TEST_MODE_RETRY_COUNT = 2  # 测试模式下的重试次数

# 图片下载配置（默认直连，如需代理请设置 IMAGE_PROXY 环境变量）
IMAGE_PROXY = os.environ.get("IMAGE_PROXY", "")
IMAGE_PROXY_TIMEOUT = 10  # 代理下载超时（秒）
IMAGE_DIRECT_TIMEOUT = 20  # 直连下载超时（秒）
IMAGE_MAX_SIZE = 224  # 图片最大尺寸（像素）
IMAGE_MAX_COUNT = int(os.environ.get("IMAGE_MAX_COUNT", "4"))  # 每次评估最大图片数量

# reflection评估模式配置
START_END_REFLECT = True  # 当为True时，reflection评分只评估首尾两张图片；当为False时，按批次评估所有图片（当启用概率模式时，此参数作为概率阈值）
START_END_REFLECT_PROBABILITY = 0.5  # 动态概率控制：每次调用reflection_score时，以该概率决定是否开启START_END_REFLECT模式。1.0表示总是开启，0.0表示总是关闭，0.5表示50%概率开启
REFLECTION_BATCH_DELAY = 60  # 分批次评估reflection时，两个批次之间的延时等待时间（秒），用于防止VLM过载。设置为0表示不延时

# ==================== 增强型Reflection奖励配置：实验效果不好，弃用 ====================
# 当REFLECTION_ENHANCED_REWARD=True时，启用以下增强奖励计算：
# 1. trajectory_reflection_reward: 随机选取轨迹中的1个reflection进行VLM评估，准确给1分，不准确给0.5分
# 2. plan_driven_reflection_reward: result_reflection_reward乘上plan_reward作为系数
# 最终reflection奖励 = trajectory_reflection_reward * plan_reward * result_reflection_reward
REFLECTION_ENHANCED_REWARD = False  # 是否启用增强型reflection奖励，True使用新规则，False使用原有规则
TRAJECTORY_REFLECTION_REWARD = False  # 是否启用轨迹reflection奖励
TRAJECTORY_REFLECTION_ACCURATE_SCORE = 1.0  # 轨迹reflection准确时的得分
TRAJECTORY_REFLECTION_INACCURATE_SCORE = 0.5  # 轨迹reflection不准确时的得分

# ==================== 增强型Plan-Reflection奖励配置: Reflection–Plan Co-Optimization (RPCO) Reward ====================
# PLAN_REFLECTION_MAX_REWARD=True时，启用以下增强奖励计算：
# 最终(plan_reward + reflection_reward)奖励 = (plan_reward + reflection_reward + max(plan_reward, reflection_reward)) / 3.0 * 2.0
PLAN_REFLECTION_MAX_REWARD = False  # 是否启用plan-reflection最大奖励，True使用新规则，False使用原有规则
ADD_TRAJECTORY_REFLECTION_REWARD = False  # 是否启用轨迹reflection奖励，将trajectory_reflection_reward加入最终奖励

# ==================== 满分Reward详细数据保存配置 ====================
# 可选保存第一个满分reward的详细数据（设置 PERFECT_SCORE_LOG_PATH 环境变量开启）
PERFECT_SCORE_LOG_PATH = os.environ.get("PERFECT_SCORE_LOG_PATH", "")
ENABLE_PERFECT_SCORE_LOGGING = bool(PERFECT_SCORE_LOG_PATH)

# 并发配置（每个进程内的本地限制）
# 总并发数 ≈ VLM_CONCURRENCY × worker进程数
# 3机8卡(24GPU)，假设24个worker，VLM_CONCURRENCY=1 → 总并发≈24
VLM_CONCURRENCY = 1  # 每个进程允许的VLM并发数（建议1-2）

# ==================== 单样本超时配置 ====================
# 如果单个样本的reward计算超过此时间，直接跳过返回默认分数
# 超时时间与图片数量线性相关：IMAGE_MAX_COUNT张图片对应SAMPLE_TIMEOUT_BASE时间
SAMPLE_TIMEOUT_BASE = 600  # 基准超时时间（秒）= 10分钟，对应 IMAGE_MAX_COUNT 张图片
SAMPLE_TIMEOUT_MIN = 300   # 最小超时时间（秒）= 10分钟，防止图片少时超时过短
SAMPLE_TIMEOUT_MAX = 600  # 最大超时时间（秒）= 10分钟，防止图片多时超时过长
SAMPLE_TIMEOUT_SCORE = 1.0  # 超时时返回的默认分数
ENABLE_SAMPLE_TIMEOUT = True  # 是否启用单样本超时检测

# ==================== 活动监控配置 ====================
# 用于检测训练是否卡住，超时后进入debug模式
ACTIVITY_TIMEOUT = 7200  # 活动超时时间（秒）= 2小时
ACTIVITY_CHECK_INTERVAL = 300  # 检查间隔（秒）= 5分钟
ENABLE_ACTIVITY_MONITOR = True  # 是否启用活动监控
DEBUG_MODE_DURATION = 600  # debug模式持续时间（秒）= 10分钟，超过此时间后自动继续训练

# ==================== 目录写入权限检查 ====================
# 设置 REWARD_LOG_DIR 开启每条轨迹 Reward 详细日志保存（默认关闭）
LOG_BASE_PATH = os.environ.get("REWARD_LOG_DIR", "")


def check_directory_write_permission(path: str) -> dict:
    """检查目录写入权限
    
    Args:
        path: 要检查的目录路径
        
    Returns:
        包含检查结果的字典：
        - path: 检查的路径
        - exists: 路径是否存在
        - is_dir: 是否是目录
        - can_write: 是否有写入权限
        - can_create: 是否能创建子目录/文件
        - error: 错误信息（如果有）
    """
    result = {
        "path": path,
        "exists": False,
        "is_dir": False,
        "can_write": False,
        "can_create": False,
        "error": None
    }
    
    try:
        # 检查路径是否存在
        if os.path.exists(path):
            result["exists"] = True
            result["is_dir"] = os.path.isdir(path)
            
            if result["is_dir"]:
                # 检查写入权限
                result["can_write"] = os.access(path, os.W_OK)
                
                # 尝试创建测试文件
                test_file = os.path.join(path, f".write_test_{os.getpid()}")
                try:
                    with open(test_file, 'w') as f:
                        f.write("test")
                    os.remove(test_file)
                    result["can_create"] = True
                except Exception as e:
                    result["can_create"] = False
                    result["error"] = f"创建测试文件失败: {e}"
        else:
            # 路径不存在，尝试创建
            try:
                os.makedirs(path, exist_ok=True)
                result["exists"] = True
                result["is_dir"] = True
                result["can_write"] = True
                result["can_create"] = True
            except Exception as e:
                result["error"] = f"创建目录失败: {e}"
                
    except Exception as e:
        result["error"] = f"检查权限时出错: {e}"
    
    return result

def run_startup_permission_check():
    """启动时运行权限检查（仅在显式设置 REWARD_LOG_DIR 时检查）"""
    if not LOG_BASE_PATH:
        return True
    result = check_directory_write_permission(LOG_BASE_PATH)
    if not result["can_create"]:
        print(f"[启动检查] 警告: REWARD_LOG_DIR={LOG_BASE_PATH} 不可写: {result.get('error')}")
    return bool(result["can_create"])

# 模块加载时自动执行权限检查
_PERMISSION_CHECK_DONE = False
if not _PERMISSION_CHECK_DONE:
    try:
        run_startup_permission_check()
        _PERMISSION_CHECK_DONE = True
    except Exception as e:
        print(f"[启动检查] 权限检查过程出错: {e}")


def calculate_sample_timeout(image_count: int) -> float:
    """根据图片数量计算动态超时时间
    
    线性关系：IMAGE_MAX_COUNT张图片 对应 SAMPLE_TIMEOUT_BASE 时间
    超时时间限制在 [SAMPLE_TIMEOUT_MIN, SAMPLE_TIMEOUT_MAX] 范围内
    
    Args:
        image_count: 实际图片数量
        
    Returns:
        计算后的超时时间（秒），限制在最小值和最大值之间
    """
    if image_count <= 0:
        return SAMPLE_TIMEOUT_MIN
    
    # 线性计算：timeout = (image_count / IMAGE_MAX_COUNT) * SAMPLE_TIMEOUT_BASE
    timeout = (image_count / IMAGE_MAX_COUNT) * SAMPLE_TIMEOUT_BASE
    
    # 确保在最小值和最大值之间
    timeout = max(timeout, SAMPLE_TIMEOUT_MIN)
    timeout = min(timeout, SAMPLE_TIMEOUT_MAX)
    
    return timeout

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
        self._current_phase = "unknown"  # 当前阶段：train, val, test, unknown
    
    def update_activity(self, phase: str = None):
        """更新活动时间（每次调用compute_score时调用）
        
        Args:
            phase: 当前阶段，可选值：'train', 'val', 'test'。如果为None，则尝试自动检测
        """
        with self._lock:
            self._last_activity_time = time_module.time()
            self._activity_count += 1
            
            # 更新阶段信息
            if phase is not None:
                self._current_phase = phase
            else:
                # 尝试从环境变量获取阶段信息
                env_phase = os.environ.get('TRAINING_PHASE', '').lower()
                if env_phase in ('train', 'val', 'test', 'validation', 'eval', 'evaluation'):
                    if env_phase in ('validation', 'eval', 'evaluation'):
                        self._current_phase = 'val'
                    else:
                        self._current_phase = env_phase
                else:
                    # 如果环境变量也没有，尝试从调用栈检测
                    import inspect
                    try:
                        stack = inspect.stack()
                        # 检查调用栈中是否有 validate 或 _validate 函数
                        for frame_info in stack[1:10]:  # 检查前10层调用栈
                            func_name = frame_info.function.lower()
                            if 'validate' in func_name or '_validate' in func_name:
                                self._current_phase = 'val'
                                break
                            elif 'test' in func_name and 'train' not in func_name:
                                self._current_phase = 'test'
                                break
                        # 如果没有找到验证相关函数，默认为训练
                        if self._current_phase == "unknown":
                            self._current_phase = 'train'
                    except:
                        # 如果检测失败，保持当前值不变
                        pass
    
    def get_idle_time(self) -> float:
        """获取空闲时间（秒）"""
        with self._lock:
            return time_module.time() - self._last_activity_time
    
    def get_activity_count(self) -> int:
        """获取活动计数"""
        with self._lock:
            return self._activity_count
    
    def get_current_phase(self) -> str:
        """获取当前阶段"""
        with self._lock:
            return self._current_phase
    
    def _monitor_loop(self):
        """监控循环（后台线程）"""
        print(f"[活动监控] 启动监控线程，超时阈值: {self._timeout}秒 ({self._timeout/3600:.1f}小时)")
        print(f"[活动监控] debug模式持续时间: {self._debug_duration}秒 ({self._debug_duration/60:.1f}分钟)")
        
        while not self._stop_flag:
            time_module.sleep(self._check_interval)
            
            idle_time = self.get_idle_time()
            activity_count = self.get_activity_count()
            current_phase = self.get_current_phase()
            
            # 每10分钟打印一次状态
            if int(idle_time) % 600 < self._check_interval:
                phase_display = {
                    'train': '训练',
                    'val': '验证',
                    'test': '测试',
                    'unknown': '未知'
                }.get(current_phase, current_phase)
                print(f"[活动监控] 阶段: {phase_display}, 空闲时间: {idle_time/60:.1f}分钟, 活动计数: {activity_count}")
            
            # 检查是否已经在debug模式中
            if self._debug_triggered:
                with self._lock:
                    if self._debug_start_time is not None:
                        debug_elapsed = time_module.time() - self._debug_start_time
                        remaining = self._debug_duration - debug_elapsed
                        
                        # 每次检查都打印debug模式状态（因为检查间隔是5分钟）
                        current_phase = self.get_current_phase()
                        phase_display = {
                            'train': '训练',
                            'val': '验证',
                            'test': '测试',
                            'unknown': '未知'
                        }.get(current_phase, current_phase)
                        print(f"[活动监控] 阶段: {phase_display}, debug模式中，已持续: {debug_elapsed/60:.1f}分钟，剩余: {max(0, remaining)/60:.1f}分钟")
                        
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
                
                current_phase = self.get_current_phase()
                phase_display = {
                    'train': '训练',
                    'val': '验证',
                    'test': '测试',
                    'unknown': '未知'
                }.get(current_phase, current_phase)
                
                print("\n" + "!" * 80)
                print(f"[活动监控] ⚠️ 警告：已超过 {self._timeout/3600:.1f} 小时没有新的活动！")
                print(f"[活动监控] 当前阶段: {phase_display}")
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

def call_vlm_sync_test_mode(messages: list, timeout: int = TEST_MODE_TIMEOUT, retry_count: int = TEST_MODE_RETRY_COUNT) -> str:
    """
    测试模式的VLM调用，带重试机制和更宽松的熔断策略
    
    Args:
        messages: OpenAI格式的消息列表
        timeout: 超时时间（秒）
        retry_count: 重试次数
        
    Returns:
        VLM返回的内容，失败返回None
    """
    print(f"🧪 [call_vlm_sync_test_mode] 开始测试模式VLM调用 (timeout={timeout}s, retry={retry_count})")
    
    for attempt in range(retry_count + 1):
        if attempt > 0:
            print(f"🔄 [call_vlm_sync_test_mode] 第 {attempt + 1} 次尝试...")
            # 重试前等待一段时间
            time_module.sleep(min(attempt * 10, 30))
        
        # 检查熔断器（测试模式下更宽松）
        if _vlm_circuit_breaker.is_open():
            remaining = _vlm_circuit_breaker.get_remaining_time()
            if remaining > TEST_MODE_CIRCUIT_BREAKER_DURATION:
                print(f"⚠️  [call_vlm_sync_test_mode] 熔断器开启时间过长 ({remaining:.1f}s)，强制重置")
                _vlm_circuit_breaker.reset()
            else:
                print(f"⚠️  [call_vlm_sync_test_mode] 熔断器开启，等待 {remaining:.1f}s")
                if attempt < retry_count:
                    time_module.sleep(remaining + 1)
                    continue
                else:
                    return None
        
        # 获取信号量
        print(f"🚦 [call_vlm_sync_test_mode] 等待信号量...")
        _vlm_semaphore.acquire()
        print(f"✅ [call_vlm_sync_test_mode] 获得信号量，开始请求")
        
        try:
            client = OpenAI(api_key=VLM_API_KEY, base_url=VLM_API_BASE, timeout=timeout)
            
            # Add system prompt for lenient scoring (align with Gemini style)
            eval_system_prompt = {
                "role": "system",
                "content": (
                    "You are an expert image evaluation assistant. Your task is to judge whether an image satisfies given evaluation criteria (考点).\n"
                    "\n"
                    "IMPORTANT GUIDELINES for scoring:\n"
                    "- Be moderately lenient in your evaluation. If the image content approximately meets the requirement, it should be considered as 'accept'.\n"
                    "- Only give 'refuse' when the image clearly fails to meet the criterion.\n"
                    "- Focus on the overall intent and spirit of the criterion, not minor or trivial deviations.\n"
                    "- When in doubt, lean towards 'accept' rather than 'refuse'.\n"
                    "\n"
                    "Always respond in the exact JSON format requested."
                )
            }
            messages_with_system = [eval_system_prompt] + messages
            
            # 统计消息内容
            text_parts = 0
            image_parts = 0
            for msg in messages:
                if isinstance(msg.get('content'), list):
                    for part in msg['content']:
                        if part.get('type') == 'text':
                            text_parts += 1
                        elif part.get('type') == 'image_url':
                            image_parts += 1
                elif isinstance(msg.get('content'), str):
                    text_parts += 1
            
            print(f"📊 [call_vlm_sync_test_mode] 请求内容: {text_parts}个文本部分, {image_parts}个图片")
            print(f"🌐 [call_vlm_sync_test_mode] 发送请求到 {VLM_API_BASE} 模型 {VLM_MODEL}")
            
            request_start_time = time_module.time()
            response = client.chat.completions.create(
                model=VLM_MODEL,
                messages=messages_with_system,
                temperature=0.2,
            )
            request_end_time = time_module.time()
            
            content = response.choices[0].message.content
            print(f"✅ [call_vlm_sync_test_mode] 请求成功! 耗时: {request_end_time - request_start_time:.2f}s")
            print(f"📝 [call_vlm_sync_test_mode] 响应长度: {len(content) if content else 0} 字符")
            
            vlm_on_success()
            return content
            
        except Exception as e:
            request_end_time = time_module.time()
            error_type = type(e).__name__
            error_msg = str(e)
            
            print(f"❌ [call_vlm_sync_test_mode] 第 {attempt + 1} 次尝试失败: {error_type}: {error_msg}")
            print(f"⏱️  [call_vlm_sync_test_mode] 失败耗时: {request_end_time - request_start_time:.2f}s")
            
            # 根据错误类型决定是否重试
            should_retry = False
            if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                print(f"🔍 [call_vlm_sync_test_mode] 超时错误，可以重试")
                should_retry = True
            elif "connection" in error_msg.lower():
                print(f"🔍 [call_vlm_sync_test_mode] 连接错误，可以重试")
                should_retry = True
            elif "500" in error_msg or "internal server error" in error_msg.lower():
                print(f"🔍 [call_vlm_sync_test_mode] 服务器错误，可以重试")
                should_retry = True
            else:
                print(f"🔍 [call_vlm_sync_test_mode] 其他错误，不重试")
            
            # 只在最后一次尝试时触发熔断
            if attempt == retry_count:
                vlm_on_error()
            
            if not should_retry or attempt == retry_count:
                break
                
        finally:
            print(f"🚦 [call_vlm_sync_test_mode] 释放信号量")
            _vlm_semaphore.release()
    
    return None

# Maximum number of retries when garbled response is detected
VLM_GARBLED_RETRY_COUNT = 2
# Delay (seconds) before retrying after garbled response
VLM_GARBLED_RETRY_DELAY = 3


def _is_garbled_response(response: str) -> bool:
    """
    Detect garbled VLM output caused by inference engine issues (e.g. SGLang KV cache corruption).
    
    Garbled responses typically exhibit:
    - Excessive repeated characters like "!!!!!!!!!!"
    - Starting with '!' instead of valid JSON '{'
    - Very low character diversity (random token fragments)
    - Containing replacement characters (U+FFFD)
    
    Returns:
        True if the response appears garbled, False otherwise.
    """
    if not response or len(response.strip()) == 0:
        return True
    
    stripped = response.strip()
    
    # Normal JSON response should start with '{' — if it starts with '!' and no '{' nearby, likely garbled
    if stripped[0] == '!' and '{' not in stripped[:30]:
        print(f"⚠️  [_is_garbled_response] Detected garbled: starts with '!' without JSON opening")
        return True
    
    # Check for excessive repeated characters (e.g., "!!!!!!!!!!!!!")
    if len(stripped) > 10:
        unique_chars = set(stripped)
        if len(unique_chars) <= 3:
            print(f"⚠️  [_is_garbled_response] Detected garbled: only {len(unique_chars)} unique chars in {len(stripped)} char response")
            return True
    
    # Check for high ratio of '!' characters — normal JSON should have very few
    exclamation_count = stripped.count('!')
    if len(stripped) > 5 and exclamation_count / len(stripped) > 0.3:
        print(f"⚠️  [_is_garbled_response] Detected garbled: {exclamation_count}/{len(stripped)} chars are '!' ({exclamation_count/len(stripped)*100:.1f}%)")
        return True
    
    # Check for Unicode replacement characters (indicates encoding corruption)
    if '�' in stripped:
        print(f"⚠️  [_is_garbled_response] Detected garbled: contains Unicode replacement character (U+FFFD)")
        return True
    
    return False


def call_vlm_sync(messages: list, timeout: int = VLM_TIMEOUT) -> str:
    """
    同步VLM调用，带信号量限制和熔断保护
    
    Args:
        messages: OpenAI格式的消息列表
        timeout: 超时时间（秒）
        
    Returns:
        VLM返回的内容，失败返回None
    """
    print(f"🔗 [call_vlm_sync] 开始VLM调用 (timeout={timeout}s)")
    
    # 检查熔断器
    if _vlm_circuit_breaker.is_open():
        remaining = _vlm_circuit_breaker.get_remaining_time()
        print(f"⚠️  [call_vlm_sync] VLM熔断器开启，跳过调用，剩余 {remaining:.1f}s")
        return None
    
    # 获取信号量（限制本进程内的并发数）
    print(f"🚦 [call_vlm_sync] 等待信号量...")
    _vlm_semaphore.acquire()
    print(f"✅ [call_vlm_sync] 获得信号量，开始请求")
    
    try:
        client = OpenAI(api_key=VLM_API_KEY, base_url=VLM_API_BASE, timeout=timeout)
        
        # Add system prompt for lenient scoring (align with Gemini style)
        eval_system_prompt = {
            "role": "system",
            "content": (
                "You are an expert image evaluation assistant. Your task is to judge whether an image satisfies given evaluation criteria (考点).\n"
                "\n"
                "IMPORTANT GUIDELINES for scoring:\n"
                "- Be moderately lenient in your evaluation. If the image content roughly or approximately meets the requirement, it should be considered as 'accept'.\n"
                "- Only give 'refuse' when the image clearly and obviously fails to meet the criterion.\n"
                "- Focus on the overall intent and spirit of the criterion, not minor or trivial deviations.\n"
                "- When in doubt, lean towards 'accept' rather than 'refuse'.\n"
                "- Partial fulfillment of a criterion should still be scored as 'accept' if the main intent is satisfied.\n"
                "\n"
                "Always respond in the exact JSON format requested."
            )
        }
        messages_with_system = [eval_system_prompt] + messages
        
        # 统计消息内容
        text_parts = 0
        image_parts = 0
        for msg in messages:
            if isinstance(msg.get('content'), list):
                for part in msg['content']:
                    if part.get('type') == 'text':
                        text_parts += 1
                    elif part.get('type') == 'image_url':
                        image_parts += 1
            elif isinstance(msg.get('content'), str):
                text_parts += 1
        
        print(f"📊 [call_vlm_sync] 请求内容: {text_parts}个文本部分, {image_parts}个图片")
        print(f"🌐 [call_vlm_sync] 发送请求到 {VLM_API_BASE} 模型 {VLM_MODEL}")
        
        request_start_time = time_module.time()
        response = client.chat.completions.create(
            model=VLM_MODEL,
            messages=messages_with_system,
            temperature=0.2,
        )
        request_end_time = time_module.time()
        
        content = response.choices[0].message.content
        print(f"✅ [call_vlm_sync] 请求成功! 耗时: {request_end_time - request_start_time:.2f}s")
        print(f"📝 [call_vlm_sync] 响应长度: {len(content) if content else 0} 字符")
        print(f"📝 [call_vlm_sync] 响应原文(前200字符): {content[:200] if content else 'None'}")
        
        # Garbled response detection and retry
        if content and _is_garbled_response(content):
            print(f"🔄 [call_vlm_sync] 检测到乱码响应，开始重试 (最多{VLM_GARBLED_RETRY_COUNT}次)...")
            print(f"   原始响应: {repr(content[:200])}")
            
            for retry_idx in range(VLM_GARBLED_RETRY_COUNT):
                print(f"🔄 [call_vlm_sync] 乱码重试 {retry_idx + 1}/{VLM_GARBLED_RETRY_COUNT}，等待{VLM_GARBLED_RETRY_DELAY}秒...")
                time_module.sleep(VLM_GARBLED_RETRY_DELAY)
                
                try:
                    retry_start_time = time_module.time()
                    retry_response = client.chat.completions.create(
                        model=VLM_MODEL,
                        messages=messages_with_system,
                        temperature=0.2,
                    )
                    retry_end_time = time_module.time()
                    
                    retry_content = retry_response.choices[0].message.content
                    print(f"📝 [call_vlm_sync] 重试{retry_idx + 1}响应(前200字符): {retry_content[:200] if retry_content else 'None'}")
                    print(f"⏱️  [call_vlm_sync] 重试{retry_idx + 1}耗时: {retry_end_time - retry_start_time:.2f}s")
                    
                    if retry_content and not _is_garbled_response(retry_content):
                        print(f"✅ [call_vlm_sync] 重试{retry_idx + 1}成功，获得正常响应")
                        vlm_on_success()
                        return retry_content
                    else:
                        print(f"⚠️  [call_vlm_sync] 重试{retry_idx + 1}仍为乱码: {repr(retry_content[:100]) if retry_content else 'None'}")
                except Exception as retry_e:
                    print(f"❌ [call_vlm_sync] 重试{retry_idx + 1}异常: {type(retry_e).__name__}: {str(retry_e)}")
            
            # All retries exhausted, still garbled — return None to indicate failure
            print(f"❌ [call_vlm_sync] 乱码重试{VLM_GARBLED_RETRY_COUNT}次均失败，返回None")
            vlm_on_error()
            return None
        
        vlm_on_success()
        return content
        
    except Exception as e:
        request_end_time = time_module.time()
        error_type = type(e).__name__
        error_msg = str(e)
        
        print(f"❌ [call_vlm_sync] 请求失败: {error_type}: {error_msg}")
        print(f"⏱️  [call_vlm_sync] 失败耗时: {request_end_time - request_start_time:.2f}s")
        
        # 详细错误分析
        if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
            print(f"🔍 [call_vlm_sync] 错误分析: 请求超时，可能原因:")
            print(f"   - VLM服务响应慢")
            print(f"   - 网络延迟高")
            print(f"   - 服务器负载过高")
        elif "connection" in error_msg.lower():
            print(f"🔍 [call_vlm_sync] 错误分析: 连接问题，可能原因:")
            print(f"   - VLM服务未启动")
            print(f"   - 网络不通")
            print(f"   - 防火墙阻止")
        elif "404" in error_msg or "not found" in error_msg.lower():
            print(f"🔍 [call_vlm_sync] 错误分析: 资源未找到，可能原因:")
            print(f"   - API路径错误")
            print(f"   - 模型名称错误")
        elif "401" in error_msg or "unauthorized" in error_msg.lower():
            print(f"🔍 [call_vlm_sync] 错误分析: 认证失败，可能原因:")
            print(f"   - API Key错误")
            print(f"   - 权限不足")
        elif "400" in error_msg or "bad request" in error_msg.lower():
            print(f"🔍 [call_vlm_sync] 错误分析: 请求格式错误，可能原因:")
            print(f"   - 消息格式不正确")
            print(f"   - 图片格式不支持")
            print(f"   - 参数错误")
        elif "500" in error_msg or "internal server error" in error_msg.lower():
            print(f"🔍 [call_vlm_sync] 错误分析: 服务器内部错误，可能原因:")
            print(f"   - VLM服务异常")
            print(f"   - 模型加载失败")
            print(f"   - 资源不足")
        else:
            print(f"🔍 [call_vlm_sync] 错误分析: 未知错误类型")
        
        vlm_on_error()
        return None
    finally:
        # 无论成功失败都释放信号量
        print(f"🚦 [call_vlm_sync] 释放信号量")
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
    print(f"📥 [download_image_sync] 开始下载图片: {image_url[:80]}...")
    
    try:
        download_start_time = time_module.time()
        
        # 优先直连；若显式配置了 IMAGE_PROXY 则先尝试代理
        response = None
        download_method = "直连"
        if IMAGE_PROXY:
            proxy = {"http": IMAGE_PROXY, "https": IMAGE_PROXY}
            try:
                print(f"🌐 [download_image_sync] 尝试通过代理下载: {IMAGE_PROXY}")
                response = requests.get(image_url, proxies=proxy, timeout=IMAGE_PROXY_TIMEOUT)
                download_method = "代理"
            except Exception as proxy_e:
                print(f"⚠️  [download_image_sync] 代理下载失败: {proxy_e}, 尝试直连")
                response = None
        if response is None:
            response = requests.get(image_url, timeout=IMAGE_DIRECT_TIMEOUT)
            download_method = "直连"
        
        download_end_time = time_module.time()
        print(f"🌐 [download_image_sync] {download_method}下载耗时: {download_end_time - download_start_time:.2f}s")
        
        if response.status_code != 200:
            print(f"❌ [download_image_sync] HTTP状态码错误: {response.status_code}")
            return None
        
        image_data = response.content
        print(f"📊 [download_image_sync] 下载完成，图片大小: {len(image_data)} bytes")
        
        # 确定格式
        if image_url.endswith(('.jpg', '.jpeg')):
            image_format = 'jpeg'
        elif image_url.endswith('.png'):
            image_format = 'png'
        else:
            image_format = 'png'
        
        print(f"🖼️  [download_image_sync] 图片格式: {image_format}")
        
        # Resize
        process_start_time = time_module.time()
        image = Image.open(io.BytesIO(image_data))
        width, height = image.size
        print(f"📐 [download_image_sync] 原始尺寸: {width}x{height}")
        
        if max(width, height) > max_size:
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            print(f"🔄 [download_image_sync] 调整尺寸到: {new_width}x{new_height}")
        else:
            print(f"✅ [download_image_sync] 尺寸无需调整")
        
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
        
        process_end_time = time_module.time()
        print(f"🔄 [download_image_sync] 图片处理耗时: {process_end_time - process_start_time:.2f}s")
        print(f"✅ [download_image_sync] 转换完成，base64长度: {len(base64_str)} 字符")
        
        return f"data:image/{image_format};base64,{base64_str}"
        
    except Exception as e:
        print(f"❌ [download_image_sync] 下载失败: {type(e).__name__}: {e}")
        return None


# 全局计数器，用于跟踪轨迹打印
_trajectory_counter = 0
_first_perfect_score_printed = False
_trajectory_counter_lock = threading.Lock()


def save_perfect_score_details(
    trajectory_id: int,
    solution_str: str,
    gt_str: str,
    reward_score: float,
    plan_reward: float,
    format_reward: float,
    tool_call_score: float,
    result_reward: float,
    reflection_reward: float,
    reflection_result: dict,
    explain_match: str,
    ratios: dict,
    trajectory_reflection_reward: float = None,
    trajectory_reflection_result: dict = None
):
    """
    保存满分reward的详细数据到独立文件夹
    
    功能说明：
    - 为每个满分reward创建独立的文件夹，避免多卡训练时数据覆盖
    - 保存完整轨迹、各reward评估细节、reflection评估细节
    - 方便后续分析和调试
    
    保存的文件结构：
    PERFECT_SCORE_LOG_PATH/
    └── perfect_score_YYYYMMDD_HHMMSS_uuid/
        ├── 00_summary.json          # 总体概览（reward分数、配置等）
        ├── 01_trajectory.txt        # 完整轨迹文本
        ├── 02_gt_info.json          # ground truth信息
        ├── 03_reward_details.json   # 各reward评估细节
        ├── 04_reflection_result.json # reflection评估结果
        ├── 05_trajectory_reflection.json # 轨迹reflection评估详情（增强模式）
        └── 06_all_reflections.json  # 轨迹中所有reflection的详细分析
    
    Args:
        trajectory_id: 轨迹ID
        solution_str: 完整轨迹字符串
        gt_str: ground truth字符串
        reward_score: 最终奖励得分
        plan_reward: 计划奖励
        format_reward: 格式奖励
        tool_call_score: 工具调用得分
        result_reward: 结果奖励
        reflection_reward: 反思奖励
        reflection_result: 反思评估结果
        explain_match: Plan评估说明
        ratios: 奖励权重配置
        trajectory_reflection_reward: 轨迹reflection准确度得分（增强模式）
        trajectory_reflection_result: 轨迹reflection评估详情（增强模式）
    """
    if not ENABLE_PERFECT_SCORE_LOGGING:
        return
    
    try:
        # 创建独立的文件夹，使用时间戳+UUID确保唯一性
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        unique_id = uuid4().hex[:8]
        worker_id = os.getpid()  # 使用进程ID区分不同worker
        
        folder_name = f"perfect_score_{timestamp}_{worker_id}_{unique_id}"
        folder_path = os.path.join(PERFECT_SCORE_LOG_PATH, folder_name)
        os.makedirs(folder_path, exist_ok=True)
        
        print(f"\n{'='*80}")
        print(f"[满分Reward] 保存满分轨迹详细数据到: {folder_path}")
        print(f"{'='*80}")
        
        # ========== 1. 保存总体概览 ==========
        summary = {
            "trajectory_id": trajectory_id,
            "worker_pid": worker_id,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "final_reward_score": reward_score,
            "reward_breakdown": {
                "plan_reward": plan_reward,
                "format_reward": format_reward,
                "tool_call_score": tool_call_score,
                "result_reward": result_reward,
                "reflection_reward": reflection_reward,
            },
            "ratios": ratios,
            "reflection_enhanced_reward_enabled": REFLECTION_ENHANCED_REWARD,
            "trajectory_reflection_reward": trajectory_reflection_reward,
            "config": {
                "VLM_MODEL": VLM_MODEL,
                "IMAGE_MAX_COUNT": IMAGE_MAX_COUNT,
                "START_END_REFLECT": START_END_REFLECT,
                "RESULT_SCORE_MODE": RESULT_SCORE_MODE,
            }
        }
        with open(os.path.join(folder_path, "00_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        # ========== 2. 保存完整轨迹 ==========
        with open(os.path.join(folder_path, "01_trajectory.txt"), "w", encoding="utf-8") as f:
            f.write(solution_str)
        
        # ========== 3. 保存GT信息 ==========
        try:
            gt_dict = json.loads(gt_str)
            with open(os.path.join(folder_path, "02_gt_info.json"), "w", encoding="utf-8") as f:
                json.dump(gt_dict, f, ensure_ascii=False, indent=2)
        except:
            with open(os.path.join(folder_path, "02_gt_info.txt"), "w", encoding="utf-8") as f:
                f.write(gt_str)
        
        # ========== 4. 保存各Reward评估细节 ==========
        reward_details = {
            "plan_reward": {
                "score": plan_reward,
                "explain_match": explain_match,
                "description": "Plan相似度打分：评估模型生成的plan是否符合用户需求"
            },
            "format_reward": {
                "score": format_reward,
                "description": "格式奖励：检查各轮对话格式是否符合要求（think/plan/reflection/tool_call/answer标签）"
            },
            "tool_call_score": {
                "score": tool_call_score,
                "description": "工具调用奖励：评估工具调用是否成功"
            },
            "result_reward": {
                "score": result_reward,
                "description": "结果奖励：评估生成的图片/视频数量是否符合用户要求"
            },
            "reflection_reward": {
                "score": reflection_reward,
                "description": "反思奖励：使用VLM对生成的图片进行考点评分"
            }
        }
        with open(os.path.join(folder_path, "03_reward_details.json"), "w", encoding="utf-8") as f:
            json.dump(reward_details, f, ensure_ascii=False, indent=2)
        
        # ========== 5. 保存Reflection评估结果 ==========
        if reflection_result:
            with open(os.path.join(folder_path, "04_reflection_result.json"), "w", encoding="utf-8") as f:
                json.dump(reflection_result, f, ensure_ascii=False, indent=2)
        
        # ========== 6. 保存轨迹Reflection评估详情（增强模式） ==========
        if REFLECTION_ENHANCED_REWARD and trajectory_reflection_result:
            with open(os.path.join(folder_path, "05_trajectory_reflection.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "trajectory_reflection_reward": trajectory_reflection_reward,
                    "details": trajectory_reflection_result
                }, f, ensure_ascii=False, indent=2)
        
        # ========== 7. 提取并保存轨迹中所有Reflection的详细分析 ==========
        # 这是最重要的部分，用于查看每一步reflection是否符合要求
        all_reflections_analysis = extract_and_analyze_all_reflections(solution_str, gt_str)
        with open(os.path.join(folder_path, "06_all_reflections.json"), "w", encoding="utf-8") as f:
            json.dump(all_reflections_analysis, f, ensure_ascii=False, indent=2)
        
        print(f"[满分Reward] 数据保存完成，共{len(os.listdir(folder_path))}个文件")
        print(f"{'='*80}\n")
        
    except Exception as e:
        print(f"[满分Reward] 保存满分数据失败: {e}")
        import traceback
        traceback.print_exc()


def extract_and_analyze_all_reflections(solution_str: str, gt_str: str) -> dict:
    """
    提取并分析轨迹中所有的reflection
    
    功能说明：
    - 从轨迹中提取所有reflection及其上下文（tool_call、tool_response）
    - 分析每个reflection的结构和结论
    - 返回详细的分析结果，方便人工检查每一步是否符合要求
    
    Args:
        solution_str: 完整轨迹字符串
        gt_str: ground truth字符串
        
    Returns:
        包含所有reflection详细分析的字典
    """
    try:
        # 解析gt_str获取用户问题和考点
        gt_dict = json.loads(gt_str)
        user_question = gt_dict.get('question', '')
        prompt_list = gt_dict.get('prompt_list', [])
    except:
        user_question = ""
        prompt_list = []
    
    # 提取所有reflection
    reflections = extract_reflections_from_trajectory(solution_str)
    
    analysis_result = {
        "user_question": user_question,
        "prompt_list": prompt_list,
        "total_reflections": len(reflections),
        "reflections": []
    }
    
    for idx, ref in enumerate(reflections, 1):
        reflection_content = ref.get('reflection_content', '')
        tool_call = ref.get('tool_call', '')
        tool_response = ref.get('tool_response', '')
        
        # 解析tool_call获取工具名称和prompt
        tool_name = ""
        tool_prompt = ""
        try:
            if tool_call:
                tool_call_json = json.loads(tool_call)
                tool_name = tool_call_json.get('name', '')
                arguments = tool_call_json.get('arguments', {})
                tool_prompt = arguments.get('prompt', '') or arguments.get('text', '') or arguments.get('query', '')
        except:
            pass
        
        # 从tool_response中提取图片URL
        url_pattern = r'https?://[^\s"\'<>]+\.(?:png|jpg|jpeg|gif|webp)'
        image_urls = re.findall(url_pattern, tool_response, re.IGNORECASE)
        
        # 分析reflection的结论
        conclusion = "未知"
        if "综合评估结论：符合" in reflection_content or "综合评估结论: 符合" in reflection_content:
            conclusion = "符合"
        elif "综合评估结论：不符合" in reflection_content or "综合评估结论: 不符合" in reflection_content:
            conclusion = "不符合"
        
        # 提取各维度的评估
        dimensions = []
        # 基础维度
        dimension_patterns = [
            (r"1\.\s*主要主体-名词[：:](.*?)(?=2\.|$)", "主要主体-名词"),
            (r"2\.\s*风格[：:](.*?)(?=3\.|$)", "风格"),
            (r"3\.\s*主要主体-关键属性[：:](.*?)(?=4\.|$)", "主要主体-关键属性"),
            (r"4\.\s*场景-名词[：:](.*?)(?=5\.|$)", "场景-名词"),
            (r"5\.\s*主要主体-动作[：:](.*?)(?=6\.|$)", "主要主体-动作"),
            (r"6\.\s*文字准确性[：:](.*?)(?=7\.|【|$)", "文字准确性"),
            (r"7\.\s*多图间的主体一致性[：:](.*?)(?=8\.|$)", "多图间的主体一致性"),
            (r"8\.\s*多图间的风格一致性[：:](.*?)(?=9\.|$)", "多图间的风格一致性"),
            (r"9\.\s*多图间的场景一致性[：:](.*?)(?=综合|$)", "多图间的场景一致性"),
        ]
        
        for pattern, dim_name in dimension_patterns:
            match = re.search(pattern, reflection_content, re.DOTALL)
            if match:
                dim_content = match.group(1).strip()[:200]  # 截取前200字符
                dimensions.append({
                    "dimension": dim_name,
                    "content": dim_content
                })
        
        reflection_analysis = {
            "index": idx,
            "tool_name": tool_name,
            "tool_prompt": tool_prompt[:500] + "..." if len(tool_prompt) > 500 else tool_prompt,
            "image_urls": image_urls,
            "conclusion": conclusion,
            "dimensions": dimensions,
            "full_reflection_content": reflection_content,
            "tool_response_preview": tool_response[:500] + "..." if len(tool_response) > 500 else tool_response
        }
        
        analysis_result["reflections"].append(reflection_analysis)
    
    return analysis_result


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
    log_type: str = "first_trajectory",
    trajectory_reflection_reward: float = None,
    trajectory_reflection_result: dict = None
):
    """打印详细的reward打分细节
    
    Args:
        trajectory_id: 轨迹ID
        reward_score: 最终奖励得分
        plan_reward: 计划奖励
        format_reward: 格式奖励
        tool_call_score: 工具调用得分
        result_reward: 结果奖励
        reflection_reward: 反思奖励（如果启用增强模式，这是增强后的值）
        reflection_result: 反思评估结果详情
        explain_match: Plan评估说明
        ratios: 奖励权重配置
        log_type: 日志类型（first_trajectory/first_perfect_score）
        trajectory_reflection_reward: [增强模式] 轨迹reflection准确度得分
        trajectory_reflection_result: [增强模式] 轨迹reflection评估详情
    """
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
    
    # 打印增强型Reflection奖励详情
    if REFLECTION_ENHANCED_REWARD and trajectory_reflection_reward is not None:
        print("-" * 40)
        print("[增强型Reflection奖励详情]")
        print(f"  - trajectory_reflection_reward (轨迹reflection准确度): {trajectory_reflection_reward:.4f}")
        if trajectory_reflection_result:
            print(f"    - 评估成功: {trajectory_reflection_result.get('success', False)}")
            print(f"    - reflection准确: {trajectory_reflection_result.get('is_accurate', 'N/A')}")
            print(f"    - 原因: {trajectory_reflection_result.get('reason', 'N/A')[:100]}")
            print(f"    - 轨迹中reflection总数: {trajectory_reflection_result.get('total_reflections', 0)}")
            print(f"    - 选中的reflection索引: {trajectory_reflection_result.get('selected_index', -1) + 1}")
        print(f"  - 增强公式: trajectory_reflection_reward * plan_reward * result_reflection_reward")
        print(f"  - 注意: reflection_reward已经是增强后的值")
    
    print("-" * 40)
    print(f"奖励权重配置: {ratios}")
    print(f"增强型Reflection奖励: {'启用' if REFLECTION_ENHANCED_REWARD else '禁用'}")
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
            print(f"[样本超时] 超时范围: [{SAMPLE_TIMEOUT_MIN}秒, {SAMPLE_TIMEOUT_MAX}秒] = [{SAMPLE_TIMEOUT_MIN/60:.1f}分钟, {SAMPLE_TIMEOUT_MAX/60:.1f}分钟]")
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
        # 奖励权重
        ratios = {
            'tool_call': 1,
            'format': 1,
            'result': 1,
            #'trajectory': 1,
            'reflection': 1,
            'plan': 1,
        }
        # 如果启用ADD_TRAJECTORY_REFLECTION_REWARD，添加trajectory_reflection权重
        if ADD_TRAJECTORY_REFLECTION_REWARD:
            ratios['trajectory_reflection'] = 1

        sum_ratio = sum(ratios.values())

        # 提取工具调用列表
        tool_call_list = extract_tool_calls(solution_str)

        # 1. plan奖励
        plan_reward, explain_match = plan_simi_score(solution_str, gt_str)
        plan_reward = min(1.0, max(0.0, plan_reward))
        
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

        # 6. 反思奖励（result reflection reward，基于生成图片的考点评估）
        reflection_reward, reflection_result = reflection_score(solution_str, gt_str)
        
        # 检查超时
        if _check_sample_timeout("reflection_score", gt_str, solution_str):
            return SAMPLE_TIMEOUT_SCORE

        # 保存原始reflection_reward值，用于PLAN_REFLECTION_MAX_REWARD计算
        raw_reflection_reward = reflection_reward

        # ==================== 增强型Reflection奖励计算 ====================
        # 当REFLECTION_ENHANCED_REWARD=True时，启用以下增强奖励计算：
        # 1. trajectory_reflection_reward: 随机选取轨迹中的1个reflection进行VLM评估
        #    - 准确的reflection给TRAJECTORY_REFLECTION_ACCURATE_SCORE分（默认1分）
        #    - 不准确的reflection给TRAJECTORY_REFLECTION_INACCURATE_SCORE分（默认0.5分）
        # 2. plan_driven_reflection_reward: result_reflection_reward乘上plan_reward作为系数
        # 3. 最终reflection奖励 = trajectory_reflection_reward * plan_reward * result_reflection_reward
        
        trajectory_reflection_reward = 1.0  # 默认值
        trajectory_reflection_result = None  # 用于日志记录
        trajectory_reflection_computed = False  # 标记是否已经计算过trajectory_reflection_reward
        
        if REFLECTION_ENHANCED_REWARD:
            # ========== 规则1: trajectory reflection reward ==========
            # 功能：随机选取轨迹中的1个reflection进行VLM评估
            # 评估标准：reflection的分析是否与实际图片内容一致
            # 得分：准确=1分，不准确=0.5分
            print(f"[compute_score] 启用增强型Reflection奖励计算")
            
            if TRAJECTORY_REFLECTION_REWARD:
                trajectory_reflection_reward, trajectory_reflection_result = evaluate_trajectory_reflection(solution_str, gt_str)
                trajectory_reflection_computed = True
                
                # 检查超时
                if _check_sample_timeout("trajectory_reflection_score", gt_str, solution_str):
                    return SAMPLE_TIMEOUT_SCORE
                
                print(f"[compute_score] trajectory_reflection_reward = {trajectory_reflection_reward:.4f}")
            else:
                print(f"[compute_score] TRAJECTORY_REFLECTION_REWARD=False，跳过轨迹reflection奖励计算，使用默认值1.0")
        
        # ==================== 计算trajectory_reflection_reward（用于ADD_TRAJECTORY_REFLECTION_REWARD） ====================
        # 如果启用ADD_TRAJECTORY_REFLECTION_REWARD，需要计算trajectory_reflection_reward
        # 如果已经在REFLECTION_ENHANCED_REWARD模式下计算过，则不需要重复计算
        if ADD_TRAJECTORY_REFLECTION_REWARD and not trajectory_reflection_computed:
            # 独立计算trajectory_reflection_reward（不用于增强reflection_reward，而是直接加入最终奖励）
            print(f"[compute_score] 启用ADD_TRAJECTORY_REFLECTION_REWARD，计算trajectory_reflection_reward")
            trajectory_reflection_reward, trajectory_reflection_result = evaluate_trajectory_reflection(solution_str, gt_str)
            
            # 检查超时
            if _check_sample_timeout("trajectory_reflection_score", gt_str, solution_str):
                return SAMPLE_TIMEOUT_SCORE
            
            print(f"[compute_score] trajectory_reflection_reward = {trajectory_reflection_reward:.4f}")
        
        if REFLECTION_ENHANCED_REWARD:
            
            # ========== 规则2: plan-driven reflection reward ==========
            # 功能：result_reflection_reward乘上plan_reward作为系数
            # 计算：plan_driven_reflection_reward = result_reflection_reward * plan_reward
            # 含义：plan质量越高，reflection的权重越大
            
            # 最终reflection奖励 = trajectory_reflection_reward * plan_reward * result_reflection_reward
            # 这里的reflection_reward是result_reflection_reward
            # 当TRAJECTORY_REFLECTION_REWARD=False时，trajectory_reflection_reward使用默认值1.0
            enhanced_reflection_reward = trajectory_reflection_reward * plan_reward * reflection_reward
            
            print(f"[compute_score] 增强型Reflection奖励计算:")
            print(f"    - trajectory_reflection_reward (轨迹reflection准确度) = {trajectory_reflection_reward:.4f}")
            print(f"    - plan_reward (计划质量系数) = {plan_reward:.4f}")
            print(f"    - result_reflection_reward (结果reflection评分) = {reflection_reward:.4f}")
            print(f"    - enhanced_reflection_reward = {trajectory_reflection_reward:.4f} * {plan_reward:.4f} * {reflection_reward:.4f} = {enhanced_reflection_reward:.4f}")
            
            # 使用增强后的reflection奖励
            reflection_reward = ratios['reflection'] * enhanced_reflection_reward
        else:
            # 原有逻辑：直接使用result_reflection_reward
            reflection_reward = ratios['reflection'] * reflection_reward

        # 计算最终奖励
        # reward_score = plan_reward * ((tool_call_score + format_reward + result_reward  + reflection_reward) / sum_ratio)
        
        # ==================== 增强型Plan-Reflection奖励计算 ====================
        if PLAN_REFLECTION_MAX_REWARD:
            # 使用增强公式计算plan-reflection奖励
            # 最终(plan_reward + reflection_reward)奖励 = (plan_reward + reflection_reward + max(plan_reward, reflection_reward)) / 3.0 * 2.0
            enhanced_plan_reflection_reward_raw = (plan_reward + raw_reflection_reward + max(plan_reward, raw_reflection_reward)) / 3.0 * 2.0
            
            print(f"[compute_score] 启用增强型Plan-Reflection奖励计算:")
            print(f"    - plan_reward (原始值) = {plan_reward:.4f}")
            print(f"    - raw_reflection_reward (原始值) = {raw_reflection_reward:.4f}")
            print(f"    - max(plan_reward, raw_reflection_reward) = {max(plan_reward, raw_reflection_reward):.4f}")
            print(f"    - enhanced_plan_reflection_reward_raw = ({plan_reward:.4f} + {raw_reflection_reward:.4f} + {max(plan_reward, raw_reflection_reward):.4f}) / 3.0 * 2.0 = {enhanced_plan_reflection_reward_raw:.4f}")
            
            reward_score = enhanced_plan_reflection_reward_raw + tool_call_score + format_reward + result_reward
        else:
            # 原有逻辑：直接相加
            reward_score = plan_reward + reflection_reward + tool_call_score + format_reward + result_reward
        
        # ==================== 添加trajectory_reflection_reward到最终奖励 ====================
        if ADD_TRAJECTORY_REFLECTION_REWARD:
            # 将trajectory_reflection_reward乘以权重后加入最终奖励
            trajectory_reflection_reward_weighted = ratios['trajectory_reflection'] * trajectory_reflection_reward
            reward_score = reward_score + trajectory_reflection_reward_weighted
            print(f"[compute_score] 添加trajectory_reflection_reward到最终奖励:")
            print(f"    - trajectory_reflection_reward = {trajectory_reflection_reward:.4f}")
        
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
                log_type="first_trajectory",
                trajectory_reflection_reward=trajectory_reflection_reward if (REFLECTION_ENHANCED_REWARD and TRAJECTORY_REFLECTION_REWARD) else None,
                trajectory_reflection_result=trajectory_reflection_result if (REFLECTION_ENHANCED_REWARD and TRAJECTORY_REFLECTION_REWARD) else None
            )

        # 打印第一个满分(1.0)轨迹的详细打分细节，并保存详细数据
        with _trajectory_counter_lock:
            if not _first_perfect_score_printed and abs(reward_score - 1.0) < 1e-6:
                _first_perfect_score_printed = True
                
                # 打印详细日志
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
                    log_type="first_perfect_score",
                    trajectory_reflection_reward=trajectory_reflection_reward if REFLECTION_ENHANCED_REWARD else None,
                    trajectory_reflection_result=trajectory_reflection_result if REFLECTION_ENHANCED_REWARD else None
                )
                
                # 保存满分reward的详细数据到独立文件夹
                # 包含完整轨迹、各reward评估细节、reflection评估细节
                save_perfect_score_details(
                    trajectory_id=current_trajectory_id,
                    solution_str=solution_str,
                    gt_str=gt_str,
                    reward_score=reward_score,
                    plan_reward=plan_reward,
                    format_reward=format_reward,
                    tool_call_score=tool_call_score,
                    result_reward=result_reward,
                    reflection_reward=reflection_reward,
                    reflection_result=reflection_result,
                    explain_match=explain_match,
                    ratios=ratios,
                    trajectory_reflection_reward=trajectory_reflection_reward if REFLECTION_ENHANCED_REWARD else None,
                    trajectory_reflection_result=trajectory_reflection_result if REFLECTION_ENHANCED_REWARD else None
                )

        # 打印所有reward的值（控制台日志）
        print("\n" + "="*80)
        print(f"📊 [Reward详细打分] 轨迹ID: {current_trajectory_id}")
        print("="*80)
        print(f"🎯 最终奖励得分 (final_reward_score): {reward_score:.6f}")
        print("-"*80)
        print("📋 各项奖励明细:")
        print(f"  • plan_reward (计划奖励):             {plan_reward:.6f}")
        print(f"  • format_reward (格式奖励):           {format_reward:.6f}")
        print(f"  • tool_call_score (工具调用得分):     {tool_call_score:.6f}")
        print(f"  • result_reward (结果奖励):           {result_reward:.6f}")
        print(f"  • reflection_reward (反思奖励):       {reflection_reward:.6f}")
        if ADD_TRAJECTORY_REFLECTION_REWARD:
            print(f"  • trajectory_reflection_reward (轨迹反思): {trajectory_reflection_reward:.6f}")
        print("-"*80)
        print(f"⚖️  奖励权重配置 (ratios): {ratios}")
        print(f"📐 权重总和 (sum_ratio): {sum_ratio}")
        print("-"*80)
        print(f"🔍 增强型Reflection奖励: {'✅ 启用' if REFLECTION_ENHANCED_REWARD else '❌ 禁用'}")
        print(f"🔍 添加轨迹Reflection奖励: {'✅ 启用' if ADD_TRAJECTORY_REFLECTION_REWARD else '❌ 禁用'}")
        print(f"🔍 Plan-Reflection最大奖励: {'✅ 启用' if PLAN_REFLECTION_MAX_REWARD else '❌ 禁用'}")
        print("="*80 + "\n")

        # 可选日志记录（设置环境变量 REWARD_LOG_DIR 开启）
        if LOG_BASE_PATH:
            base_path = LOG_BASE_PATH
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
                # 增强型Reflection奖励相关字段
                "reflection_enhanced_reward_enabled": REFLECTION_ENHANCED_REWARD,
                "trajectory_reflection_reward": trajectory_reflection_reward if (REFLECTION_ENHANCED_REWARD or ADD_TRAJECTORY_REFLECTION_REWARD) else None,
                "trajectory_reflection_result": trajectory_reflection_result if (REFLECTION_ENHANCED_REWARD or ADD_TRAJECTORY_REFLECTION_REWARD) else None,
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

    # 提取所有图片URL（排除标点与XML闭合符，并兼容 webp）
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


# ==================== 增强型Reflection奖励函数 ====================

def extract_reflections_from_trajectory(solution_str: str) -> List[Dict[str, Any]]:
    """
    从轨迹中提取所有reflection内容及其上下文
    
    功能说明：
    - 使用正则表达式从solution_str中提取所有<reflection>...</reflection>标签内容
    - 同时提取每个reflection对应的完整上下文：
      - <tool_call>: 工具调用内容（包含调用的工具名称和参数，如prompt内容）
      - <tool_response>: 工具返回结果（包含生成的图片URL等）
    - 轨迹结构为：<tool_call> → <tool_response> → <reflection>
    - 返回包含reflection内容和完整上下文的字典列表
    
    Args:
        solution_str: 完整的轨迹字符串，包含多轮对话
        
    Returns:
        List[Dict]: 每个元素包含：
            - 'reflection_content': reflection标签内的文本内容
            - 'tool_call': 该reflection对应的工具调用内容（包含prompt等参数）
            - 'tool_response': 该reflection对应的工具返回结果（包含图片URL等）
            - 'position': reflection在原文中的位置索引
    """
    reflections = []
    
    # 提取所有reflection标签内容及其位置
    reflection_pattern = re.compile(r'<reflection>(.*?)</reflection>', re.DOTALL)
    for match in reflection_pattern.finditer(solution_str):
        reflection_content = match.group(1).strip()
        position = match.start()
        
        # 如果reflection内容为空，跳过
        if not reflection_content:
            continue
        
        # 查找该reflection之前的文本
        text_before_reflection = solution_str[:position]
        
        # 查找该reflection之前最近的tool_call（工具调用内容）
        # tool_call包含调用的工具名称和参数（如prompt、参考图URL等）
        tool_call_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)
        tool_calls = tool_call_pattern.findall(text_before_reflection)
        tool_call = tool_calls[-1].strip() if tool_calls else ""
        
        # 查找该reflection之前最近的tool_response（工具返回结果）
        # tool_response包含生成的图片URL等
        tool_response_pattern = re.compile(r'<tool_response>(.*?)</tool_response>', re.DOTALL)
        tool_responses = tool_response_pattern.findall(text_before_reflection)
        tool_response = tool_responses[-1].strip() if tool_responses else ""
        
        reflections.append({
            'reflection_content': reflection_content,
            'tool_call': tool_call,  # 工具调用内容（包含prompt等参数）
            'tool_response': tool_response,  # 工具返回结果（包含图片URL等）
            'position': position
        })
    
    return reflections


def evaluate_trajectory_reflection(solution_str: str, gt_str: str) -> tuple:
    """
    轨迹Reflection评估函数（增强型奖励规则1）
    
    功能说明：
    1. 从轨迹中提取所有reflection
    2. 选取轨迹前2个reflection进行VLM评估（减轻VLM负荷）
    3. 评估每个reflection的分析是否准确、合理
    4. 准确的reflection给TRAJECTORY_REFLECTION_ACCURATE_SCORE分（默认1分）
    5. 不准确的reflection给TRAJECTORY_REFLECTION_INACCURATE_SCORE分（默认0.5分）
    6. 最终reflection评分为这2个reflection评分的均值
    
    评估标准：检查reflection的分析和结论（符合/不符合）是否合理
    
    Args:
        solution_str: 完整的轨迹字符串
        gt_str: ground truth字符串，包含用户原始问题
        
    Returns:
        tuple: (score, result_dict)
            - score: 前2个reflection评分的均值
            - result_dict: 包含评估详情的字典
    """
    # 检查熔断器状态
    if vlm_circuit_breaker_is_open():
        return TRAJECTORY_REFLECTION_ACCURATE_SCORE, {
            "success": False,
            "error": "Circuit breaker open",
            "score": TRAJECTORY_REFLECTION_ACCURATE_SCORE
        }
    
    try:
        # 解析gt_str获取用户问题
        gt_dict = json.loads(gt_str)
        user_question = gt_dict.get('question', '')
        
        # 步骤1: 从轨迹中提取所有reflection
        reflections = extract_reflections_from_trajectory(solution_str)
        
        if not reflections:
            # 没有找到reflection，返回默认低分
            print(f"[evaluate_trajectory_reflection] 未找到任何reflection，返回默认分数")
            return TRAJECTORY_REFLECTION_INACCURATE_SCORE, {
                "success": True,
                "error": "No reflection found in trajectory",
                "score": TRAJECTORY_REFLECTION_INACCURATE_SCORE,
                "total_reflections": 0,
                "evaluated_reflections": []
            }
        
        # 步骤2: 只评估前2个reflection（减轻VLM负荷）
        reflections_to_evaluate = reflections[:2]
        
        if len(reflections) == 1:
            print(f"[evaluate_trajectory_reflection] 共找到1个reflection，将评估该reflection")
        else:
            print(f"[evaluate_trajectory_reflection] 共找到{len(reflections)}个reflection，将评估前{len(reflections_to_evaluate)}个reflection")
        
        all_scores = []
        evaluation_details = []
        
        for idx, selected_reflection in enumerate(reflections_to_evaluate):
            reflection_content = selected_reflection['reflection_content']
            tool_call = selected_reflection['tool_call']  # 工具调用内容（包含prompt等参数）
            tool_response = selected_reflection['tool_response']  # 工具返回结果
            
            print(f"[evaluate_trajectory_reflection] 评估第{idx + 1}/{len(reflections_to_evaluate)}个reflection")
            
            # 步骤3: 从tool_response中提取图片（支持URL和base64两种格式）
            # tool_response可能返回两种格式的图片：
            # 1. URL格式: https://xxx.png
            # 2. base64格式: data:image/png;base64,xxxxx 或者直接的base64字符串
            
            image_base64_list = []
            
            # 3.1 尝试解析tool_response为JSON格式，提取content中的图片
            try:
                # tool_response格式示例: {'code': 0, 'msg': 'success', 'content': [{'value': 'xxx', 'type': 'image', 'format': 'url/base64'}]}
                tool_response_dict = eval(tool_response) if tool_response else {}
                if isinstance(tool_response_dict, dict) and 'content' in tool_response_dict:
                    content_list = tool_response_dict.get('content', [])
                    for item in content_list:
                        if isinstance(item, dict) and item.get('type') == 'image':
                            value = item.get('value', '')
                            format_type = item.get('format', '').lower()
                            
                            if format_type == 'base64' or value.startswith('data:image'):
                                # base64格式，直接使用
                                if value.startswith('data:image'):
                                    image_base64_list.append(value)
                                else:
                                    # 纯base64字符串，添加前缀
                                    image_base64_list.append(f"data:image/png;base64,{value}")
                                print(f"[evaluate_trajectory_reflection] 从tool_response中提取到base64图片")
                            elif format_type == 'url' or value.startswith('http'):
                                # URL格式，需要下载
                                img_b64 = download_image_sync(value)
                                if img_b64:
                                    image_base64_list.append(img_b64)
                                    print(f"[evaluate_trajectory_reflection] 从tool_response下载URL图片: {value[:50]}...")
                            
                            # 最多处理IMAGE_MAX_COUNT张图片
                            if len(image_base64_list) >= IMAGE_MAX_COUNT:
                                break
            except Exception as e:
                print(f"[evaluate_trajectory_reflection] 解析tool_response JSON失败: {e}，尝试正则提取")
            
            # 3.2 如果JSON解析没有提取到图片，使用正则匹配URL和base64
            if not image_base64_list:
                # 提取URL格式的图片
                url_pattern = r'https?://[^\s"\'<>]+\.(?:png|jpg|jpeg|gif|webp)'
                image_urls = re.findall(url_pattern, tool_response, re.IGNORECASE)
                unique_image_urls = list(dict.fromkeys(image_urls))
                
                # 提取base64格式的图片 (data:image/xxx;base64,xxxxx)
                base64_pattern = r'data:image/[^;]+;base64,[A-Za-z0-9+/=]+'
                base64_images = re.findall(base64_pattern, tool_response)
                
                # 先添加base64图片（不需要下载）
                for b64_img in base64_images[:IMAGE_MAX_COUNT]:
                    image_base64_list.append(b64_img)
                    print(f"[evaluate_trajectory_reflection] 正则提取到base64图片")
                
                # 再下载URL图片（如果还有配额）
                remaining_count = IMAGE_MAX_COUNT - len(image_base64_list)
                if remaining_count > 0:
                    for url in unique_image_urls[:remaining_count]:
                        img_b64 = download_image_sync(url)
                        if img_b64:
                            image_base64_list.append(img_b64)
                            print(f"[evaluate_trajectory_reflection] 正则提取并下载URL图片: {url[:50]}...")
            
            print(f"[evaluate_trajectory_reflection] 第{idx + 1}个reflection共提取到{len(image_base64_list)}张图片")
            
            # 步骤4: 构建VLM评估prompt
            # 评估标准：reflection的分析是否与图片内容一致，结论是否合理
            # 上下文包括：用户问题、工具调用内容（prompt）、工具返回结果、reflection分析
            
            content = []
            
            # 解析tool_call获取prompt内容（如果是JSON格式）
            tool_call_prompt = ""
            tool_name = ""
            try:
                if tool_call:
                    tool_call_json = json.loads(tool_call)
                    # 提取prompt参数（不同工具可能有不同的参数名）
                    arguments = tool_call_json.get('arguments', {})
                    tool_call_prompt = arguments.get('prompt', '') or arguments.get('text', '') or arguments.get('query', '')
                    tool_name = tool_call_json.get('name', '')
            except:
                # 如果不是JSON格式，直接使用原始内容
                tool_call_prompt = tool_call[:500] if tool_call else ""
            
            # 添加任务说明
            content.append({
                "type": "text",
                "text": f"""【任务】评估以下reflection分析是否准确合理

【工具调用内容】（模型调用工具时使用的prompt/参数）
工具名称: {tool_name if tool_name else "未知"}
调用Prompt: {tool_call_prompt[:800]}{"..." if len(tool_call_prompt) > 800 else ""}

【工具返回结果】
{tool_response[:1000]}{"..." if len(tool_response) > 1000 else ""}

【模型的Reflection分析】
{reflection_content}

"""
            })
            
            # 添加图片（如果有）
            if image_base64_list:
                content.append({"type": "text", "text": "【工具返回的图片】"})
                for img_idx, img_b64 in enumerate(image_base64_list, 1):
                    content.append({"type": "text", "text": f"[图片{img_idx}]"})
                    content.append({"type": "image_url", "image_url": {"url": img_b64}})
            
            # 添加评估要求
            content.append({
                "type": "text",
                "text": """
【评估要求】
请判断上述reflection分析和最终结论（符合/不符合）是否准确合理

【输出格式】
只返回JSON格式：
{"accurate": true, "reason": "简要说明"} 表示reflection分析准确
{"accurate": false, "reason": "简要说明"} 表示reflection分析不准确
"""
            })
            
            messages = [{"role": "user", "content": content}]
            
            # 步骤5: 调用VLM进行评估
            response = call_vlm_sync(messages)
            
            if response is None:
                # VLM调用失败或超时，使用默认高分1.0（避免惩罚超时）
                current_score = TRAJECTORY_REFLECTION_ACCURATE_SCORE
                is_accurate = True
                reason = "VLM call failed or timeout - default score 1.0"
                print(f"[evaluate_trajectory_reflection] 第{idx + 1}个reflection VLM调用失败/超时，使用默认分数1.0")
            else:
                # 步骤6: 解析VLM返回结果
                is_accurate = False
                reason = ""
                
                try:
                    # 尝试从响应中提取JSON
                    if "{" in response and "}" in response:
                        start = response.find("{")
                        end = response.rfind("}") + 1
                        json_str = response[start:end]
                        result_json = json.loads(json_str)
                        is_accurate = result_json.get("accurate", False)
                        reason = result_json.get("reason", "")
                except:
                    # JSON解析失败，从文本中判断
                    if '"accurate": true' in response.lower() or '"accurate":true' in response.lower():
                        is_accurate = True
                    elif '"accurate": false' in response.lower() or '"accurate":false' in response.lower():
                        is_accurate = False
                
                # 根据评估结果确定分数
                if is_accurate:
                    current_score = TRAJECTORY_REFLECTION_ACCURATE_SCORE
                    print(f"[evaluate_trajectory_reflection] 第{idx + 1}个reflection评估结果：准确，得分={current_score}")
                else:
                    current_score = TRAJECTORY_REFLECTION_INACCURATE_SCORE
                    print(f"[evaluate_trajectory_reflection] 第{idx + 1}个reflection评估结果：不准确，得分={current_score}")
            
            # 记录当前reflection的评估结果
            all_scores.append(current_score)
            evaluation_details.append({
                "index": idx,
                "is_accurate": is_accurate,
                "reason": reason,
                "score": current_score,
                "reflection_content_preview": reflection_content[:200] + "..." if len(reflection_content) > 200 else reflection_content,
                "tool_call_preview": tool_call[:200] + "..." if len(tool_call) > 200 else tool_call,
                "tool_call_prompt": tool_call_prompt[:200] + "..." if len(tool_call_prompt) > 200 else tool_call_prompt,
                "image_count": len(image_base64_list),
                "vlm_response_preview": response[:300] if response else "VLM调用失败"
            })
        
        # 步骤7: 计算前2个reflection评分的均值
        if all_scores:
            average_score = sum(all_scores) / len(all_scores)
        else:
            # 理论上不会发生（前面已检查reflections不为空），但保险起见使用默认高分
            average_score = TRAJECTORY_REFLECTION_ACCURATE_SCORE
        
        print(f"[evaluate_trajectory_reflection] {len(reflections_to_evaluate)}个reflection评估完成")
        print(f"[evaluate_trajectory_reflection] 各个reflection得分: {[f'{s:.4f}' for s in all_scores]}")
        print(f"[evaluate_trajectory_reflection] 平均得分: {average_score:.4f}")
        
        return average_score, {
            "success": True,
            "average_score": average_score,
            "individual_scores": all_scores,
            "total_reflections": len(reflections),
            "evaluated_count": len(reflections_to_evaluate),
            "evaluated_reflections": evaluation_details,
            "accurate_count": sum(1 for detail in evaluation_details if detail.get('is_accurate', False)),
            "inaccurate_count": sum(1 for detail in evaluation_details if not detail.get('is_accurate', False))
        }
        
    except Exception as e:
        print(f"[evaluate_trajectory_reflection] 异常: {e}")
        import traceback
        traceback.print_exc()
        return TRAJECTORY_REFLECTION_ACCURATE_SCORE, {
            "success": False,
            "error": str(e),
            "score": TRAJECTORY_REFLECTION_ACCURATE_SCORE
        }


def reflection_score(solution_str: str, gt_str: str) -> tuple:
    """
    反思奖励函数（简化版，纯同步）：使用VLM对生成的图片进行考点评分
    
    评估模式（由START_END_REFLECT参数控制）：
    1. START_END_REFLECT=False（默认）：分批评估模式
       - 每次最多取 IMAGE_MAX_COUNT 张图进行评估
       - 如果有超过IMAGE_MAX_COUNT张图，则分批评估
       - 评估时给出图片的顺序信息（如"第1-2张图，共8张"）
    
    2. START_END_REFLECT=True：首尾评估模式
       - 只评估首尾两张图片（第1张和第N张）
       - 如果只有1张图片，则只评估该张
       - 如果只有2张图片，则评估全部（首尾就是全部）
    
    优化：如果result_score为0，则直接返回0，跳过VLM评估
    """
    print(f"\n🔍 [reflection_score] 开始计算reflection_score")
    print(f"⏰ 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🔧 配置参数:")
    print(f"   VLM_MODEL: {VLM_MODEL}")
    print(f"   VLM_API_BASE: {VLM_API_BASE}")
    print(f"   VLM_TIMEOUT: {VLM_TIMEOUT}s")
    print(f"   IMAGE_MAX_COUNT: {IMAGE_MAX_COUNT}")
    print(f"   START_END_REFLECT: {START_END_REFLECT}")
    print(f"   START_END_REFLECT_PROBABILITY: {START_END_REFLECT_PROBABILITY}")
    print(f"   RESULT_SCORE_MODE: {RESULT_SCORE_MODE}")
    print("-"*60)
    
    # 如果熔断器打开，直接返回默认分数
    if vlm_circuit_breaker_is_open():
        print(f"⚠️  [reflection_score] VLM熔断器已打开，返回默认分数")
        return VLM_FAILURE_SCORE, {"success": False, "error": "Circuit breaker open"}
    
    # 先检查result_score，如果为0则直接返回0，跳过VLM评估
    try:
        print(f"📊 [reflection_score] 开始计算result_score...")
        tool_call_list = extract_tool_calls(solution_str)
        print(f"🔧 [reflection_score] 提取到 {len(tool_call_list)} 个工具调用")
        
        result_reward = result_score(solution_str, gt_str, tool_call_list)
        print(f"📈 [reflection_score] result_score = {result_reward}")
        
        if result_reward == 0.0:
            print(f"⚡ [reflection_score] result_score为0，跳过VLM评估，直接返回0")
            return 0.0, {
                "success": True,
                "pass_rate": 0.0,
                "accept_count": 0,
                "total_count": 0,
                "image_count": 0,
                "image_urls_found": 0,
                "total_batches": 0,
                "batch_size": IMAGE_MAX_COUNT,
                "start_end_reflect": False,
                "start_end_reflect_probability": START_END_REFLECT_PROBABILITY,
                "skipped_vlm_evaluation": True,
                "skip_reason": "result_score is 0"
            }
    except Exception as e:
        # 如果result_score计算失败，继续执行reflection评估
        print(f"❌ [reflection_score] result_score计算失败，继续执行reflection评估: {e}")
    
    try:
        print(f"📋 [reflection_score] 开始解析gt_str...")
        gt_dict = json.loads(gt_str)
        prompt_list = gt_dict.get('prompt_list', [])
        print(f"📝 [reflection_score] 解析到 {len(prompt_list)} 个prompt")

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

        total_image_urls = len(unique_image_urls)
        
        # 动态概率决定是否使用首尾评估模式（在下载图片之前决定，避免下载不必要的图片）
        # 根据START_END_REFLECT_PROBABILITY概率随机决定
        use_start_end_reflect = False
        if START_END_REFLECT_PROBABILITY >= 1.0:
            # 概率>=1.0，总是开启（如果START_END_REFLECT为True）
            use_start_end_reflect = START_END_REFLECT
        elif START_END_REFLECT_PROBABILITY <= 0.0:
            # 概率<=0.0，总是关闭
            use_start_end_reflect = False
        else:
            # 根据概率随机决定
            random_value = random.random()
            use_start_end_reflect = (random_value < START_END_REFLECT_PROBABILITY) and START_END_REFLECT
            print(f"[reflection_score] 动态概率决定：随机值={random_value:.3f}, 概率阈值={START_END_REFLECT_PROBABILITY}, 使用首尾评估模式={use_start_end_reflect}")
        
        # 强制检查：如果图片数量大于IMAGE_MAX_COUNT，强制使用首尾评估模式
        if total_image_urls > IMAGE_MAX_COUNT:
            if not use_start_end_reflect:
                print(f"[reflection_score] 强制切换：图片数量({total_image_urls})大于IMAGE_MAX_COUNT({IMAGE_MAX_COUNT})，强制使用首尾评估模式")
            use_start_end_reflect = True
        
        # 根据评估模式决定下载哪些图片
        original_total_images = total_image_urls  # 保存原始图片数量，用于日志显示
        if use_start_end_reflect and total_image_urls > 2:
            # 首尾评估模式：只下载首尾两张图片
            urls_to_download = [unique_image_urls[0], unique_image_urls[-1]]
            print(f"[reflection_score] 首尾评估模式：共{total_image_urls}张图片，只下载第1张和第{total_image_urls}张（首尾）")
        else:
            # 正常模式或图片数量<=2：下载所有图片
            urls_to_download = unique_image_urls
            if use_start_end_reflect:
                print(f"[reflection_score] 首尾评估模式：共{total_image_urls}张图片，下载全部（数量<=2）")
            else:
                print(f"[reflection_score] 分批评估模式：共{total_image_urls}张图片，下载全部")
        
        # 下载选中的图片
        print(f"🖼️  [reflection_score] 开始下载 {len(urls_to_download)} 张图片...")
        all_image_base64_list = []
        download_success_count = 0
        download_fail_count = 0
        
        for i, url in enumerate(urls_to_download, 1):
            print(f"📥 [reflection_score] 下载第 {i}/{len(urls_to_download)} 张图片: {url[:80]}...")
            try:
                img_b64 = download_image_sync(url)
                if img_b64:
                    all_image_base64_list.append(img_b64)
                    download_success_count += 1
                    print(f"✅ [reflection_score] 第 {i} 张图片下载成功")
                else:
                    download_fail_count += 1
                    print(f"❌ [reflection_score] 第 {i} 张图片下载失败")
            except Exception as e:
                download_fail_count += 1
                print(f"❌ [reflection_score] 第 {i} 张图片下载异常: {e}")
        
        print(f"📊 [reflection_score] 图片下载完成: 成功 {download_success_count}/{len(urls_to_download)}")
        
        if not all_image_base64_list:
            print(f"💥 [reflection_score] 所有图片下载失败，返回错误")
            return 0.0, {"success": False, "error": "Failed to download images"}
        
        total_images = len(all_image_base64_list)
        
        # 根据动态决定的use_start_end_reflect参数决定评估策略
        if use_start_end_reflect:
            # 只评估首尾两张图片
            if original_total_images == 1:
                # 只有1张图片，首尾都是同一张
                selected_images = all_image_base64_list
                selected_indices = [1]
                print(f"[reflection_score] 首尾评估模式：共{original_total_images}张图片，只评估第1张（首尾相同）")
            elif original_total_images == 2:
                # 只有2张图片，首尾就是全部
                selected_images = all_image_base64_list
                selected_indices = [1, 2]
                print(f"[reflection_score] 首尾评估模式：共{original_total_images}张图片，评估第1张和第2张（首尾）")
            else:
                # 多张图片，只选择首尾两张（使用原始索引）
                selected_images = [all_image_base64_list[0], all_image_base64_list[-1]]
                selected_indices = [1, original_total_images]
                print(f"[reflection_score] 首尾评估模式：共{original_total_images}张图片，只评估第1张和第{original_total_images}张（首尾），实际下载{total_images}张")
            
            # 将选中的图片构造为批次格式（只有1个批次）
            image_batches = [{
                "images": selected_images,
                "start_idx": selected_indices[0],
                "end_idx": selected_indices[-1],
                "selected_indices": selected_indices
            }]
            total_batches = 1
        else:
            # 正常分批评估：将图片分批，每批最多 IMAGE_MAX_COUNT 张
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
            print(f"[reflection_score] 分批评估模式：共{total_images}张图片，分{total_batches}批评估，每批最多{IMAGE_MAX_COUNT}张")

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
                selected_indices = batch_info.get("selected_indices", None)  # 首尾模式下的选中索引
                
                # 构建包含图片的消息
                content = []
                
                # 添加批次信息说明
                if use_start_end_reflect:
                    # 首尾评估模式
                    if total_images == 1:
                        batch_header = f"【首尾评估模式：共{total_images}张图片，评估第1张（首尾相同）】\n"
                    elif total_images == 2:
                        batch_header = f"【首尾评估模式：共{total_images}张图片，评估第1张和第2张（首尾）】\n"
                    else:
                        batch_header = f"【首尾评估模式：共{total_images}张图片，只评估第1张和第{total_images}张（首尾）】\n"
                    content.append({"type": "text", "text": batch_header})
                elif total_batches > 1:
                    # 正常分批模式，多批时才显示批次信息
                    batch_header = f"【本批次为第{batch_start}-{batch_end}张图片，共{total_images}张图片，当前第{batch_idx + 1}/{total_batches}批】\n"
                    content.append({"type": "text", "text": batch_header})
                
                for idx, img_b64 in enumerate(batch_images):
                    # 使用全局图片序号
                    if selected_indices is not None:
                        # 首尾模式：使用选中的索引
                        global_idx = selected_indices[idx]
                    else:
                        # 正常模式：使用连续索引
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
                
                # 构建图片范围显示字符串
                if selected_indices is not None:
                    # 首尾模式：显示选中的索引
                    if len(selected_indices) == 1:
                        image_range = f"{selected_indices[0]}"
                    else:
                        image_range = f"{selected_indices[0]},{selected_indices[-1]}"
                else:
                    # 正常模式：显示范围
                    if batch_start == batch_end:
                        image_range = f"{batch_start}"
                    else:
                        image_range = f"{batch_start}-{batch_end}"
                
                print(f"🤖 [reflection_score] 调用VLM评估 - 问题 {i+1}/{len(prompt_list)}, 批次 {batch_idx+1}/{total_batches}")
                print(f"   📝 问题: {question[:100]}...")
                print(f"   🖼️  图片数量: {len(batch_images)}")
                print(f"   📍 图片范围: {image_range}")
                
                vlm_start_time = time_module.time()
                response = call_vlm_sync(messages)
                vlm_end_time = time_module.time()
                
                print(f"   ⏱️  VLM调用耗时: {vlm_end_time - vlm_start_time:.2f}s")
                
                if response is None:
                    # VLM调用失败（可能是熔断），立即返回默认分数
                    print(f"❌ [reflection_score] VLM调用失败 - 问题 {i+1}, 批次 {batch_idx+1}")
                    return VLM_FAILURE_SCORE, {"success": False, "error": f"VLM call failed for question {i+1}, batch {batch_idx+1}"}
                
                print(f"✅ [reflection_score] VLM响应成功: {response[:100]}...")
                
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
                    "image_range": image_range,  # 使用已经定义的image_range
                    "conclusion": batch_conclusion,
                    "reason": reason if reason else response[:150],
                    "raw_response": response[:200]
                })
                
                # 批次间延时（除了最后一个批次）
                if REFLECTION_BATCH_DELAY > 0 and batch_idx < len(image_batches) - 1:
                    print(f"[reflection_score] 批次{batch_idx + 1}评估完成，等待{REFLECTION_BATCH_DELAY}秒后继续下一批次...")
                    time_module.sleep(REFLECTION_BATCH_DELAY)
            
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
            "image_count": original_total_images,  # 原始图片URL数量
            "image_count_downloaded": total_images,  # 实际下载成功的图片数量
            "image_urls_found": len(unique_image_urls),  # answer中发现的图片URL数量
            "total_batches": total_batches,  # 分批数量
            "batch_size": IMAGE_MAX_COUNT,  # 每批最大图片数
            "start_end_reflect": use_start_end_reflect,  # 本次评估实际使用的模式（动态概率决定）
            "start_end_reflect_probability": START_END_REFLECT_PROBABILITY,  # 概率配置值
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

    # 打印格式奖励详细信息
    print(f"\n📝 [Format Reward] 格式奖励详细信息:")
    print(f"  • 第一轮得分 (score_first): {score_first:.6f}")
    print(f"  • 最后一轮得分 (score_last): {score_last:.6f}")
    print(f"  • 中间轮得分列表: {[f'{s:.6f}' for s in score_list[1:-1]]}")
    print(f"  • 完整score_list: {[f'{s:.6f}' for s in score_list]}")
    print(f"  • 最小得分 (min_score): {min(score_list):.6f}\n")
    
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

    # 打印格式奖励详细信息（bak2版本）
    print(f"\n📝 [Format Reward BAK2] 格式奖励详细信息:")
    print(f"  • 第一轮得分 (score_first): {score_first:.6f}")
    print(f"  • 最后一轮得分 (score_last): {score_last:.6f}")
    print(f"  • 中间轮得分列表: {[f'{s:.6f}' for s in score_list[1:-1]]}")
    print(f"  • 完整score_list: {[f'{s:.6f}' for s in score_list]}")
    print(f"  • 最小得分 (min_score): {min(score_list):.6f}\n")
    
    min_score = min(score_list)

    return min_score


def read_json(file_path: str):
    """读取JSON文件"""
    with open(file_path, mode='r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def check_vlm_service_status():
    """
    检查VLM服务状态
    """
    print("🔍 检查VLM服务状态...")
    
    try:
        import requests
        
        # 检查服务是否可达
        health_url = f"{VLM_API_BASE.rstrip('/v1')}/health"
        models_url = f"{VLM_API_BASE}/models"
        
        print(f"🌐 检查健康状态: {health_url}")
        try:
            health_response = requests.get(health_url, timeout=10)
            print(f"   状态码: {health_response.status_code}")
            if health_response.status_code == 200:
                print(f"   ✅ 健康检查通过")
            else:
                print(f"   ⚠️  健康检查返回非200状态")
        except Exception as e:
            print(f"   ❌ 健康检查失败: {e}")
        
        print(f"🤖 检查模型列表: {models_url}")
        try:
            models_response = requests.get(models_url, timeout=10)
            print(f"   状态码: {models_response.status_code}")
            if models_response.status_code == 200:
                models_data = models_response.json()
                available_models = [model.get('id', 'unknown') for model in models_data.get('data', [])]
                print(f"   ✅ 可用模型: {available_models}")
                
                if VLM_MODEL in available_models:
                    print(f"   ✅ 目标模型 {VLM_MODEL} 可用")
                else:
                    print(f"   ⚠️  目标模型 {VLM_MODEL} 不在可用列表中")
                    print(f"   💡 建议检查模型名称是否正确")
            else:
                print(f"   ❌ 模型列表获取失败")
        except Exception as e:
            print(f"   ❌ 模型列表检查失败: {e}")
            
    except Exception as e:
        print(f"❌ 服务状态检查异常: {e}")

def test_vlm_connectivity():
    """
    测试VLM模型连通性和响应能力
    """
    print("🚀 开始VLM模型连通性测试")
    print(f"⏰ 测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🔧 VLM配置:")
    print(f"   API Base: {VLM_API_BASE}")
    print(f"   API Key: {VLM_API_KEY}")
    print(f"   Model: {VLM_MODEL}")
    print(f"   Timeout: {VLM_TIMEOUT}s")
    print("="*80)
    
    # 重置熔断器，确保测试从干净状态开始
    print("🔄 重置VLM熔断器...")
    _vlm_circuit_breaker.reset()
    
    # 首先检查服务状态
    check_vlm_service_status()
    print("="*80)
    
    # 测试1: 基本文本响应
    print("\n🧪 测试1: VLM基本文本响应")
    print("-"*50)
    try:
        messages = [
            {
                "role": "user",
                "content": "你好，请简单回复一句话确认你能正常工作。"
            }
        ]
        
        print("📤 发送基本文本请求...")
        start_time = time_module.time()
        
        response_content = call_vlm_sync_test_mode(messages, timeout=120)  # 使用测试模式，2分钟超时
        
        end_time = time_module.time()
        
        if response_content:
            print(f"✅ 基本文本响应成功! 耗时: {end_time - start_time:.2f}s")
            print(f"📝 响应内容: {response_content}")
            test1_success = True
        else:
            print(f"❌ 基本文本响应失败! 耗时: {end_time - start_time:.2f}s")
            test1_success = False
            
    except Exception as e:
        print(f"❌ 基本文本测试异常: {e}")
        test1_success = False
    
    # 测试2: 图像理解能力 - 必须通过
    print("\n🧪 测试2: VLM图像理解能力 (必须通过)")
    print("-"*50)
    try:
        # 创建一个更大的测试图像（红色方块）
        import base64
        from PIL import Image
        import io
        
        # 创建一个32x32的红色图片
        test_image = Image.new('RGB', (32, 32), color='red')
        buffer = io.BytesIO()
        test_image.save(buffer, format='PNG')
        test_image_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        print(f"📊 [图像测试] 创建测试图片: 32x32 红色方块, base64长度: {len(test_image_base64)}")
        
        # 尝试多种消息格式，每种格式30秒超时，不重试
        message_formats = [
            # 格式1: 标准OpenAI格式
            {
                "format_name": "OpenAI标准格式",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "请描述这张图片的颜色，只回答颜色名称。"
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{test_image_base64}"
                                }
                            }
                        ]
                    }
                ]
            },
            # 格式2: Qwen-VL格式（图片优先）
            {
                "format_name": "Qwen-VL格式（图片优先）",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{test_image_base64}"
                                }
                            },
                            {
                                "type": "text",
                                "text": "这是什么颜色？"
                            }
                        ]
                    }
                ]
            },
            # 格式3: 简化的image_url格式
            {
                "format_name": "简化image_url格式",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": f"data:image/png;base64,{test_image_base64}"
                            },
                            {
                                "type": "text",
                                "text": "颜色是？"
                            }
                        ]
                    }
                ]
            },
            # 格式4: 尝试不同的base64格式
            {
                "format_name": "纯base64格式",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "图片颜色："
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": test_image_base64  # 不加data:image前缀
                                }
                            }
                        ]
                    }
                ]
            },
            # 格式5: 字符串格式（某些模型支持）
            {
                "format_name": "字符串格式",
                "messages": [
                    {
                        "role": "user",
                        "content": f"请描述这张图片的颜色：<image>{test_image_base64}</image>"
                    }
                ]
            },
            # 格式6: 更简洁的OpenAI格式
            {
                "format_name": "简洁OpenAI格式",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{test_image_base64}"
                                }
                            },
                            {
                                "type": "text",
                                "text": "颜色？"
                            }
                        ]
                    }
                ]
            }
        ]
        
        test2_success = False
        successful_format = None
        all_results = []
        
        for i, msg_format in enumerate(message_formats, 1):
            print(f"\n📤 测试格式 {i}/{len(message_formats)}: {msg_format['format_name']}")
            
            try:
                # 直接调用OpenAI客户端，30秒超时，不重试
                start_time = time_module.time()
                
                client = OpenAI(api_key=VLM_API_KEY, base_url=VLM_API_BASE, timeout=30)
                
                print(f"🌐 [格式{i}] 发送请求 (30秒超时)...")
                response = client.chat.completions.create(
                    model=VLM_MODEL,
                    messages=msg_format['messages'],
                    temperature=0.1,
                    max_tokens=20  # 限制输出长度，加快响应
                )
                
                end_time = time_module.time()
                response_content = response.choices[0].message.content
                
                result = {
                    'format_id': i,
                    'format_name': msg_format['format_name'],
                    'success': True,
                    'time': end_time - start_time,
                    'content': response_content,
                    'error': None
                }
                
                print(f"✅ [格式{i}] 成功! 耗时: {result['time']:.2f}s")
                
                # 打印详细的问题和响应信息
                print(f"🔍 [格式{i}] 详细信息:")
                print(f"   📋 问题: {msg_format['messages'][0]['content'][0]['text']}")
                print(f"   📝 完整响应: '{response_content}'")
                print(f"   📏 响应长度: {len(response_content)} 字符")
                
                # 检查响应是否合理（包含颜色相关词汇）
                color_keywords = ['红', '红色', 'red', '颜色', 'color', '色彩']
                contains_color = any(keyword in response_content.lower() for keyword in color_keywords)
                if contains_color:
                    print(f"   ✅ 响应包含颜色相关词汇")
                else:
                    print(f"   ⚠️  响应未包含预期的颜色相关词汇")
                    print(f"   🔍 期望包含: {color_keywords}")
                
                print(f"📝 [格式{i}] 响应: {response_content}")
                
                if not test2_success:
                    test2_success = True
                    successful_format = msg_format['format_name']
                
                all_results.append(result)
                
            except Exception as e:
                end_time = time_module.time()
                error_msg = str(e)
                
                result = {
                    'format_id': i,
                    'format_name': msg_format['format_name'],
                    'success': False,
                    'time': end_time - start_time,
                    'content': None,
                    'error': error_msg
                }
                
                print(f"❌ [格式{i}] 失败! 耗时: {result['time']:.2f}s")
                print(f"🔍 [格式{i}] 错误: {error_msg}")
                
                # 分析错误类型
                if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                    print(f"   ⏰ 超时错误 - VLM服务响应慢")
                elif "400" in error_msg or "bad request" in error_msg.lower():
                    print(f"   📝 格式错误 - 此格式不被支持")
                elif "404" in error_msg or "not found" in error_msg.lower():
                    print(f"   🔍 路径错误 - API路径或模型不存在")
                elif "500" in error_msg or "internal server error" in error_msg.lower():
                    print(f"   🔥 服务器错误 - VLM服务内部异常")
                
                all_results.append(result)
        
        # 输出测试总结
        print(f"\n📋 图像理解测试总结:")
        print(f"   总格式数: {len(message_formats)}")
        success_count = sum(1 for r in all_results if r['success'])
        print(f"   成功格式: {success_count}")
        print(f"   失败格式: {len(all_results) - success_count}")
        
        # 分析成功响应的质量
        if success_count > 0:
            print(f"\n🔍 成功响应质量分析:")
            for r in all_results:
                if r['success']:
                    content = r['content']
                    color_keywords = ['红', '红色', 'red', '颜色', 'color', '色彩']
                    contains_color = any(keyword in content.lower() for keyword in color_keywords)
                    
                    print(f"   📋 {r['format_name']}:")
                    print(f"      响应: '{content}'")
                    print(f"      长度: {len(content)} 字符")
                    print(f"      质量: {'✅ 包含颜色词汇' if contains_color else '⚠️ 未包含颜色词汇'}")
                    print(f"      耗时: {r['time']:.2f}s")
        
        if test2_success:
            print(f"✅ 图像理解能力测试通过!")
            print(f"🎯 首个成功格式: {successful_format}")
            
            # 显示所有成功的格式
            successful_formats = [r['format_name'] for r in all_results if r['success']]
            if len(successful_formats) > 1:
                print(f"🎉 所有成功格式: {', '.join(successful_formats)}")
        else:
            print(f"❌ 图像理解能力测试失败!")
            print(f"💥 所有 {len(message_formats)} 种格式都失败了")
            
            # 显示失败原因统计
            timeout_count = sum(1 for r in all_results if not r['success'] and 'timeout' in r.get('error', '').lower())
            format_error_count = sum(1 for r in all_results if not r['success'] and '400' in r.get('error', ''))
            server_error_count = sum(1 for r in all_results if not r['success'] and '500' in r.get('error', ''))
            
            print(f"📊 失败原因分析:")
            if timeout_count > 0:
                print(f"   ⏰ 超时: {timeout_count} 个格式")
            if format_error_count > 0:
                print(f"   📝 格式错误: {format_error_count} 个格式")
            if server_error_count > 0:
                print(f"   🔥 服务器错误: {server_error_count} 个格式")
            
            # 显示详细错误信息
            print(f"\n🔍 详细错误信息:")
            for r in all_results:
                if not r['success']:
                    print(f"   ❌ {r['format_name']}: {r['error']}")
            
            # 如果图像理解测试失败，这是必须通过的测试，返回失败
            print(f"\n💥 图像理解能力是必需功能，测试必须通过!")
            return False
            
    except Exception as e:
        print(f"❌ 图像理解测试异常: {e}")
        import traceback
        traceback.print_exc()
        test2_success = False
        print(f"\n💥 图像理解能力测试发生异常，必须通过!")
        return False
    
    # 测试3: 超时处理
    print("\n🧪 测试3: VLM超时处理")
    print("-"*50)
    try:
        messages = [
            {
                "role": "user",
                "content": "请写一篇关于人工智能的简短文章，大约100字。"
            }
        ]
        
        print("📤 发送可能耗时的请求（超时设置为5秒）...")
        start_time = time_module.time()
        
        # 使用较短超时测试超时处理
        client = OpenAI(api_key=VLM_API_KEY, base_url=VLM_API_BASE, timeout=5)
        try:
            response = client.chat.completions.create(
                model=VLM_MODEL,
                messages=messages,
                temperature=0.1,
            )
            response_content = response.choices[0].message.content
        except Exception as timeout_e:
            response_content = None
            print(f"⚠️  请求超时（预期行为）: {timeout_e}")
        
        end_time = time_module.time()
        
        if response_content:
            print(f"⚡ 快速响应成功! 耗时: {end_time - start_time:.2f}s")
            print(f"📝 响应内容: {response_content[:100]}...")
            test3_success = True
        else:
            print(f"✅ 超时处理正常! 耗时: {end_time - start_time:.2f}s")
            test3_success = True  # 超时也算正常
            
    except Exception as e:
        print(f"❌ 超时测试异常: {e}")
        test3_success = False
    
    # 测试4: 并发处理能力
    print("\n🧪 测试4: VLM并发处理能力")
    print("-"*50)
    try:
        def single_concurrent_request(request_id):
            try:
                messages = [
                    {
                        "role": "user",
                        "content": f"这是第{request_id}个并发请求，请简单回复确认。"
                    }
                ]
                
                print(f"🔄 [并发测试] 开始请求 {request_id}")
                start_time = time_module.time()
                response_content = call_vlm_sync_test_mode(messages, timeout=120)  # 使用测试模式
                end_time = time_module.time()
                
                result = {
                    'id': request_id,
                    'success': response_content is not None,
                    'time': end_time - start_time,
                    'content': response_content
                }
                
                print(f"✅ [并发测试] 请求 {request_id} 完成: {'成功' if result['success'] else '失败'}")
                return result
                
            except Exception as e:
                print(f"❌ [并发测试] 请求 {request_id} 异常: {e}")
                return {
                    'id': request_id,
                    'success': False,
                    'error': str(e)
                }
        
        # 先尝试串行测试，确保基本功能正常
        print("📤 先进行串行测试...")
        serial_success = 0
        for i in range(2):
            result = single_concurrent_request(i+1)
            if result['success']:
                serial_success += 1
        
        print(f"📊 串行测试结果: {serial_success}/2 成功")
        
        if serial_success == 0:
            print("❌ 串行测试全部失败，跳过并发测试")
            test4_success = False
        else:
            print("\n📤 开始并发测试...")
            start_time = time_module.time()
            
            # 使用threading进行并发测试，但添加延迟避免过载
            results = []
            threads = []
            results_lock = threading.Lock()
            
            def thread_worker(req_id):
                # 添加小延迟避免同时发起请求
                time_module.sleep(req_id * 0.1)
                result = single_concurrent_request(req_id + 10)  # 使用不同ID避免混淆
                with results_lock:
                    results.append(result)
            
            for i in range(2):
                thread = threading.Thread(target=thread_worker, args=(i,))
                threads.append(thread)
                thread.start()
            
            # 等待所有线程完成，但设置超时
            for thread in threads:
                thread.join(timeout=60)  # 60秒超时
            
            end_time = time_module.time()
            
            # 检查是否有线程还在运行
            active_threads = [t for t in threads if t.is_alive()]
            if active_threads:
                print(f"⚠️  有 {len(active_threads)} 个线程仍在运行，可能超时")
            
            success_count = sum(1 for r in results if r.get('success', False))
            print(f"✅ 并发测试完成! 总耗时: {end_time - start_time:.2f}s")
            print(f"📊 并发成功率: {success_count}/{len(results)}")
            
            for result in sorted(results, key=lambda x: x.get('id', 0)):
                if result.get('success', False):
                    content_preview = result.get('content', '')[:50] if result.get('content') else ''
                    print(f"   请求{result.get('id', '?')}: ✅ 成功 ({result.get('time', 0):.2f}s) - {content_preview}...")
                else:
                    error_msg = result.get('error', '未知错误')
                    print(f"   请求{result.get('id', '?')}: ❌ 失败 - {error_msg}")
            
            # 如果串行测试成功但并发失败，仍然认为基本可用
            if success_count >= 1 or serial_success >= 1:
                test4_success = True
                if success_count < len(results):
                    print("⚠️  并发能力有限，但基本功能正常")
            else:
                test4_success = False
        
    except Exception as e:
        print(f"❌ 并发测试异常: {e}")
        import traceback
        traceback.print_exc()
        test4_success = False
    
    # 输出测试总结
    print("\n" + "="*80)
    print("📋 VLM连通性测试总结")
    print("="*80)
    
    tests = [
        ("基本文本响应", test1_success),
        ("图像理解能力", test2_success),
        ("超时处理", test3_success),
        ("并发处理", test4_success),
    ]
    
    success_count = 0
    for test_name, success in tests:
        status = "✅ 通过" if success else "❌ 失败"
        print(f"   {test_name}: {status}")
        if success:
            success_count += 1
    
    print(f"\n🎯 总体结果: {success_count}/{len(tests)} 测试通过")
    
    # 检查图像理解测试是否通过（必需功能）
    if not test2_success:
        print("💥 图像理解能力测试失败！这是必需功能，VLM模型无法使用。")
        print("🔧 建议:")
        print("   1. 检查VLM服务是否支持图像输入")
        print("   2. 验证模型配置是否正确")
        print("   3. 检查图像格式支持情况")
        print("   4. 联系运维检查服务状态")
        return False
    
    if success_count == len(tests):
        print("🎉 所有测试通过！VLM模型工作正常，可以继续进行reflection_score计算。")
        return True
    elif test2_success:  # 图像理解通过，其他测试部分通过
        print("✅ 图像理解能力测试通过！VLM模型基本可用。")
        if success_count >= len(tests) // 2:
            print("⚠️  部分其他测试失败，但不影响核心功能。")
        else:
            print("⚠️  多数其他测试失败，可能存在性能问题，但核心功能可用。")
        return True
    else:
        print("💥 图像理解能力测试失败，VLM模型无法正常工作。")
        return False

if __name__ == "__main__":
    # 首先进行VLM连通性测试
    print("🔍 开始VLM模型连通性检查...")
    vlm_ok = test_vlm_connectivity()
    
    if not vlm_ok:
        print("\n❌ VLM模型测试失败，建议先解决连通性问题再进行reflection_score计算")
        print("💡 可能的解决方案:")
        print(f"   1. 检查VLM服务是否正常运行: curl {VLM_API_BASE.rstrip('/')}/models")
        print("   2. 检查网络连接是否正常")
        print("   3. 检查API配置是否正确")
        print("   4. 查看VLM服务日志是否有错误信息")
        exit(1)
    
    print(f"\n✅ VLM模型测试通过，开始正常的reflection_score测试...")
    print("="*80)
    
    json_file_path = './test_reward_data_reflect_single_img.json'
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
