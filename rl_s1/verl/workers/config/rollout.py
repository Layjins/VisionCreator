# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Optional

from omegaconf import MISSING

from verl.base_config import BaseConfig
from verl.utils.profiler import ProfilerConfig

__all__ = [
    "SamplingConfig",
    "MultiTurnConfig",
    "CustomAsyncServerConfig",
    "AgentLoopConfig",
    "TraceConfig",
    "ServerConfig",
    "SkillAugmentationConfig",
    "RolloutConfig",
]


@dataclass
class SamplingConfig(BaseConfig):
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    do_sample: bool = True
    n: int = 1


@dataclass
class MultiTurnConfig(BaseConfig):
    _mutable_fields = {"max_assistant_turns", "max_user_turns"}

    enable: bool = False
    max_assistant_turns: Optional[int] = None
    tool_config_path: Optional[str] = None
    max_user_turns: Optional[int] = None
    max_parallel_calls: int = 1
    max_tool_response_length: int = 256
    tool_response_truncate_side: str = "middle"
    interaction_config_path: Optional[str] = None
    use_inference_chat_template: bool = False
    tokenization_sanity_check_mode: str = "strict"
    format: str = "hermes"
    num_repeat_rollouts: Optional[int] = None


@dataclass
class CustomAsyncServerConfig(BaseConfig):
    path: Optional[str] = None
    name: Optional[str] = None


@dataclass
class AgentLoopConfig(BaseConfig):
    num_workers: int = 8
    default_agent_loop: str = "single_turn_agent"
    agent_loop_config_path: Optional[str] = None
    custom_async_server: CustomAsyncServerConfig = field(default_factory=CustomAsyncServerConfig)


@dataclass
class TraceConfig(BaseConfig):
    backend: Optional[str] = None
    token2text: bool = False


@dataclass
class ServerConfig(BaseConfig):
    """
    Configuration for SGLang server when running in server mode
    """

    timeout: float = 60.0
    max_attempts: int = 3
    retry_delay: float = 2.0
    max_connections: int = 1000
    max_start_wait_time: float = 300.0


@dataclass
class SkillAugmentationConfig(BaseConfig):
    """Configuration for SkillRL skill augmentation."""
    enable: bool = False                    # 默认关闭！
    retrieval_mode: str = "model_judge"     # "model_judge"（默认，两阶段）/ "all_in_prompt" / "template" / "embedding"
    skills_json_path: Optional[str] = None  # skill bank JSON 文件路径
    top_k_general: int = 6                  # 通用 skill 数量
    top_k_task_specific: Optional[int] = None  # 任务特定 skill 数量，None=全部
    embedding_model_path: Optional[str] = None  # embedding 模型路径（仅 embedding 模式）

    # --- 训练时工作副本配置 ---
    working_skills_dir: Optional[str] = None  # 训练时技能库工作副本目录（同 trainer.default_local_dir）
                                               # 训练启动时将 skills_json_path 复制到此目录，
                                               # 后续动态更新和 hot-reload 均基于此副本，
                                               # 不覆写原始 skills_json_path

    # --- 训练时技能库动态更新配置 ---
    enable_dynamic_update: bool = False     # 是否在 validation 后根据失败轨迹自动生成新技能
    update_threshold: float = 1.0           # 任务成功率低于此阈值时触发更新
    failed_trajectory_threshold: float = 0.8  # 失败轨迹判定阈值：reward ≤ 此值的轨迹视为失败（reward 来自 vision_agent_reward_reflect.py 的 compute_score 总分）
    max_new_skills_per_update: int = 3       # 每层每次更新最多生成的新技能数
    max_general_skills: int = 20            # general_skills 最大数量，超出时按分数淘汰低分技能
    max_task_specific_skills_per_type: int = 10  # 每个任务类型的 task_specific_skills 最大数量，超出时按分数淘汰低分技能
    max_common_mistakes: int = 20           # common_mistakes 最大数量，超出时淘汰（动态优先 → 低分优先 → LIFO）
    max_tool_skills_per_tool: int = 20      # tool_skills 格式下每个工具的 skills 最大数量，超出时按分数淘汰
    default_skill_score: float = 1.0        # 初始/静态技能的默认分数
    new_skill_score: float = 1.0            # 新生成动态技能的初始分数
    vlm_api_base: Optional[str] = None      # VLM API 地址（动态更新用），None 时使用 reward 中的 VLM_API_BASE
    vlm_api_key: str = "EMPTY"              # VLM API key
    vlm_model: Optional[str] = None         # VLM 模型名称，None 时使用 reward 中的 VLM_MODEL

    # --- SA-GRPO 配置（Skill-Aligned Bilevel GRPO）---
    enable_sa_grpo: bool = False                    # SA-GRPO 总开关（默认关闭）
    sa_grpo_top_k_trajectories: int = 5             # 正/负各取 top-K 轨迹
    sa_grpo_eval_tolerance: float = 1.0             # Eval gate 容忍度 ε (1.0=不使用,不额外rollout; <1.0=启用,推荐0.02)
    sa_grpo_semantic_dedup_threshold: float = 0.85   # 语义去重阈值
    sa_grpo_shrink_on_fail: bool = True             # Eval 不通过时尝试缩小步长
    sa_grpo_collect_window: int = 1                 # 收集最近 N 个 interval 的 rollout 数据
    sa_grpo_enable_failure_only_supplement: bool = False  # Hybrid 模式：SA-GRPO + failure-only 叠加

    # --- 轨迹摘要配置（Plan B: Summarize-then-Contrast）---
    enable_trajectory_summarization: bool = True      # 是否启用轨迹摘要（默认开启）
    summary_max_tokens: int = 512                     # 单条轨迹摘要的最大 token 数
    summary_max_workers: int = 1                      # 并发摘要的最大线程数
    max_trajectory_chars_for_summary: int = 30000     # 单条轨迹输入摘要 VLM 的最大字符数


@dataclass
class RolloutConfig(BaseConfig):
    _mutable_fields = {"max_model_len", "load_format", "rollout_timeout", "enable_rollout_timeout"}

    name: Optional[str] = MISSING
    mode: str = "sync"
    skip_tokenizer_init: bool = True

    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    do_sample: bool = True
    n: int = 1

    # Early termination threshold for multi-turn rollout in sglang.
    # Abort remaining requests when (1 - over_sample_rate) * total_requests are completed.
    over_sample_rate: float = 0.0

    # Rollout timeout: if a single rollout (multi-turn tool-calling trajectory) exceeds this time,
    # return the current partial rollout content and continue with other rollouts.
    # Each rollout is a multi-turn conversation with tool calls.
    rollout_timeout: Optional[float] = None  # Timeout in seconds, None means no timeout
    enable_rollout_timeout: bool = False  # Whether to enable rollout timeout

    prompt_length: int = 512
    response_length: int = 512

    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.5
    ignore_eos: bool = False
    enforce_eager: bool = True
    cudagraph_capture_sizes: Optional[list] = None
    free_cache_engine: bool = True
    data_parallel_size: int = 1
    expert_parallel_size: int = 1
    tensor_model_parallel_size: int = 2
    pipeline_model_parallel_size: int = 1
    max_num_batched_tokens: int = 8192

    # TODO: enable train_kwargs
    # train_sampling_config: SamplingConfig = field(default_factory=SamplingConfig)

    val_kwargs: SamplingConfig = field(default_factory=SamplingConfig)

    max_model_len: Optional[int] = None
    max_num_seqs: int = 1024

    # note that the logprob computation should belong to the actor
    log_prob_micro_batch_size: Optional[int] = None
    log_prob_micro_batch_size_per_gpu: Optional[int] = None
    log_prob_use_dynamic_bsz: bool = False
    log_prob_max_token_len_per_gpu: int = 16384

    disable_log_stats: bool = True

    multi_stage_wake_up: bool = False
    engine_kwargs: dict = field(default_factory=dict)

    calculate_log_probs: bool = False

    agent: AgentLoopConfig = field(default_factory=AgentLoopConfig)

    trace: TraceConfig = field(default_factory=TraceConfig)

    multi_turn: MultiTurnConfig = field(default_factory=MultiTurnConfig)

    # Server configuration for sglang server mode
    server: ServerConfig = field(default_factory=ServerConfig)

    # Skill augmentation configuration for SkillRL
    skill_augmentation: SkillAugmentationConfig = field(default_factory=SkillAugmentationConfig)

    update_weights_bucket_megabytes: int = 512

    skip_rollout: bool = False

    skip_dump_dir: str = "/tmp/rollout_dump"

    profiler: Optional[ProfilerConfig] = None

    enable_chunked_prefill: bool = True

    enable_prefix_caching: bool = True

    load_format: str = "dummy"

    layered_summon: bool = False

    layer_name_map: dict = field(default_factory=dict)

    sglang_engine_mode: str = "local"

    limit_images: Optional[int] = None

    skip_tokenizer_init: bool = False

    def __post_init__(self):
        """Validate the rollout config"""
        if self.expert_parallel_size > 1:
            assert self.expert_parallel_size == (self.tensor_model_parallel_size * self.data_parallel_size), (
                "expert_parallel_size must be equal to tensor_model_parallel_size * data_parallel_size"
            )

        if self.pipeline_model_parallel_size > 1:
            if self.name == "vllm" or self.name == "sglang":
                raise NotImplementedError(
                    f"Current rollout {self.name=} not implemented pipeline_model_parallel_size > 1 yet."
                )
