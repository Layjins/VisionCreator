# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import shutil
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pprint import pprint
from typing import Optional

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.mismatch_helper import compute_rollout_importance_weights
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        """Create Ray resource pools for distributed training.

        Initializes resource pools based on the resource pool specification,
        with each pool managing GPU resources across multiple nodes.
        For FSDP backend, uses max_colocate_count=1 to merge WorkerGroups.
        For Megatron backend, uses max_colocate_count>1 for different models.
        """
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray._private.state.available_resources_per_node()
        node_available_gpus = {
            node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0)
            for node, node_info in node_available_resources.items()
        }

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum(
            [n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes]
        )
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]

        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, vLLM, and SGLang integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            reward_fn: Function for computing rewards during training.
            val_reward_fn: Function for computing rewards during validation.
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.role_worker_mapping)
        self.use_rm = need_reward_model(self.role_worker_mapping)
        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files, self.config.data, self.tokenizer, self.processor
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files, self.config.data, self.tokenizer, self.processor
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        num_workers = self.config.data["dataloader_num_workers"]

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        lines = []
        for i in range(n):
            entry = {k: v[i] for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk.
        Args:
            batch (DataProto): The batch containing rollout data
            reward_extra_infos_dict (dict): Additional reward information to log
            timing_raw (dict): Timing information for profiling
            rollout_data_dir (str): Directory path to save the rollout data
        """
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = reward_extra_infos_dict.copy()
            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_dict.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_model_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # pop those keys for generation
        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_model_keys
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        # For agent loop, we need reward model keys to compute score.
        if self.async_rollout_mode:
            gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # evaluate using reward_function
            if self.val_reward_fn is None:
                raise ValueError("val_reward_fn must be provided for validation.")
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            print(f"len reward_extra_infos_dict['reward']: {len(reward_extra_infos_dict['reward'])}")
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)
                    print(f"len reward_extra_infos_dict['{key}']: {len(reward_extra_infos_dict[key])}")

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        # Cache validation samples for skill bank dynamic update
        # Only cache when dynamic update is actually enabled to avoid
        # unnecessary memory usage in normal (non-SkillRL) training.
        skill_cfg = getattr(
            self.config.actor_rollout_ref.rollout, 'skill_augmentation', None
        )
        if (
            skill_cfg is not None
            and getattr(skill_cfg, 'enable', False)
            and getattr(skill_cfg, 'enable_dynamic_update', False)
        ):
            self._last_val_samples = {
                'inputs': sample_inputs,
                'outputs': sample_outputs,
                'scores': sample_scores,
            }

        return metric_dict

    # ------------------------------------------------------------------ #
    # Skill Bank Dynamic Update (SkillRL)                                  #
    # ------------------------------------------------------------------ #

    def _update_skills_from_validation(
        self,
        sample_inputs: list,
        sample_outputs: list,
        sample_scores: list,
        val_metrics: dict,
    ) -> dict:
        """根据 validation 结果更新 skill bank。

        仅在特定任务类型成功率低于阈值时触发更新。
        从 SkillRL/verl/trainer/ppo/ray_trainer.py 迁移，主要变更：
          - 将 Azure OpenAI o3 替换为 VLM_MODEL（与 reward 系统共享同一模型）
          - skill_memory 从 sglang_rollout 中获取（而非 val_envs.retrieval_memory）
          - 配置来源从 config.env.skills_only_memory 改为
            config.actor_rollout_ref.rollout.skill_augmentation

        Returns:
            dict: Skill-related metrics for structured logging (wandb/tensorboard).
                  Keys are prefixed with ``skill/``.
        """
        skill_metrics = {}
        skill_cfg = self.config.actor_rollout_ref.rollout.skill_augmentation
        # Lower default threshold to encourage more frequent skill updates
        # (reward mean is typically 0.8~0.95, so 1.5 ensures almost always triggered)
        threshold = getattr(skill_cfg, 'update_threshold', 1.5)

        # 检查是否需要更新：
        # 方式0 — 训练初期强制触发（用于快速验证 skill 更新功能）
        # 方式1 — 从 val_metrics 中提取成功率指标
        # 方式2 — 用整体 reward mean 判断
        needs_update = False
        low_success_info = []

        # Force skill update on first validation to quickly verify functionality
        force_first_update = getattr(skill_cfg, 'force_first_update', True)
        if force_first_update and not getattr(self, '_skill_first_update_done', False):
            needs_update = True
            low_success_info.append(f"FORCED_FIRST_UPDATE(step={self.global_steps})")
            self._skill_first_update_done = True
            print(f"[SkillUpdate] Forcing first skill update at step {self.global_steps} "
                  f"for quick functionality verification")

        # 尝试从 val_metrics 中查找成功率指标
        if not needs_update:
            for key, value in val_metrics.items():
                if 'success_rate' in key or ('acc' in key and 'mean' in key):
                    if isinstance(value, (int, float)) and value < threshold:
                        needs_update = True
                        low_success_info.append(f"{key}={value:.3f}")

        # 如果没有成功率指标，用 reward mean 作为替代
        if not low_success_info:
            reward_keys = [k for k in val_metrics if 'reward' in k and 'mean' in k]
            for key in reward_keys:
                value = val_metrics[key]
                if isinstance(value, (int, float)) and value < threshold:
                    needs_update = True
                    low_success_info.append(f"{key}={value:.3f}")
        if not needs_update:
            print(f"[SkillUpdate] All metrics above threshold {threshold}, skipping update")
            skill_metrics["skill/update_triggered"] = 0
            # Clear SA-GRPO buffer when no update needed
            if (self._sa_grpo_enabled
                    and self._sa_grpo_rollout_buffer is not None):
                for key in self._sa_grpo_rollout_buffer:
                    self._sa_grpo_rollout_buffer[key].clear()
            # Still collect skill bank metrics even when no update triggered
            skill_metrics.update(self._collect_skill_bank_metrics())
            return skill_metrics

        print(f"[SkillUpdate] Low metrics detected: {low_success_info}, "
              f"triggering skill update...")
        skill_metrics["skill/update_triggered"] = 1

        # Get skill_memory first (needed by both SA-GRPO and failure-only)
        skill_memory = self._get_skill_memory()
        if skill_memory is None:
            print("[SkillUpdate] No skill_memory found in rollout workers")
            return skill_metrics

        # === SA-GRPO branch: use functional gradient skill update ===
        if (self._sa_grpo_enabled
                and self._sa_grpo_rollout_buffer is not None):
            sa_metrics = self._sa_grpo_skill_update(
                skill_memory, skill_cfg, val_metrics,
                sample_inputs=sample_inputs,
                sample_outputs=sample_outputs,
                sample_scores=sample_scores,
            )
            skill_metrics.update(sa_metrics)
            # Collect skill bank metrics
            skill_metrics.update(self._collect_skill_bank_metrics(skill_memory))
            return skill_metrics

        # === Original failure-only mode (unchanged) ===
        # 收集失败 trajectories
        # 失败判定依据：vision_agent_reward_reflect.py 中 compute_score() 返回的
        # 总 reward 分数 ≤ failed_trajectory_threshold 的轨迹视为失败
        failed_traj_threshold = getattr(skill_cfg, 'failed_trajectory_threshold', 0.8)
        failed_trajectories = self._collect_failed_trajectories(
            sample_inputs, sample_outputs, sample_scores,
            threshold=failed_traj_threshold,
        )

        if not failed_trajectories:
            print("[SkillUpdate] No failed trajectories found")
            skill_metrics["skill/num_failed_trajectories"] = 0
            return skill_metrics

        skill_metrics["skill/num_failed_trajectories"] = len(failed_trajectories)

        # 懒加载 SkillUpdater（使用 VLM_MODEL 而非 Azure OpenAI o3）
        if not hasattr(self, '_skill_updater'):
            from verl.skills.skill_updater import SkillUpdater

            # 优先使用配置中的 VLM 设置，否则从 reward 模块导入
            vlm_api_base = getattr(skill_cfg, 'vlm_api_base', None)
            vlm_api_key = getattr(skill_cfg, 'vlm_api_key', 'EMPTY')
            vlm_model = getattr(skill_cfg, 'vlm_model', None)

            if vlm_api_base is None or vlm_model is None:
                try:
                    from verl.utils.reward_score.vision_agent_reward_reflect import (
                        VLM_API_BASE,
                        VLM_API_KEY,
                        VLM_MODEL,
                    )
                    vlm_api_base = vlm_api_base or VLM_API_BASE
                    vlm_api_key = vlm_api_key if vlm_api_key != 'EMPTY' else VLM_API_KEY
                    vlm_model = vlm_model or VLM_MODEL
                    print(f"[SkillUpdate] Using VLM config from reward module: "
                          f"model={vlm_model}, base={vlm_api_base}")
                except ImportError:
                    print("[SkillUpdate] Cannot import VLM config from reward module, "
                          "please set vlm_api_base and vlm_model in skill_augmentation config")
                    return skill_metrics

            self._skill_updater = SkillUpdater(
                vlm_api_base=vlm_api_base,
                vlm_api_key=vlm_api_key,
                vlm_model=vlm_model,
                max_new_skills_per_update=getattr(skill_cfg, 'max_new_skills_per_update', 3),
            )

        # 分析失败并生成新 skills（支持四层输出）
        print(f"[SkillUpdate] Analyzing {len(failed_trajectories)} failed "
              f"trajectories with {self._skill_updater.model}...")
        update_result = self._skill_updater.analyze_failures(
            failed_trajectories=failed_trajectories,
            current_skills=skill_memory.skills,
            skill_format=getattr(skill_memory, 'skill_format', 'tags'),
        )

        # update_result is a dict with keys:
        #   general_skills, task_specific_skills, common_mistakes, tool_skills
        total_added = 0

        # 给新技能设置初始分数
        new_skill_score = getattr(skill_cfg, 'new_skill_score', 1.0)

        def _set_score(items: list):
            for item in items:
                if 'score' not in item:
                    item['score'] = new_skill_score

        # Layer 1: general_skills
        new_general = update_result.get('general_skills', [])
        if new_general:
            _set_score(new_general)
            added = skill_memory.add_skills(new_general, category='general')
            total_added += added
            print(f"[SkillUpdate] Added {added} general skills")
            skill_metrics["skill/num_added_general"] = added

        # Layer 2: task_specific_skills
        new_task_specific = update_result.get('task_specific_skills', {})
        total_task_added = 0
        for task_type, skills_list in new_task_specific.items():
            if skills_list:
                _set_score(skills_list)
                added = skill_memory.add_skills(skills_list, category=task_type)
                total_task_added += added
                total_added += added
                print(f"[SkillUpdate] Added {added} task-specific skills "
                      f"({task_type})")
        skill_metrics["skill/num_added_task_specific"] = total_task_added

        # Layer 3: common_mistakes
        new_mistakes = update_result.get('common_mistakes', [])
        if new_mistakes:
            _set_score(new_mistakes)
            added = skill_memory.add_skills(new_mistakes, category='common_mistakes')
            total_added += added
            print(f"[SkillUpdate] Added {added} common mistakes")
            skill_metrics["skill/num_added_mistakes"] = added

        # Layer 4: tool_skills
        new_tool_skills = update_result.get('tool_skills', {})
        total_tool_added = 0
        for tool_name, skills_list in new_tool_skills.items():
            if skills_list:
                _set_score(skills_list)
                added = skill_memory.add_skills(
                    skills_list, category=f'tool:{tool_name}'
                )
                total_tool_added += added
                total_added += added
                print(f"[SkillUpdate] Added {added} tool skills ({tool_name})")
        skill_metrics["skill/num_added_tool_skills"] = total_tool_added

        # 记录本轮新增技能数
        skill_metrics["skill/num_added"] = total_added

        if total_added > 0:
            print(f"[SkillUpdate] Total added {total_added} new items "
                  f"(initial score={new_skill_score})")

            # 持久化到磁盘：
            # 1) 保存带步数的快照（用于回溯）
            save_dir = self.config.trainer.get('default_local_dir', './outputs')
            save_path = os.path.join(
                save_dir, f'updated_skills_step{self.global_steps}.json'
            )
            skill_memory.save_skills(save_path)
            print(f"[SkillUpdate] Saved snapshot to {save_path}")

            # 2) 覆写 {default_local_dir}/vision_agent_skills.json 工作副本
            #    （触发 rollout worker 的 hot-reload）
            #    注意：不再覆写原始 skills_json_path，保护源仓库中的原始技能库
            working_path = getattr(self, '_working_skills_path', None)
            if working_path:
                skill_memory.save_skills(working_path)
                print(f"[SkillUpdate] Updated working skill bank at {working_path} "
                      f"(rollout workers will hot-reload on next batch)")

            # 记录更新摘要
            summary = self._skill_updater.get_update_summary()
            print(f"[SkillUpdate] Cumulative summary: {summary}")
        else:
            print("[SkillUpdate] No new skills generated")
            skill_metrics["skill/num_added"] = 0

        # 收集当前技能库统计信息
        skill_metrics.update(self._collect_skill_bank_metrics(skill_memory))

        return skill_metrics

    def _collect_skill_bank_metrics(self, skill_memory=None) -> dict:
        """收集当前技能库的统计指标，用于结构化日志记录。

        Args:
            skill_memory: SkillsOnlyMemory 实例。如果为 None，
                          会尝试通过 _get_skill_memory() 获取。

        Returns:
            dict: 以 ``skill/`` 为前缀的指标字典，包含：
                - skill/num_general: 通用技能数量
                - skill/num_task_specific: 任务专属技能数量
                - skill/num_mistakes: 常见错误数量
                - skill/total_skills: 总技能数
                - skill/avg_score: 所有技能的平均分数
                - skill/min_score: 最低技能分数
                - skill/max_score: 最高技能分数
        """
        if skill_memory is None:
            skill_memory = getattr(self, '_cached_skill_memory', None)
        if skill_memory is None:
            # Fallback: trigger lazy initialization of skill memory
            # (copies skill bank to working dir and creates SkillsOnlyMemory)
            skill_memory = self._get_skill_memory()
        if skill_memory is None:
            return {}

        skills = skill_memory.skills
        n_general = len(skills.get('general_skills', []))
        n_task = sum(len(v) for v in skills.get('task_specific_skills', {}).values())
        n_mistakes = len(skills.get('common_mistakes', []))
        n_tool_skills = sum(len(t.get('skills', [])) for t in skills.get('tool_skills', []))
        total = n_general + n_task + n_mistakes + n_tool_skills

        # 收集所有技能的分数
        all_scores = []
        for s in skills.get('general_skills', []):
            if 'score' in s:
                all_scores.append(s['score'])
        for task_skills in skills.get('task_specific_skills', {}).values():
            for s in task_skills:
                if 'score' in s:
                    all_scores.append(s['score'])
        for s in skills.get('common_mistakes', []):
            if 'score' in s:
                all_scores.append(s['score'])
        for tool_entry in skills.get('tool_skills', []):
            for s in tool_entry.get('skills', []):
                if 'score' in s:
                    all_scores.append(s['score'])

        m = {
            "skill/num_general": n_general,
            "skill/num_task_specific": n_task,
            "skill/num_mistakes": n_mistakes,
            "skill/num_tool_skills": n_tool_skills,
            "skill/total_skills": total,
        }
        if all_scores:
            m["skill/avg_score"] = sum(all_scores) / len(all_scores)
            m["skill/min_score"] = min(all_scores)
            m["skill/max_score"] = max(all_scores)

        return m

    def _get_skill_memory(self):
        """从 actor_rollout worker group 获取 skill_memory 实例。

        由于 skill_memory 存在于 sglang_rollout 的分布式 worker 中，
        我们需要通过 Ray 间接获取。这里尝试多种方式：
        1. 直接属性访问（如果 trainer 自己持有引用）
        2. 从本进程 import 一个新的 SkillsOnlyMemory 实例（fallback）

        **重要**：trainer 侧使用 {default_local_dir}/vision_agent_skills.json 作为
        工作副本，而非直接操作原始 skills_json_path，避免训练过程中覆写源仓库文件。
        """
        # 方式 1：如果 trainer 上已经缓存了 skill_memory
        if hasattr(self, '_cached_skill_memory') and self._cached_skill_memory is not None:
            return self._cached_skill_memory

        # 方式 2：根据配置创建一个本地 SkillsOnlyMemory 实例
        skill_cfg = self.config.actor_rollout_ref.rollout.skill_augmentation
        if getattr(skill_cfg, 'enable', False):
            skills_json_path = getattr(skill_cfg, 'skills_json_path', None)
            if skills_json_path and os.path.exists(skills_json_path):
                # 确定工作目录：优先使用 working_skills_dir 配置，
                # fallback 到 trainer.default_local_dir
                working_dir = getattr(skill_cfg, 'working_skills_dir', None)
                if not working_dir:
                    working_dir = self.config.trainer.get('default_local_dir', './outputs')
                os.makedirs(working_dir, exist_ok=True)
                working_skills_path = os.path.join(
                    working_dir, os.path.basename(skills_json_path)
                )
                if not os.path.exists(working_skills_path):
                    shutil.copy2(skills_json_path, working_skills_path)
                    print(f"[SkillUpdate] Copied original skill bank to working copy: "
                          f"{skills_json_path} -> {working_skills_path}")
                else:
                    print(f"[SkillUpdate] Working skill bank already exists: "
                          f"{working_skills_path}, reusing")

                # 使用工作副本路径创建 SkillsOnlyMemory
                from verl.skills.skill_memory import SkillsOnlyMemory
                self._cached_skill_memory = SkillsOnlyMemory(
                    skills_json_path=working_skills_path,
                    retrieval_mode=getattr(skill_cfg, 'retrieval_mode', 'model_judge'),
                    max_general_skills=getattr(skill_cfg, 'max_general_skills', None),
                    max_task_specific_skills_per_type=getattr(skill_cfg, 'max_task_specific_skills_per_type', None),
                    max_common_mistakes=getattr(skill_cfg, 'max_common_mistakes', None),
                    max_tool_skills_per_tool=getattr(skill_cfg, 'max_tool_skills_per_tool', None),
                    default_skill_score=getattr(skill_cfg, 'default_skill_score', 1.0),
                )
                # 缓存工作路径，供 _update_skills_from_validation 使用
                self._working_skills_path = working_skills_path
                return self._cached_skill_memory

        return None

    def _collect_failed_trajectories(
        self,
        inputs: list,
        outputs: list,
        scores: list,
        threshold: float = 0.8,
    ) -> list:
        """收集失败的 trajectories 用于 SkillUpdater 分析。

        轨迹质量判定依据 ``vision_agent_reward_reflect.py`` 中
        ``compute_score()`` 返回的**总 reward 分数**（该分数由 plan_reward、
        format_reward、tool_call_score、result_reward、reflection_reward
        等子项加权求和归一化后得到，取值范围 [0, 1]）。

        当某条轨迹的总 reward 分数 ≤ ``threshold`` 时，该轨迹被视为失败，
        将被收集用于 SkillUpdater 的错误分析与新技能生成。

        Args:
            inputs:    Validation 的 prompt 列表。
            outputs:   模型生成的 response 列表。
            scores:    每条轨迹的总 reward 分数列表（来自
                       ``vision_agent_reward_reflect.compute_score``）。
            threshold: 失败轨迹判定阈值，reward ≤ 此值视为失败。
                       默认 0.8，可通过配置
                       ``skill_augmentation.failed_trajectory_threshold``
                       调整。

        从 SkillRL/verl/trainer/ppo/ray_trainer.py 迁移，
        适配当前的数据格式。
        """
        failed = []
        for inp, out, score in zip(inputs, outputs, scores):
            if score <= threshold:  # 基于总 reward 分数判定失败
                task_type = self._detect_task_type_from_input(inp)
                task_desc = self._extract_task_description(inp)
                trajectory = self._parse_conversation_to_steps(inp, out)
                failed.append({
                    'task': task_desc,
                    'trajectory': trajectory,
                    'task_type': task_type,
                    'reward_score': score,  # 保留总 reward 分数，供分析使用
                })
        print(f"[SkillUpdate] Collected {len(failed)} failed trajectories "
              f"(threshold={threshold:.2f}, total={len(scores)})")
        return failed[:10]  # 限制数量，避免 prompt 过长

    def _collect_failed_trajectories_raw(
        self,
        inputs: list,
        outputs: list,
        scores: list,
        threshold: float = 0.8,
    ) -> list:
        """Collect complete failed trajectories without truncation.

        Unlike ``_collect_failed_trajectories()`` which parses and truncates
        each step, this method preserves the full input + output text for
        the Summarize-then-Analyze Phase D flow.

        Args:
            inputs:    Validation prompt list.
            outputs:   Model response list.
            scores:    Per-trajectory reward scores.
            threshold: Failure threshold (reward <= this is failed).

        Returns:
            List[Dict]: Each dict contains:
              task: task description
              task_type: detected task type
              trajectory: full trajectory text (input + output, not parsed)
              raw_prompt: original input
              reward_score: reward score
        """
        failed = []
        for inp, out, score in zip(inputs, outputs, scores):
            if score <= threshold:
                task_type = self._detect_task_type_from_input(inp)
                task_desc = self._extract_task_description(inp)
                # Preserve full trajectory text, no step parsing or truncation.
                # Split into lines so _summarize_single_trajectory can iterate
                # (it expects trajectory to be a list, not a raw string).
                full_text = f"{inp}\n\n{out}"
                trajectory_lines = full_text.split('\n')
                failed.append({
                    'task': task_desc,
                    'task_type': task_type,
                    'trajectory': trajectory_lines,
                    'raw_prompt': inp,
                    'reward_score': score,
                })
        print(f"[SkillUpdate/Raw] Collected {len(failed)} full failed "
              f"trajectories (threshold={threshold:.2f}, "
              f"total={len(scores)})")
        return failed[:10]  # Limit count to avoid excessive VLM calls

    def _extract_task_description(self, inp: str) -> str:
        """从完整对话 prompt 中提取任务描述。"""
        import re
        # Vision agent 格式：用户的第一条消息
        for marker in ('<|im_start|>user\n', '\nHuman: ', '\nUser: '):
            idx = inp.find(marker)
            if idx >= 0:
                start = idx + len(marker)
                # 截取到下一个标记或末尾
                end_markers = ['<|im_end|>', '<|im_start|>', '\nHuman:', '\nAssistant:']
                end = len(inp)
                for em in end_markers:
                    em_idx = inp.find(em, start)
                    if em_idx >= 0:
                        end = min(end, em_idx)
                return inp[start:end].strip()[:1000]

        # Fallback: 通用 pattern
        patterns = [
            r'(?:Your task is to|Task:|task is to|you need to)[:\s]+(.*?)(?:\n|$)',
            r'(?:goal|objective)[:\s]+(.*?)(?:\n|$)',
        ]
        for pat in patterns:
            m = re.search(pat, inp, re.IGNORECASE)
            if m:
                return m.group(1).strip()[:1000]

        return inp[:1000]

    def _parse_conversation_to_steps(self, inp: str, out: str) -> list:
        """将完整对话解析为 trajectory 步骤列表。

        每步为 ``{'action': str, 'observation': str}``。
        """
        import re
        steps = []

        # ChatML / Qwen format
        user_turns = re.findall(
            r'<\|im_start\|>user\n(.*?)<\|im_end\|>', inp, re.DOTALL
        )
        asst_turns = re.findall(
            r'<\|im_start\|>assistant\n(.*?)<\|im_end\|>', inp, re.DOTALL
        )
        if user_turns and asst_turns:
            for obs, act in zip(user_turns, asst_turns):
                steps.append({
                    'action': act.strip()[:1500],
                    'observation': obs.strip()[:800],
                })
            # Final (failed) action — the model's last output
            steps.append({'action': out[:2000], 'observation': ''})
            return steps

        # Human / Assistant format
        user_turns = re.findall(
            r'(?:Human|User):\s*(.*?)(?=(?:Human|User|Assistant):|$)',
            inp, re.DOTALL | re.IGNORECASE,
        )
        asst_turns = re.findall(
            r'Assistant:\s*(.*?)(?=(?:Human|User|Assistant):|$)',
            inp, re.DOTALL | re.IGNORECASE,
        )
        if user_turns and asst_turns:
            for obs, act in zip(user_turns, asst_turns):
                steps.append({
                    'action': act.strip()[:1500],
                    'observation': obs.strip()[:800],
                })
            steps.append({'action': out[:2000], 'observation': ''})
            return steps

        # Fallback
        steps.append({'action': '', 'observation': inp[:3000]})
        steps.append({'action': out[:2000], 'observation': ''})
        return steps

    # ================================================================== #
    # SA-GRPO (Skill-Aligned Bilevel GRPO) methods                        #
    # ================================================================== #

    def _cache_rollout_for_sa_grpo(self, batch):
        """Cache GRPO rollout data for SA-GRPO S-step.

        Extracts trajectories, advantages, rewards from batch.
        Zero extra sampling overhead - fully reuses theta-step data.
        """
        try:
            # Extract data from batch
            if hasattr(batch, 'non_tensor_batch'):
                raw_prompts = batch.non_tensor_batch.get(
                    'raw_prompt', []
                )
                advantages = batch.batch.get('advantages', None)
                rewards = batch.batch.get(
                    'token_level_scores', None
                )
                responses = batch.non_tensor_batch.get(
                    'responses', []
                )
            else:
                return

            if advantages is None or rewards is None:
                return

            # Get response_mask for proper masked mean computation.
            # advantages and rewards are (bs, response_length) tensors
            # where padding positions are 0. We must only average over
            # valid (non-padding) tokens to avoid diluting the signal.
            response_mask = batch.batch.get(
                'response_mask', None
            )

            # Compute per-sample masked mean BEFORE converting to list
            import torch as _torch
            if (isinstance(advantages, _torch.Tensor)
                    and advantages.dim() == 2
                    and response_mask is not None):
                mask_sum = response_mask.sum(dim=-1).clamp(min=1)
                adv_per_sample = (
                    (advantages * response_mask).sum(dim=-1)
                    / mask_sum
                ).tolist()
            else:
                if hasattr(advantages, 'tolist'):
                    adv_per_sample = advantages.tolist()
                else:
                    adv_per_sample = list(advantages)

            if (isinstance(rewards, _torch.Tensor)
                    and rewards.dim() == 2
                    and response_mask is not None):
                mask_sum = response_mask.sum(dim=-1).clamp(min=1)
                rew_per_sample = (
                    (rewards * response_mask).sum(dim=-1)
                    / mask_sum
                ).tolist()
            else:
                if hasattr(rewards, 'tolist'):
                    rew_per_sample = rewards.tolist()
                else:
                    rew_per_sample = list(rewards)

            # If raw_prompts is empty, try to decode from prompts tensor
            if len(raw_prompts) == 0 and 'prompts' in batch.batch:
                raw_prompts = self.tokenizer.batch_decode(
                    batch.batch['prompts'], skip_special_tokens=True
                )
            if len(responses) == 0 and 'responses' in batch.batch:
                responses = self.tokenizer.batch_decode(
                    batch.batch['responses'], skip_special_tokens=True
                )

            # Cache each trajectory
            for i in range(len(raw_prompts) if raw_prompts else 0):
                adv = adv_per_sample[i] if i < len(adv_per_sample) else 0.0
                rew = rew_per_sample[i] if i < len(rew_per_sample) else 0.0
                # If advantage/reward is still a sequence (fallback),
                # take mean over non-zero elements only
                if isinstance(adv, (list, tuple)):
                    non_zero = [v for v in adv if v != 0.0]
                    adv = sum(non_zero) / len(non_zero) if non_zero else 0.0
                if isinstance(rew, (list, tuple)):
                    non_zero = [v for v in rew if v != 0.0]
                    rew = sum(non_zero) / len(non_zero) if non_zero else 0.0

                # raw_prompts[i] may be list (chat messages) or str
                raw_prompt_i = (
                    raw_prompts[i] if i < len(raw_prompts) else ""
                )
                if isinstance(raw_prompt_i, (list, tuple)):
                    raw_prompt_i = " ".join(
                        str(m.get('content', m) if isinstance(m, dict)
                            else m)
                        for m in raw_prompt_i
                    )
                raw_prompt_i = str(raw_prompt_i)

                query = self._extract_task_description(
                    raw_prompt_i
                ) if raw_prompt_i else ""
                task_type = self._detect_task_type_from_input(
                    raw_prompt_i
                ) if raw_prompt_i else "unknown"

                # responses[i] is a string; split into lines so
                # _summarize_single_trajectory can iterate properly
                # (it expects trajectory to be a list, not a raw string).
                resp_i = (
                    responses[i] if i < len(responses) else ""
                )
                if isinstance(resp_i, str):
                    traj_lines = resp_i.split('\n')
                elif isinstance(resp_i, list):
                    traj_lines = resp_i
                else:
                    traj_lines = []

                traj_data = {
                    'task': query,
                    'task_type': task_type,
                    'trajectory': traj_lines,
                    'raw_prompt': (
                        raw_prompts[i] if i < len(raw_prompts) else []
                    ),
                }

                buf = self._sa_grpo_rollout_buffer
                buf['trajectories'].append(traj_data)
                buf['advantages'].append(float(adv))
                buf['rewards'].append(float(rew))
                buf['queries'].append(query)
                buf['task_types'].append(task_type)

            # Limit buffer size (keep recent data)
            skill_cfg = (
                self.config.actor_rollout_ref.rollout
                .skill_augmentation
            )
            window = getattr(
                skill_cfg, 'sa_grpo_collect_window', 1
            )
            n_prompts = len(raw_prompts) if raw_prompts else 1
            max_buf = window * n_prompts * 10
            for key in self._sa_grpo_rollout_buffer:
                if len(self._sa_grpo_rollout_buffer[key]) > max_buf:
                    self._sa_grpo_rollout_buffer[key] = \
                        self._sa_grpo_rollout_buffer[key][-max_buf:]

        except Exception as e:
            print(f"[SA-GRPO] Warning: failed to cache rollout "
                  f"data: {e}")

    def _sa_grpo_skill_update(self, skill_memory, skill_cfg,
                               val_metrics,
                               sample_inputs=None,
                               sample_outputs=None,
                               sample_scores=None):
        """SA-GRPO mode S-step (with optional Hybrid + Eval Gate).

        Args:
            skill_memory: SkillsOnlyMemory instance.
            skill_cfg: SkillAugmentationConfig.
            val_metrics: Validation metrics dict.
            sample_inputs: Validation inputs (for Hybrid mode).
            sample_outputs: Validation outputs (for Hybrid mode).
            sample_scores: Validation scores (for Hybrid mode).

        Returns:
            dict: skill/ prefixed metrics dictionary.
        """
        skill_metrics = {}
        print("[SA-GRPO] Using functional gradient skill update...")

        buffer = self._sa_grpo_rollout_buffer
        if not buffer['trajectories']:
            print("[SA-GRPO] Rollout buffer is empty, "
                  "skipping SA-GRPO S-step for this interval")
            for key in self._sa_grpo_rollout_buffer:
                self._sa_grpo_rollout_buffer[key].clear()
            skill_metrics["skill/num_added"] = 0
            return skill_metrics

        # Lazy init SkillUpdater
        if not hasattr(self, '_skill_updater'):
            self._init_skill_updater_for_sa_grpo(skill_cfg)
            if not hasattr(self, '_skill_updater'):
                return skill_metrics

        # Build eval_fn (v1.7: full Eval Gate implementation)
        # sa_grpo_eval_tolerance = 1.0 → skip Eval Gate (no extra rollout)
        # sa_grpo_eval_tolerance < 1.0 → enable full Eval Gate
        eval_tolerance = getattr(
            skill_cfg, 'sa_grpo_eval_tolerance', 1.0
        )
        if eval_tolerance < 1.0:
            eval_fn = self._build_eval_fn_for_sa_grpo(
                skill_memory, skill_cfg
            )
            print(f"[SA-GRPO] Eval Gate ENABLED: "
                  f"tolerance={eval_tolerance}, "
                  f"will do extra validation rollout")
        else:
            eval_fn = None  # tolerance=1.0 → skip Eval Gate
            print("[SA-GRPO] Eval Gate DISABLED: "
                  "tolerance=1.0, relying on Trust Region only")

        # Call SA-GRPO core algorithm
        skill_format = getattr(
            skill_memory, 'skill_format', 'tags'
        )
        update_result = \
            self._skill_updater.functional_gradient_skill_update(
                trajectories=buffer['trajectories'],
                advantages=buffer['advantages'],
                rewards=buffer['rewards'],
                current_skills=skill_memory.skills,
                skill_format=skill_format,
                eval_fn=eval_fn,
                eval_tolerance=getattr(
                    skill_cfg, 'sa_grpo_eval_tolerance', 1.0
                ),
                top_k_trajectories=getattr(
                    skill_cfg, 'sa_grpo_top_k_trajectories', 5
                ),
                semantic_dedup_threshold=getattr(
                    skill_cfg,
                    'sa_grpo_semantic_dedup_threshold', 0.85
                ),
                shrink_on_fail=getattr(
                    skill_cfg, 'sa_grpo_shrink_on_fail', True
                ),
            )

        # Check if rolled back
        meta = update_result.get('sa_grpo_meta', {})
        if meta.get('rollback', False):
            print("[SA-GRPO] Update rolled back, "
                  "no changes to skill bank")
            skill_metrics["skill/num_added"] = 0
        else:
            # Apply skill update (shared downstream logic)
            total_added = self._apply_sa_grpo_skill_update(
                update_result, skill_memory, skill_cfg
            )
            skill_metrics["skill/num_added"] = total_added

        # Record SA-GRPO metrics
        if meta:
            skill_metrics["skill/sa_grpo_positive"] = meta.get(
                'num_positive_trajectories', 0
            )
            skill_metrics["skill/sa_grpo_negative"] = meta.get(
                'num_negative_trajectories', 0
            )
            skill_metrics["skill/sa_grpo_eval_passed"] = (
                1 if meta.get('eval_passed') else 0
            )
            skill_metrics["skill/sa_grpo_rollback"] = (
                1 if meta.get('rollback') else 0
            )
            if meta.get('eval_score_new') is not None:
                skill_metrics["skill/sa_grpo_eval_score_new"] = \
                    meta['eval_score_new']
            if meta.get('eval_score_old') is not None:
                skill_metrics["skill/sa_grpo_eval_score_old"] = \
                    meta['eval_score_old']
            print(
                f"[SA-GRPO] Meta: "
                f"positive={meta.get('num_positive_trajectories', 0)}"
                f", negative="
                f"{meta.get('num_negative_trajectories', 0)}"
                f", eval_passed={meta.get('eval_passed', 'N/A')}"
                f", rollback={meta.get('rollback', False)}"
            )

        # === Phase D: Failure-Only supplement (Hybrid mode, v1.8) ===
        # Summarize-then-Analyze: collect full trajectories → per-traj
        # summary → aggregate summaries → generate skills
        failure_only_supplement = getattr(
            skill_cfg, 'sa_grpo_enable_failure_only_supplement', False
        )
        if (failure_only_supplement
                and sample_inputs is not None
                and sample_outputs is not None
                and sample_scores is not None):
            print("[SA-GRPO/Hybrid] Running failure-only supplement "
                  "(Summarize-then-Analyze) on validation set...")

            # Step 12: Collect full failed trajectories (no truncation)
            failed_traj_threshold = getattr(
                skill_cfg, 'failed_trajectory_threshold', 0.8
            )
            failed_trajectories_raw = \
                self._collect_failed_trajectories_raw(
                    sample_inputs, sample_outputs, sample_scores,
                    threshold=failed_traj_threshold,
                )

            if failed_trajectories_raw:
                skill_metrics[
                    "skill/hybrid_num_failed_trajectories"
                ] = len(failed_trajectories_raw)
                print(
                    f"[SA-GRPO/Hybrid] Found "
                    f"{len(failed_trajectories_raw)} failed "
                    f"trajectories in validation set"
                )

                # Step 13: Per-trajectory summarization
                # Reuse SA-GRPO's summarization infrastructure
                import time as _time
                _summ_start = _time.time()
                trajectory_summaries = []
                for i, traj in enumerate(failed_trajectories_raw):
                    try:
                        summary = \
                            self._skill_updater \
                            ._summarize_single_trajectory(
                                traj,
                                advantage=-1.0,
                                reward=traj['reward_score'],
                                group='negative',
                            )
                        trajectory_summaries.append({
                            'task': traj['task'],
                            'task_type': traj['task_type'],
                            'reward_score': traj['reward_score'],
                            'summary': summary,
                        })
                        print(
                            f"[SA-GRPO/Hybrid] Summarized "
                            f"trajectory {i+1}/"
                            f"{len(failed_trajectories_raw)} "
                            f"({len(summary)} chars)"
                        )
                    except Exception as e:
                        print(
                            f"[SA-GRPO/Hybrid] Failed to "
                            f"summarize trajectory {i+1}: {e}"
                        )
                        # Fallback: use truncated raw text
                        max_chars = getattr(
                            self._skill_updater,
                            'max_trajectory_chars_for_summary',
                            30000,
                        )
                        raw_text = '\n'.join(
                            traj['trajectory']
                        )
                        fallback_text = raw_text[:max_chars]
                        trajectory_summaries.append({
                            'task': traj['task'],
                            'task_type': traj['task_type'],
                            'reward_score': traj['reward_score'],
                            'summary': fallback_text,
                        })
                _summ_elapsed = _time.time() - _summ_start
                print(
                    f"[SA-GRPO/Hybrid] Summarization completed "
                    f"in {_summ_elapsed:.1f}s "
                    f"({len(trajectory_summaries)}/"
                    f"{len(failed_trajectories_raw)} succeeded)"
                )

                # Step 14: Aggregate summaries → generate skills
                if trajectory_summaries:
                    failure_result = \
                        self._skill_updater \
                        .analyze_failures_from_summaries(
                            trajectory_summaries=trajectory_summaries,
                            current_skills=skill_memory.skills,
                            skill_format=skill_format,
                        )

                    # Count failure-only candidates
                    failure_candidates_count = (
                        len(failure_result.get(
                            'general_skills', []))
                        + sum(
                            len(v) for v in failure_result.get(
                                'task_specific_skills', {}
                            ).values()
                        )
                        + len(failure_result.get(
                            'common_mistakes', []))
                        + sum(
                            len(v) for v in failure_result.get(
                                'tool_skills', {}
                            ).values()
                        )
                    )

                    if failure_candidates_count > 0:
                        # Step 15: Semantic dedup
                        if hasattr(
                            self._skill_updater,
                            '_semantic_dedup_candidates',
                        ):
                            dedup_threshold = getattr(
                                skill_cfg,
                                'sa_grpo_semantic_dedup_threshold',
                                0.85,
                            )
                            failure_result = (
                                self._skill_updater
                                ._semantic_dedup_candidates(
                                    failure_result,
                                    skill_memory.skills,
                                    threshold=dedup_threshold,
                                )
                            )

                        # Step 16: Write to skill bank
                        failure_added = \
                            self._apply_sa_grpo_skill_update(
                                failure_result,
                                skill_memory,
                                skill_cfg,
                            )
                        skill_metrics[
                            "skill/hybrid_failure_only_added"
                        ] = failure_added
                        print(
                            f"[SA-GRPO/Hybrid] Added "
                            f"{failure_added} failure-only "
                            f"skills from validation set"
                        )
                    else:
                        print(
                            "[SA-GRPO/Hybrid] "
                            "analyze_failures_from_summaries "
                            "returned no valid candidates"
                        )
                        skill_metrics[
                            "skill/hybrid_failure_only_added"
                        ] = 0
                else:
                    print(
                        "[SA-GRPO/Hybrid] All trajectory "
                        "summarizations failed"
                    )
                    skill_metrics[
                        "skill/hybrid_failure_only_added"
                    ] = 0
            else:
                print(
                    "[SA-GRPO/Hybrid] No failed trajectories "
                    "found in validation set, skipping supplement"
                )
                skill_metrics[
                    "skill/hybrid_num_failed_trajectories"
                ] = 0
                skill_metrics[
                    "skill/hybrid_failure_only_added"
                ] = 0

        # Clear buffer
        for key in self._sa_grpo_rollout_buffer:
            self._sa_grpo_rollout_buffer[key].clear()

        return skill_metrics

    def _build_eval_fn_for_sa_grpo(self, skill_memory, skill_cfg):
        """Build eval_fn callback for Eval Gate (v1.7).

        eval_fn(candidate_skills) -> float:
          Temporarily inject candidate_skills into skill bank,
          run a full validation rollout, return average reward.

        Key design:
          - score_old reuses _validate() cached scores (zero extra cost)
          - score_new does extra validation rollout via hot-reload
          - Atomic restore: finally block ensures original skill bank is restored

        Returns:
            Callable: eval_fn(candidate_skills_dict) -> float
        """
        import numpy as np
        import uuid

        # Cache score_old from last validation (reuse, no extra rollout)
        cached_score_old = None
        if hasattr(self, '_last_val_samples'):
            scores = self._last_val_samples.get('scores', [])
            if scores:
                cached_score_old = sum(scores) / len(scores)
                print(f"[SA-GRPO/EvalGate] Cached score_old from "
                      f"last validation: {cached_score_old:.4f} "
                      f"(mean of {len(scores)} samples)")

        def eval_fn(candidate_skills: dict) -> float:
            """Evaluate candidate skill bank on validation set.

            Args:
                candidate_skills: Candidate skill bank (full 4-layer dict).
                    If same object as skill_memory.skills, return cached score_old.

            Returns:
                float: Validation set average reward.
            """
            nonlocal cached_score_old

            import json
            import tempfile
            import shutil
            import time as _time

            # Fast path: evaluating current skill bank (score_old)
            # → return cached value, no extra rollout
            if candidate_skills is skill_memory.skills:
                if cached_score_old is not None:
                    print(f"[SA-GRPO/EvalGate] Using cached score_old: "
                          f"{cached_score_old:.4f}")
                    return cached_score_old

            # Slow path: need extra validation rollout
            print("[SA-GRPO/EvalGate] Running extra validation "
                  "rollout with candidate skills...")

            working_path = getattr(
                self, '_working_skills_path', None
            )
            if working_path is None:
                print("[SA-GRPO/EvalGate] WARNING: No working "
                      "skills path, cannot do eval rollout")
                return cached_score_old or 0.0

            # Step 1: Backup current working skills (atomic)
            backup_path = working_path + '.eval_backup'
            if os.path.exists(working_path):
                shutil.copy2(working_path, backup_path)

            avg_score = cached_score_old or 0.0
            try:
                # Step 2: Write candidate skills to working path
                # (triggers worker hot-reload)
                # Use atomic write: write to temp file then os.replace
                temp_fd, temp_path = tempfile.mkstemp(
                    suffix='.json',
                    dir=os.path.dirname(working_path),
                )
                fd_closed = False
                try:
                    with os.fdopen(temp_fd, 'w') as f:
                        fd_closed = True  # os.fdopen takes ownership
                        json.dump(candidate_skills, f,
                                  ensure_ascii=False)
                    os.replace(temp_path, working_path)
                except Exception:
                    if not fd_closed:
                        try:
                            os.close(temp_fd)
                        except OSError:
                            pass
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    raise

                # Step 3: Wait for worker hot-reload
                _time.sleep(1)

                # Step 4: Run full validation rollout
                eval_scores = []
                for test_data in self.val_dataloader:
                    test_batch = DataProto.from_single_dict(test_data)

                    if "uid" not in test_batch.non_tensor_batch:
                        test_batch.non_tensor_batch["uid"] = np.array(
                            [str(uuid.uuid4())
                             for _ in range(len(test_batch.batch))],
                            dtype=object,
                        )

                    test_batch = test_batch.repeat(
                        repeat_times=self.config.actor_rollout_ref
                        .rollout.val_kwargs.n,
                        interleave=True,
                    )

                    test_gen_batch = self._get_gen_batch(test_batch)
                    test_gen_batch.meta_info = {
                        "eos_token_id": self.tokenizer.eos_token_id,
                        "pad_token_id": self.tokenizer.pad_token_id,
                        "recompute_log_prob": False,
                        "do_sample": self.config.actor_rollout_ref
                        .rollout.val_kwargs.do_sample,
                        "validate": True,
                        "global_steps": self.global_steps,
                    }

                    size_divisor = (
                        self.actor_rollout_wg.world_size
                        if not self.async_rollout_mode
                        else self.config.actor_rollout_ref.rollout
                        .agent.num_workers
                    )
                    test_gen_batch_padded, pad_size = \
                        pad_dataproto_to_divisor(
                            test_gen_batch, size_divisor
                        )

                    if not self.async_rollout_mode:
                        test_output = \
                            self.actor_rollout_wg.generate_sequences(
                                test_gen_batch_padded
                            )
                    else:
                        test_output = \
                            self.async_rollout_manager \
                            .generate_sequences(
                                test_gen_batch_padded
                            )

                    test_output = unpad_dataproto(
                        test_output, pad_size=pad_size
                    )
                    test_batch = test_batch.union(test_output)
                    test_batch.meta_info["validate"] = True

                    # Compute reward
                    result = self.val_reward_fn(
                        test_batch, return_dict=True
                    )
                    reward_tensor = result["reward_tensor"]
                    scores = reward_tensor.sum(-1).cpu().tolist()
                    eval_scores.extend(scores)

                # Step 5: Compute average reward
                if eval_scores:
                    avg_score = sum(eval_scores) / len(eval_scores)
                else:
                    avg_score = 0.0

                print(f"[SA-GRPO/EvalGate] Eval rollout completed: "
                      f"avg_score={avg_score:.4f} "
                      f"({len(eval_scores)} samples)")

            except Exception as e:
                print(f"[SA-GRPO/EvalGate] Eval rollout failed: {e}")
                import traceback
                traceback.print_exc()
                avg_score = cached_score_old or 0.0

            finally:
                # Step 6: Restore original skill bank (atomic)
                try:
                    if os.path.exists(backup_path):
                        os.replace(backup_path, working_path)
                        _time.sleep(1)  # Wait for worker to restore
                except Exception as restore_err:
                    print(f"[SA-GRPO/EvalGate] WARNING: Failed to "
                          f"restore skill bank: {restore_err}")

            return avg_score

        return eval_fn

    def _init_skill_updater_for_sa_grpo(self, skill_cfg):
        """Lazy init SkillUpdater (shared by SA-GRPO and failure-only)."""
        from verl.skills.skill_updater import SkillUpdater
        vlm_api_base = getattr(skill_cfg, 'vlm_api_base', None)
        vlm_api_key = getattr(skill_cfg, 'vlm_api_key', 'EMPTY')
        vlm_model = getattr(skill_cfg, 'vlm_model', None)
        if vlm_api_base is None or vlm_model is None:
            try:
                from verl.utils.reward_score.vision_agent_reward_reflect import (
                    VLM_API_BASE, VLM_API_KEY, VLM_MODEL,
                )
                vlm_api_base = vlm_api_base or VLM_API_BASE
                vlm_api_key = vlm_api_key if vlm_api_key != 'EMPTY' else VLM_API_KEY
                vlm_model = vlm_model or VLM_MODEL
            except ImportError:
                print("[SkillUpdate] WARNING: Cannot import VLM "
                      "config, skipping")
                return
        self._skill_updater = SkillUpdater(
            vlm_api_base=vlm_api_base,
            vlm_api_key=vlm_api_key,
            vlm_model=vlm_model,
            max_new_skills_per_update=getattr(
                skill_cfg, 'max_new_skills_per_update', 3
            ),
            enable_trajectory_summarization=getattr(
                skill_cfg,
                'enable_trajectory_summarization', True
            ),
            summary_max_tokens=getattr(
                skill_cfg, 'summary_max_tokens', 512
            ),
            summary_max_workers=getattr(
                skill_cfg, 'summary_max_workers', 1
            ),
            max_trajectory_chars_for_summary=getattr(
                skill_cfg,
                'max_trajectory_chars_for_summary', 30000
            ),
        )

    def _apply_sa_grpo_skill_update(self, update_result, skill_memory,
                                     skill_cfg):
        """Apply SA-GRPO update result to skill bank.

        Includes: layer-wise add -> set score -> save snapshot -> update working copy.
        """
        new_skill_score = getattr(
            skill_cfg, 'new_skill_score', 1.0
        )
        total_added = 0

        def _set_score(items):
            for item in items:
                if 'score' not in item:
                    item['score'] = new_skill_score

        # Layer 1: general_skills
        general_new = update_result.get('general_skills', [])
        if general_new:
            _set_score(general_new)
            added = skill_memory.add_skills(
                general_new, category='general'
            )
            total_added += added
            print(f"[SkillUpdate] Added {added} general skills")

        # Layer 2: task_specific_skills
        for task_type, skills in update_result.get(
            'task_specific_skills', {}
        ).items():
            if skills:
                _set_score(skills)
                added = skill_memory.add_skills(
                    skills, category=task_type
                )
                total_added += added
                print(f"[SkillUpdate] Added {added} task-specific "
                      f"skills for '{task_type}'")

        # Layer 3: common_mistakes
        mistakes_new = update_result.get('common_mistakes', [])
        if mistakes_new:
            _set_score(mistakes_new)
            added = skill_memory.add_skills(
                mistakes_new, category='common_mistakes'
            )
            total_added += added
            print(f"[SkillUpdate] Added {added} common mistakes")

        # Layer 4: tool_skills
        for tool_name, skills in update_result.get(
            'tool_skills', {}
        ).items():
            if skills:
                _set_score(skills)
                added = skill_memory.add_skills(
                    skills, category=f'tool:{tool_name}'
                )
                total_added += added
                print(f"[SkillUpdate] Added {added} tool skills "
                      f"for '{tool_name}'")

        if total_added > 0:
            # Save snapshot
            save_dir = self.config.trainer.get(
                'default_local_dir', './outputs'
            )
            save_path = os.path.join(
                save_dir,
                f'updated_skills_step{self.global_steps}.json'
            )
            skill_memory.save_skills(save_path)
            print(f"[SkillUpdate] Saved snapshot to {save_path}")

            # Update working copy (trigger hot-reload)
            working_path = getattr(
                self, '_working_skills_path', None
            )
            if working_path:
                skill_memory.save_skills(working_path)
                print(f"[SkillUpdate] Updated working copy "
                      f"at {working_path}")

            # Record summary
            if hasattr(self, '_skill_updater'):
                summary = self._skill_updater.get_update_summary()
                print(f"[SkillUpdate] Cumulative summary: "
                      f"{summary}")
        else:
            print("[SkillUpdate] No new skills generated "
                  "in this update")

        return total_added

    def _detect_task_type_from_input(self, inp: str) -> str:
        """从输入中检测 vision agent 任务类型。

        与 skill_memory.py 中的 _detect_task_type 保持一致的关键词映射。
        """
        inp_lower = inp.lower()

        # 按匹配优先级排列（最具体的在前）
        type_keywords = {
            'multi_image_composition': [
                '合成', '合并', '融合', 'compose', 'composite', 'combine', 'merge',
                'image 1', 'image 2', 'image1', 'image2',
            ],
            'image2multi_image': [
                '同一角色', '不同场景', '同一人物', 'same character', 'different scene',
            ],
            'text2multi_image': [
                '漫画', '绘本', '连环画', '分镜', '多张', 'comic', 'storyboard',
                'picture book', 'multiple image',
            ],
            'single_image_editing': [
                '编辑', '修改', '替换', '移除', '变成', 'edit', 'modify', 'replace',
                'remove', 'change', 'transform',
            ],
            'physics_visual': [
                '物理', '重力', '流体', '倒水', 'physics', 'gravity', 'fluid',
                'pour', 'splash', 'collision',
            ],
            # 注意：key 必须与 skill bank JSON 中 task_specific_skills 的 key 一致
            'text2single_image': [
                '生成', '画', '创建图', 'generate', 'create', 'draw',
            ],
        }

        for task_type, keywords in type_keywords.items():
            if any(kw in inp_lower for kw in keywords):
                return task_type

        return 'text2single_image'  # default fallback

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cfg = omega_conf_to_dataclass(self.config.critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        self.rm_wg = None
        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            from verl.experimental.agent_loop import AgentLoopManager

            self.async_rollout_mode = True
            self.async_rollout_manager = AgentLoopManager(
                config=self.config, worker_group=self.actor_rollout_wg, rm_wg=self.rm_wg
            )

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)
            if self.use_rm:
                self.rm_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()
            if self.use_rm:
                self.rm_wg.stop_profile()

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def compute_rollout_importance_weights_and_add_to_batch(self, batch: DataProto) -> tuple[DataProto, dict]:
        """Compute rollout importance sampling weights and mismatch metrics, conditionally add weights to batch.

        This method computes IS weights to correct for distribution mismatch between
        rollout policy and training policy. It always computes metrics when enabled, but
        only adds weights to batch if algorithm.rollout_is is True.

        Args:
            batch: DataProto containing old_log_probs, rollout_log_probs, response_mask

        Returns:
            Tuple of (updated_batch, metrics) where:
                - updated_batch: Batch with rollout_is_weights added (if rollout_is=True)
                - metrics: Dictionary of IS and mismatch metrics (all with mismatch/ prefix)
        """
        # Compute rollout IS weights if enabled and data is available
        # rollout_is_threshold is the main on/off switch
        if self.config.algorithm.rollout_is_threshold is not None and "rollout_log_probs" in batch.batch:
            rollout_is_weights, rollout_is_metrics = compute_rollout_importance_weights(
                old_log_prob=batch.batch["old_log_probs"],
                rollout_log_prob=batch.batch["rollout_log_probs"],
                response_mask=batch.batch["response_mask"],
                rollout_is_level=self.config.algorithm.rollout_is_level,
                rollout_is_mode=self.config.algorithm.rollout_is_mode,
                rollout_is_threshold=self.config.algorithm.rollout_is_threshold,
                rollout_is_threshold_lower=self.config.algorithm.rollout_is_threshold_lower,
                rollout_is_veto_threshold=self.config.algorithm.rollout_is_veto_threshold,
            )

            # Control: Should we apply weights to policy loss?
            # True = add weights to batch (actor will apply them)
            # False = don't add weights (metrics only, no loss modification)
            apply_weights = self.config.algorithm.get("rollout_is", False)

            if apply_weights:
                # Add IS weights to batch for distribution to workers
                batch = batch.union(rollout_is_weights)

            return batch, rollout_is_metrics

        # Return unchanged batch and empty metrics if IS is disabled
        return batch, {}

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # SA-GRPO state initialization
        self._sa_grpo_enabled = False
        self._sa_grpo_rollout_buffer = None
        skill_cfg = getattr(
            self.config.actor_rollout_ref.rollout,
            'skill_augmentation', None
        )
        if (
            skill_cfg is not None
            and getattr(skill_cfg, 'enable', False)
            and getattr(skill_cfg, 'enable_dynamic_update', False)
            and getattr(skill_cfg, 'enable_sa_grpo', False)
        ):
            self._sa_grpo_enabled = True
            self._sa_grpo_rollout_buffer = {
                'trajectories': [],
                'advantages': [],
                'rewards': [],
                'queries': [],
                'task_types': [],
            }
            print("[SA-GRPO] Enabled: functional gradient skill update "
                  "with trust region")
        elif (
            skill_cfg is not None
            and getattr(skill_cfg, 'enable_sa_grpo', False)
        ):
            # enable_sa_grpo=True but prerequisites not met
            print("[SA-GRPO] WARNING: enable_sa_grpo=True but "
                  "enable/enable_dynamic_update not both True. "
                  "Falling back to failure-only SkillUpdate.")

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        if self.reward_fn is None:
                            raise ValueError("A reward_fn is required for REMAX advantage estimation.")

                        with marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            if not self.async_rollout_mode:
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                            else:
                                gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    # TODO: Decouple the DP balancing and mini-batching.
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(data=batch, reward_fn=self.reward_fn)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            from verl.utils.debug.metrics import calculate_debug_metrics

                            metrics.update(calculate_debug_metrics(batch))

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref", timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute rollout importance sampling weights centrally (once per batch)
                        # This corrects for mismatch between rollout policy and training policy
                        # Also computes mismatch metrics (KL, PPL, etc.)
                        batch, is_metrics = self.compute_rollout_importance_weights_and_add_to_batch(batch)
                        # IS and mismatch metrics already have mismatch/ prefix
                        metrics.update(is_metrics)

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    # Cache rollout data for SA-GRPO S-step
                    if self._sa_grpo_enabled and \
                            self._sa_grpo_rollout_buffer is not None:
                        self._cache_rollout_for_sa_grpo(batch)

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                    # === Skill Bank 动态更新 ===
                    skill_cfg = getattr(
                        self.config.actor_rollout_ref.rollout, 'skill_augmentation', None
                    )
                    if (
                        skill_cfg is not None
                        and getattr(skill_cfg, 'enable', False)
                        and getattr(skill_cfg, 'enable_dynamic_update', False)
                        and hasattr(self, '_last_val_samples')
                    ):
                        try:
                            skill_update_metrics = self._update_skills_from_validation(
                                sample_inputs=self._last_val_samples['inputs'],
                                sample_outputs=self._last_val_samples['outputs'],
                                sample_scores=self._last_val_samples['scores'],
                                val_metrics=val_metrics,
                            )
                            if skill_update_metrics:
                                metrics.update(skill_update_metrics)
                        except Exception as e:
                            print(f"[SkillUpdate] Error during skill update: {e}")
                            import traceback
                            traceback.print_exc()
                    elif (
                        skill_cfg is not None
                        and getattr(skill_cfg, 'enable', False)
                    ):
                        # 即使未开启动态更新，也在 validation 时记录当前技能库统计
                        skill_bank_metrics = self._collect_skill_bank_metrics()
                        if skill_bank_metrics:
                            metrics.update(skill_bank_metrics)

                # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                # Check if the conditions for saving a checkpoint are met.
                # The conditions include a mandatory condition (1) and
                # one of the following optional conditions (2/3/4):
                # 1. The save frequency is set to a positive value.
                # 2. It's the last training step.
                # 3. The current step number is a multiple of the save frequency.
                # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # === SkillRL: 确保每步都记录技能库统计到结构化日志 ===
                # 如果本步已经通过 validation + skill update 记录了 skill/ 指标则跳过
                skill_cfg = getattr(
                    self.config.actor_rollout_ref.rollout, 'skill_augmentation', None
                )
                if (
                    skill_cfg is not None
                    and getattr(skill_cfg, 'enable', False)
                    and not any(k.startswith("skill/") for k in metrics)
                ):
                    skill_bank_metrics = self._collect_skill_bank_metrics()
                    if skill_bank_metrics:
                        metrics.update(skill_bank_metrics)

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
