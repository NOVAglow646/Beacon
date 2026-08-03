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
import re
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
from pprint import pprint
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup, ResourcePoolManager
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.distillation.losses import is_distillation_enabled
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_beacon_metrics,
    compute_conditional_accuracy,
    compute_data_metrics,
    compute_train_acc_by_dataset_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import (
    Role,
    WorkerType,
    need_critic,
    need_reference_policy,
    need_reward_model,
    need_teacher_policy,
)
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.debug.log_prob import print_log_prob_debug, write_debug_jsonl
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.config import DistillationConfig, EngineConfig
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


def _mean_max_min_metrics(prefix: str, values: Any) -> dict[str, float]:
    if isinstance(values, torch.Tensor):
        values = values.detach().float().reshape(-1)
        if values.numel() == 0:
            return {f"{prefix}/mean": float("nan"), f"{prefix}/max": float("nan"), f"{prefix}/min": float("nan")}
        return {
            f"{prefix}/mean": torch.mean(values).item(),
            f"{prefix}/max": torch.max(values).item(),
            f"{prefix}/min": torch.min(values).item(),
        }

    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return {f"{prefix}/mean": float("nan"), f"{prefix}/max": float("nan"), f"{prefix}/min": float("nan")}
    return {
        f"{prefix}/mean": float(np.mean(values)),
        f"{prefix}/max": float(np.max(values)),
        f"{prefix}/min": float(np.min(values)),
    }


def _mean_present_values(values: Any) -> float:
    values = np.asarray(values, dtype=object).reshape(-1)
    values = [value for value in values if value is not None]
    if not values:
        return float("nan")
    return float(np.mean(np.asarray(values, dtype=np.float32)))


_AUX_TRAJECTORY_COLUMNS = [
    "step",
    "split",
    "sample_no",
    "idx",
    "uid",
    "data_source",
    "ground_truth",
    "score",
    "reward",
    "acc",
    "judge_reason",
    "num_turns",
    "num_tool_calls",
    "prompt",
    "trajectory",
    "response",
    "fallback_answer",
]

_PROGRESS_POSITIONS = {
    "training": 0,
    "train_rollout": 1,
    "train_baseline_rollout": 2,
    "actor_log_prob": 3,
    "ref_log_prob": 4,
    "values": 5,
    "update_critic": 6,
    "update_actor": 7,
    "save_checkpoint": 8,
    "update_weights": 9,
    "validation": 10,
    "validation_rollout": 11,
}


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
        # Reward-component estimators need raw non-tensor reward outputs.
        if adv_estimator in (
            AdvantageEstimator.GDPO,
            "gdpo",
            AdvantageEstimator.BEACON,
            "beacon",
        ):
            adv_kwargs["non_tensor_batch"] = data.non_tensor_batch
            adv_kwargs["batch"] = data.batch
        # Add sum_pi_squared for Optimal Token Baseline
        if adv_estimator in (AdvantageEstimator.OPTIMAL_TOKEN_BASELINE, AdvantageEstimator.TIR_OPTIMAL_TOKEN_BASELINE):
            # Check if sum_pi_squared is available
            assert "sum_pi_squared" in data.batch, (
                "Step-dependent optimal baseline requires sum_pi_squared from actor. "
                "Please set actor.calculate_sum_pi_squared=True in config."
            )
            adv_kwargs["sum_pi_squared"] = data.batch["sum_pi_squared"]
            # old_log_probs needed for path-variance proxy: w_t = 1 - 2*exp(old_log_probs) + sum_pi_squared
            adv_kwargs["old_log_probs"] = data.batch["old_log_probs"]
            # Get pre-computed rollout IS weights if available
            rollout_is_weights = data.batch.get("rollout_is_weights", None)
            adv_kwargs["rollout_is_weights"] = rollout_is_weights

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

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping or Role.ActorRolloutRef in role_worker_mapping, (
                f"{role_worker_mapping.keys()=}"
            )

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.config)
        self.use_teacher_policy = need_teacher_policy(self.config)

        self.use_rm = need_reward_model(self.config)

        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)
        self.use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
        self._beacon_group_buffer: list[tuple[DataProto, dict[str, Any]]] = []
        self._beacon_num_gen_batches = 0
        self._beacon_prefilter_acc_values: list[np.ndarray] = []
        self._beacon_prefilter_group_counts: list[tuple[int, int, int]] = []

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        self.checkpoint_manager = None

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                is_train=True,
                max_samples=self.config.data.get("train_max_samples", -1),
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                is_train=False,
                max_samples=self.config.data.get("val_max_samples", -1),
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

    @staticmethod
    def _truncate_for_console(text: Any, max_chars: int) -> str:
        text = "" if text is None else str(text)
        if len(text) <= max_chars:
            return text
        if max_chars <= 0:
            return f"... [truncated {len(text)} chars]"
        head_chars = (max_chars + 1) // 2
        tail_chars = max_chars // 2
        omitted_chars = len(text) - head_chars - tail_chars
        marker = f"\n... [truncated middle {omitted_chars} chars] ...\n"
        tail = text[-tail_chars:] if tail_chars > 0 else ""
        return text[:head_chars] + marker + tail

    @staticmethod
    def _non_tensor_value(batch: DataProto, key: str, index: int, default: Any = None) -> Any:
        if key not in batch.non_tensor_batch:
            return default
        values = batch.non_tensor_batch[key]
        try:
            return values[index]
        except Exception:
            return default

    def _decode_valid_response(self, batch: DataProto, index: int) -> str:
        responses = batch.batch["responses"][index]
        valid_length = responses.shape[-1]
        if "attention_mask" in batch.batch and "prompts" in batch.batch:
            prompt_length = batch.batch["prompts"].shape[-1]
            valid_length = int(batch.batch["attention_mask"][index, prompt_length:].sum().item())
        valid_response_ids = responses[:valid_length]
        return self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

    def _decode_valid_response_for_tool_judge(self, batch: DataProto, index: int) -> tuple[str, list[int]]:
        responses = batch.batch["responses"][index]
        valid_length = responses.shape[-1]
        if "attention_mask" in batch.batch and "prompts" in batch.batch:
            prompt_length = batch.batch["prompts"].shape[-1]
            valid_length = int(batch.batch["attention_mask"][index, prompt_length:].sum().item())
        valid_response_ids = responses[:valid_length].detach().cpu().tolist()
        return self.tokenizer.decode(valid_response_ids, skip_special_tokens=False), valid_response_ids

    def _response_token_offsets(self, response_text: str, valid_response_ids: list[int]) -> list[tuple[int, int]]:
        try:
            encoded = self.tokenizer(
                response_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = encoded.get("offset_mapping", [])
            if offsets:
                return [(int(start), int(end)) for start, end in offsets[: len(valid_response_ids)]]
        except Exception:
            pass

        offsets = []
        cursor = 0
        for token_id in valid_response_ids:
            piece = self.tokenizer.decode([int(token_id)], skip_special_tokens=False)
            start = cursor
            cursor += len(piece)
            offsets.append((start, cursor))
        return offsets

    @staticmethod
    def _fill_segment_token_scores(
        *,
        score_tensor: torch.Tensor,
        mask_tensor: torch.Tensor,
        row_index: int,
        token_offsets: list[tuple[int, int]],
        segment_spans: list[tuple[int, int]],
        segment_scores: list[float],
    ) -> None:
        for segment_index, (span_start, span_end) in enumerate(segment_spans):
            score = float(segment_scores[segment_index]) if segment_index < len(segment_scores) else 0.0
            for token_index, (token_start, token_end) in enumerate(token_offsets):
                if token_end <= span_start or token_start >= span_end or token_end <= token_start:
                    continue
                if token_index >= score_tensor.shape[1]:
                    break
                score_tensor[row_index, token_index] = score
                mask_tensor[row_index, token_index] = 1.0

    def _select_aux_trajectory_indices(
        self, batch: DataProto, sample_count: int, *, seed_offset: int = 0
    ) -> list[int]:
        if sample_count <= 0 or len(batch) == 0:
            return []

        uids = batch.non_tensor_batch.get("uid")
        rng = np.random.default_rng(seed=self.global_steps + seed_offset)
        if uids is None:
            return rng.choice(len(batch), size=min(sample_count, len(batch)), replace=False).tolist()

        uid_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, uid in enumerate(uids):
            uid_to_indices[str(uid)].append(idx)
        selected_uids = rng.choice(
            list(uid_to_indices.keys()),
            size=min(sample_count, len(uid_to_indices)),
            replace=False,
        )
        return [int(rng.choice(uid_to_indices[str(uid)])) for uid in selected_uids]

    def _stringify_for_wandb_table(self, value: Any, max_chars: int) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            text = value
        else:
            try:
                text = json.dumps(value, ensure_ascii=False, default=str, indent=2)
            except Exception:
                text = str(value)
        return self._truncate_for_console(text, max_chars)

    def _format_trace_for_wandb_table(self, trace: Any, max_chars: int) -> str:
        if not trace:
            return ""

        parts = []
        for item in trace:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue

            item_type = item.get("type", "unknown")
            turn = item.get("turn", "?")
            if item_type == "assistant":
                parts.append(f"[assistant turn={turn}]\n{item.get('text', '')}")
            elif item_type == "tool":
                parts.append(f"[tool turn={turn} code]\n{item.get('code', '')}")
                parts.append(f"[tool turn={turn} response]\n{item.get('response', '')}")
                generated_refs = item.get("generated_refs") or []
                if generated_refs:
                    parts.append(f"[generated images] {' '.join(f'[{ref}]' for ref in generated_refs)}")
            else:
                parts.append(f"[{item_type} turn={turn}]\n{self._stringify_for_wandb_table(item, max_chars)}")

        return self._truncate_for_console("\n\n".join(parts), max_chars)

    @staticmethod
    def _format_trace_without_truncation(trace: Any) -> str:
        if not trace:
            return ""

        parts = []
        for item in trace:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue

            item_type = item.get("type", "unknown")
            turn = item.get("turn", "?")
            if item_type == "assistant":
                parts.append(f"[assistant turn={turn}]\n{item.get('text', '')}")
            elif item_type == "tool":
                parts.append(f"[tool turn={turn} code]\n{item.get('code', '')}")
                parts.append(f"[tool turn={turn} response]\n{item.get('response', '')}")
                generated_refs = item.get("generated_refs") or []
                if generated_refs:
                    parts.append(f"[generated images] {' '.join(f'[{ref}]' for ref in generated_refs)}")
            else:
                try:
                    parts.append(f"[{item_type} turn={turn}]\n{json.dumps(item, ensure_ascii=False, default=str)}")
                except Exception:
                    parts.append(f"[{item_type} turn={turn}]\n{item}")

        return "\n\n".join(parts)

    def _tensor_row_sum(self, batch: DataProto, key: str, index: int) -> float | None:
        tensor = batch.batch.get(key)
        if tensor is None:
            return None
        try:
            return float(tensor[index].sum().detach().cpu().item())
        except Exception:
            return None

    def _aux_trajectory_rows(
        self,
        batch: DataProto,
        *,
        split: str,
        sample_count: int = 3,
        max_chars: int = 6000,
        seed_offset: int = 0,
    ) -> list[list[Any]]:
        rows = []
        for sample_no, idx in enumerate(
            self._select_aux_trajectory_indices(batch, sample_count, seed_offset=seed_offset), start=1
        ):
            reward_model = self._non_tensor_value(batch, "reward_model", idx, default={})
            ground_truth = reward_model.get("ground_truth") if isinstance(reward_model, dict) else None
            prompt = self._non_tensor_value(batch, "vlmeval_debug_prompt", idx)
            if not prompt:
                prompt = self._non_tensor_value(batch, "raw_prompt", idx)
            trace = self._non_tensor_value(batch, "vlmeval_trace", idx, default=[])
            response = self._decode_valid_response(batch, idx)

            rows.append(
                [
                    self.global_steps,
                    split,
                    sample_no,
                    idx,
                    self._stringify_for_wandb_table(self._non_tensor_value(batch, "uid", idx), max_chars),
                    self._stringify_for_wandb_table(self._non_tensor_value(batch, "data_source", idx), max_chars),
                    self._stringify_for_wandb_table(ground_truth, max_chars),
                    self._tensor_row_sum(batch, "token_level_scores", idx),
                    self._tensor_row_sum(batch, "token_level_rewards", idx),
                    self._non_tensor_value(batch, "acc", idx),
                    self._stringify_for_wandb_table(self._non_tensor_value(batch, "judge_reason", idx), max_chars),
                    self._non_tensor_value(batch, "__num_turns__", idx),
                    self._non_tensor_value(batch, "__num_tool_calls__", idx),
                    self._stringify_for_wandb_table(prompt, max_chars),
                    self._format_trace_for_wandb_table(trace, max_chars)
                    or self._truncate_for_console(response, max_chars),
                    self._truncate_for_console(response, max_chars),
                    self._stringify_for_wandb_table(
                        self._non_tensor_value(batch, "vlmeval_fallback_answer", idx), max_chars
                    ),
                ]
            )
        return rows

    def _maybe_log_aux_trajectories_to_wandb(self, key: str, rows: list[list[Any]]) -> None:
        if not rows or "wandb" not in self.config.trainer.logger:
            return
        try:
            import wandb

            if wandb.run is None:
                return
            table = wandb.Table(columns=_AUX_TRAJECTORY_COLUMNS, data=rows)
            wandb.log({key: table}, step=self.global_steps)
        except Exception as exc:
            print(f"[aux_trajectory_wandb] failed to log {key}: {exc}", flush=True)

    @staticmethod
    def _parse_bool_value(value: Any, default: bool = False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}

    def _runtime_trace_enabled(self) -> bool:
        configured = self.config.trainer.get("runtime_trace_enable", None)
        if configured is not None:
            return self._parse_bool_value(configured)
        env_value = os.getenv("VERL_RUNTIME_TRACE_ENABLE")
        if env_value is not None:
            return self._parse_bool_value(env_value)
        return bool(self._runtime_trace_root())

    def _runtime_trace_root(self) -> str | None:
        root = self.config.trainer.get("runtime_trace_dir", None) or os.getenv("VERL_RUNTIME_TRACE_DIR")
        if not root:
            return None
        root = str(root)
        if root.strip().lower() in {"0", "false", "none", "null"}:
            return None
        return root

    def _runtime_trace_sample_count(self) -> int:
        value = self.config.trainer.get(
            "runtime_trace_samples_per_step",
            os.getenv("VERL_RUNTIME_TRACE_SAMPLES_PER_STEP", "3"),
        )
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 3

    @staticmethod
    def _safe_path_component(value: Any, default: str = "unknown") -> str:
        text = str(value if value is not None and value != "" else default)
        text = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in text.strip())
        text = text.strip("._")
        return text[:180] or default

    def _select_runtime_trace_uids(self, batch: DataProto, *, seed_offset: int = 0) -> list[str]:
        if not self._runtime_trace_enabled():
            return []
        return self._select_runtime_trace_uids_from_values(
            batch.non_tensor_batch.get("uid"),
            seed_offset=seed_offset,
        )

    def _select_runtime_trace_uids_from_values(self, uids: Any, *, seed_offset: int = 0) -> list[str]:
        sample_count = self._runtime_trace_sample_count()
        if sample_count <= 0 or uids is None:
            return []
        unique_uids = list(dict.fromkeys(str(uid) for uid in np.asarray(uids, dtype=object).reshape(-1)))
        if not unique_uids:
            return []
        rng = np.random.default_rng(seed=self.global_steps + seed_offset)
        selected = rng.choice(unique_uids, size=min(sample_count, len(unique_uids)), replace=False)
        return [str(uid) for uid in selected.tolist()]

    @staticmethod
    def _set_runtime_trace_uids(batch: DataProto, uids: list[str]) -> None:
        if uids:
            batch.meta_info["runtime_trace_uids"] = list(uids)

    @staticmethod
    def _json_default(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if hasattr(value, "size") and hasattr(value, "mode") and hasattr(value, "save"):
            return f"<PIL.Image mode={getattr(value, 'mode', '?')} size={getattr(value, 'size', '?')}>"
        return str(value)

    @staticmethod
    def _outcome_from_acc(acc: Any) -> str:
        try:
            return "correct" if float(acc) > 0.0 else "wrong"
        except (TypeError, ValueError):
            return "unknown"

    def _runtime_sample_identity(self, batch: DataProto, idx: int) -> dict[str, str]:
        extra_info = self._non_tensor_value(batch, "extra_info", idx, default={})
        if not isinstance(extra_info, dict):
            extra_info = {}
        data_source = self._non_tensor_value(batch, "data_source", idx, default="unknown")
        uid = self._non_tensor_value(batch, "uid", idx, default=str(idx))
        dataset_name = extra_info.get("dataset_name") or data_source
        source_id = extra_info.get("source_id") or extra_info.get("id") or extra_info.get("index") or uid
        return {
            "dataset_name": str(dataset_name),
            "source_id": str(source_id),
            "data_source": str(data_source),
            "uid": str(uid),
            "question": str(extra_info.get("question") or extra_info.get("vlmeval_debug_prompt") or ""),
        }

    def _runtime_sample_dir(self, split: str, identity: dict[str, str]) -> str | None:
        root = self._runtime_trace_root()
        if not root:
            return None
        return os.path.join(
            root,
            split,
            str(self.global_steps),
            self._safe_path_component(identity.get("dataset_name")),
            self._safe_path_component(identity.get("source_id")),
        )

    def _save_runtime_image_records(
        self,
        records: Any,
        image_dir: str,
        *,
        prefix: str,
        outcome: str,
        rollout_no: int | None = None,
    ) -> list[str]:
        saved = []
        if not records:
            return saved
        os.makedirs(image_dir, exist_ok=True)
        for record_no, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                continue
            refs = list(record.get("refs") or [])
            images = list(record.get("images") or [])
            turn = record.get("turn", record_no)
            for image_no, image in enumerate(images, start=1):
                ref = refs[image_no - 1] if image_no - 1 < len(refs) else f"img{image_no}"
                rollout_part = f"_rollout{rollout_no:02d}" if rollout_no is not None else ""
                filename = (
                    f"{self._safe_path_component(prefix)}{rollout_part}_{self._safe_path_component(outcome)}"
                    f"_turn{self._safe_path_component(turn)}_{self._safe_path_component(ref)}_{image_no:02d}.png"
                )
                path = os.path.join(image_dir, filename)
                try:
                    image.convert("RGB").save(path, format="PNG")
                except Exception as exc:
                    print(f"[runtime_trace] failed to save image {path}: {exc}", flush=True)
                    continue
                saved.append(os.path.join("images", filename))
        return saved

    def _runtime_policy_rollout_records(
        self,
        batch: DataProto | None,
        uid: str,
        image_dir: str,
        *,
        image_prefix: str,
    ) -> list[dict[str, Any]]:
        if batch is None or "uid" not in batch.non_tensor_batch:
            return []
        indices = [
            idx
            for idx, uid_value in enumerate(np.asarray(batch.non_tensor_batch["uid"], dtype=object).reshape(-1))
            if str(uid_value) == str(uid)
        ]
        rollouts = []
        for rollout_no, idx in enumerate(indices, start=1):
            acc = self._non_tensor_value(batch, "acc", idx)
            outcome = self._outcome_from_acc(acc)
            trace = self._non_tensor_value(batch, "vlmeval_trace", idx, default=None)
            image_files = self._save_runtime_image_records(
                self._non_tensor_value(batch, "vlmeval_generated_images", idx, default=[]),
                image_dir,
                prefix=image_prefix,
                outcome=outcome,
                rollout_no=rollout_no,
            )
            try:
                response = self._decode_valid_response(batch, idx)
            except Exception as exc:
                response = f"<failed to decode response: {type(exc).__name__}: {exc}>"
            rollouts.append(
                {
                    "rollout_no": rollout_no,
                    "idx": idx,
                    "uid": str(uid),
                    "correct": outcome == "correct",
                    "outcome": outcome,
                    "acc": acc,
                    "score": self._tensor_row_sum(batch, "token_level_scores", idx),
                    "reward": self._tensor_row_sum(batch, "token_level_rewards", idx),
                    "num_turns": self._non_tensor_value(batch, "__num_turns__", idx),
                    "num_tool_calls": self._non_tensor_value(batch, "__num_tool_calls__", idx),
                    "trace_available": bool(trace),
                    "trace": trace,
                    "decoded_response": response,
                    "image_files": image_files,
                }
            )
        return rollouts

    def _write_runtime_json(self, sample_dir: str, payload: dict[str, Any]) -> None:
        try:
            os.makedirs(sample_dir, exist_ok=True)
            path = os.path.join(sample_dir, "trajectory.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, default=self._json_default)
        except Exception as exc:
            print(f"[runtime_trace] failed to write {sample_dir}/trajectory.json: {exc}", flush=True)

    def _maybe_save_runtime_rollout_artifacts(
        self,
        batch: DataProto,
        *,
        split: str,
        selected_uids: list[str],
    ) -> None:
        if not selected_uids or not self._runtime_trace_enabled() or "uid" not in batch.non_tensor_batch:
            return
        uid_values = np.asarray(batch.non_tensor_batch["uid"], dtype=object).reshape(-1)
        for uid in selected_uids:
            indices = [idx for idx, uid_value in enumerate(uid_values) if str(uid_value) == str(uid)]
            if not indices:
                continue
            identity = self._runtime_sample_identity(batch, indices[0])
            sample_dir = self._runtime_sample_dir(split, identity)
            if not sample_dir:
                continue
            image_dir = os.path.join(sample_dir, "images")
            rollouts = self._runtime_policy_rollout_records(batch, uid, image_dir, image_prefix="policy")
            reward_model = self._non_tensor_value(batch, "reward_model", indices[0], default={})
            payload = {
                "step": self.global_steps,
                "split": split,
                "uid": str(uid),
                "dataset_name": identity["dataset_name"],
                "source_id": identity["source_id"],
                "data_source": identity["data_source"],
                "question": identity["question"],
                "ground_truth": reward_model.get("ground_truth") if isinstance(reward_model, dict) else None,
                "policy_trajectory": rollouts,
            }
            self._write_runtime_json(sample_dir, payload)

    def _maybe_save_hinted_runtime_artifacts(
        self,
        *,
        hint_requests: list[dict[str, Any]],
        hint_results: dict[str, Any],
        original_batch: DataProto | None,
        hinted_batch: DataProto | None,
        selected_uids: list[str],
    ) -> None:
        if not selected_uids or not self._runtime_trace_enabled():
            return
        request_by_uid = {str(request.get("uid")): request for request in hint_requests}
        for uid in selected_uids:
            result = hint_results.get(str(uid))
            if result is None:
                continue
            sample_batch = hinted_batch if hinted_batch is not None else original_batch
            first_idx = None
            if sample_batch is not None and "uid" in sample_batch.non_tensor_batch:
                for idx, uid_value in enumerate(np.asarray(sample_batch.non_tensor_batch["uid"], dtype=object).reshape(-1)):
                    if str(uid_value) == str(uid):
                        first_idx = idx
                        break
            if first_idx is None:
                continue
            identity = self._runtime_sample_identity(sample_batch, first_idx)
            sample_dir = self._runtime_sample_dir("hinted_rollout", identity)
            if not sample_dir:
                continue
            image_dir = os.path.join(sample_dir, "images")
            gemini_outcome = "correct" if bool(getattr(result, "gemini_correct", False)) else "wrong"
            gemini_image_files = self._save_runtime_image_records(
                getattr(result, "gemini_generated_images", []),
                image_dir,
                prefix="gemini",
                outcome=gemini_outcome,
            )
            request = request_by_uid.get(str(uid), {})
            payload = {
                "step": self.global_steps,
                "split": "hinted_rollout",
                "uid": str(uid),
                "dataset_name": identity["dataset_name"],
                "source_id": identity["source_id"],
                "data_source": identity["data_source"],
                "question": request.get("question") or identity["question"],
                "ground_truth": request.get("ground_truth"),
                "gemini": {
                    "correct": bool(getattr(result, "gemini_correct", False)),
                    "outcome": gemini_outcome,
                    "used_code": bool(getattr(result, "gemini_used_code", False)),
                    "score": float(getattr(result, "gemini_score", 0.0) or 0.0),
                    "attempts": int(getattr(result, "attempts", 0) or 0),
                    "trajectory": str(getattr(result, "gemini_trajectory", "") or ""),
                    "image_files": gemini_image_files,
                },
                "hint": str(getattr(result, "hint", "") or ""),
                "subgoals": getattr(result, "subgoals", []),
                "tool_steps": getattr(result, "tool_steps", []),
                "policy_trajectory_before_hint": self._runtime_policy_rollout_records(
                    original_batch,
                    uid,
                    image_dir,
                    image_prefix="policy_before_hint",
                ),
                "policy_trajectory_after_hint": self._runtime_policy_rollout_records(
                    hinted_batch,
                    uid,
                    image_dir,
                    image_prefix="policy_after_hint",
                ),
            }
            self._write_runtime_json(sample_dir, payload)

    @contextmanager
    def _progress_stage(self, desc: str, position_key: str):
        progress_bar = tqdm(
            total=1,
            desc=desc,
            position=_PROGRESS_POSITIONS[position_key],
            leave=False,
            dynamic_ncols=True,
            mininterval=1.0,
        )
        try:
            yield progress_bar
            progress_bar.update(1)
        finally:
            progress_bar.close()

    def _maybe_print_train_rollout_samples(self, batch: DataProto) -> None:
        sample_count = int(self.config.trainer.get("log_train_rollout_samples", 0) or 0)
        if sample_count <= 0 or len(batch) == 0:
            return

        max_chars = int(self.config.trainer.get("log_train_rollout_max_chars", 6000) or 6000)
        uids = batch.non_tensor_batch.get("uid")
        rng = np.random.default_rng(seed=self.global_steps)

        if uids is not None:
            uid_to_indices: dict[str, list[int]] = defaultdict(list)
            for idx, uid in enumerate(uids):
                uid_to_indices[str(uid)].append(idx)
            selected_uids = rng.choice(
                list(uid_to_indices.keys()),
                size=min(sample_count, len(uid_to_indices)),
                replace=False,
            )
            selected_indices = [int(rng.choice(uid_to_indices[str(uid)])) for uid in selected_uids]
        else:
            selected_indices = rng.choice(len(batch), size=min(sample_count, len(batch)), replace=False).tolist()

        print(
            f"\n[train_rollout_samples] step={self.global_steps}, "
            f"showing={len(selected_indices)}/{sample_count}, total_rollouts={len(batch)}"
        )
        for sample_no, idx in enumerate(selected_indices, start=1):
            uid = self._non_tensor_value(batch, "uid", idx, default="<none>")
            data_source = self._non_tensor_value(batch, "data_source", idx, default="<none>")
            reward_model = self._non_tensor_value(batch, "reward_model", idx, default={})
            ground_truth = reward_model.get("ground_truth") if isinstance(reward_model, dict) else None
            prompt = self._non_tensor_value(batch, "vlmeval_debug_prompt", idx)
            trace = self._non_tensor_value(batch, "vlmeval_trace", idx, default=[])
            fallback_answer = self._non_tensor_value(batch, "vlmeval_fallback_answer", idx)

            print(f"\n[train_rollout_sample {sample_no}] idx={idx}, uid={uid}, data_source={data_source}")
            if ground_truth is not None:
                print(f"[ground_truth]\n{self._truncate_for_console(ground_truth, max_chars)}")
            if prompt:
                print(f"[prompt]\n{self._truncate_for_console(prompt, max_chars)}")

            if trace:
                print("[trajectory]")
                for item in trace:
                    if not isinstance(item, dict):
                        print(self._truncate_for_console(item, max_chars))
                        continue
                    item_type = item.get("type", "unknown")
                    turn = item.get("turn", "?")
                    if item_type == "assistant":
                        print(
                            f"[assistant turn={turn}]\n"
                            f"{self._truncate_for_console(item.get('text'), max_chars)}"
                        )
                    elif item_type == "tool":
                        print(f"[tool turn={turn} code]\n{self._truncate_for_console(item.get('code'), max_chars)}")
                        print(
                            f"[tool turn={turn} response]\n"
                            f"{self._truncate_for_console(item.get('response'), max_chars)}"
                        )
                    else:
                        print(f"[{item_type} turn={turn}]\n{self._truncate_for_console(item, max_chars)}")
            else:
                print(f"[response]\n{self._truncate_for_console(self._decode_valid_response(batch, idx), max_chars)}")

            if fallback_answer:
                print(f"[fallback_answer]\n{self._truncate_for_console(fallback_answer, max_chars)}")
        print("[train_rollout_samples_end]\n")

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
        reward_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # pop those keys for generation
        batch_keys_to_pop = []
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_keys
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        # For agent loop, we need reward model keys to compute score.
        gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _compute_reward_colocate(self, batch: DataProto) -> tuple[torch.Tensor, dict[str, Any]] | torch.Tensor:
        """
        compute reward use colocate reward model
        """
        assert self.reward_loop_manager is not None, "RewardLoopManager is None"
        batch_reward = self.reward_loop_manager.compute_rm_score(batch)
        return batch_reward

    def _validate(self, merged: bool = False):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_tool_calls = []
        sample_tool_call_clips = []
        sample_response_len_clips = []
        sample_uids = []
        val_aux_trajectory_rows = []
        val_aux_trajectory_sample_count = int(self.config.trainer.get("log_val_rollout_samples", 3) or 0)
        val_runtime_saved = 0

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
            selected_val_runtime_uids = []
            if val_runtime_saved < self._runtime_trace_sample_count():
                selected_val_runtime_uids = self._select_runtime_trace_uids(test_batch, seed_offset=1009)
                selected_val_runtime_uids = selected_val_runtime_uids[
                    : max(0, self._runtime_trace_sample_count() - val_runtime_saved)
                ]
                val_runtime_saved += len(selected_val_runtime_uids)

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
            val_response_length = self.config.actor_rollout_ref.rollout.get("val_response_length", None)
            if val_response_length is not None:
                test_gen_batch.meta_info["validation_response_length"] = int(val_response_length)
            val_max_tool_calls = self.config.actor_rollout_ref.rollout.multi_turn.get("val_max_tool_calls", None)
            if val_max_tool_calls is not None:
                test_gen_batch.meta_info["validation_max_tool_calls"] = int(val_max_tool_calls)
            self._set_runtime_trace_uids(test_gen_batch, selected_val_runtime_uids)
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = self.config.actor_rollout_ref.rollout.agent.num_workers
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            test_gen_batch_padded.meta_info["rollout_show_progress"] = True
            test_gen_batch_padded.meta_info["rollout_progress_total"] = len(test_gen_batch)
            test_gen_batch_padded.meta_info["rollout_progress_label"] = "Validation Rollout"
            test_gen_batch_padded.meta_info["rollout_progress_position"] = _PROGRESS_POSITIONS["validation_rollout"]
            test_gen_batch_padded.meta_info["rollout_verbose"] = True
            test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            if self.use_rm and "rm_scores" not in test_output_gen_batch_padded.batch.keys():
                # for colocate reward models, we need to sleep rollout model
                # to spare GPU memory for reward model
                self.checkpoint_manager.sleep_replicas()
                batch_reward = self._compute_reward_colocate(test_output_gen_batch_padded)
                test_output_gen_batch_padded = test_output_gen_batch_padded.union(batch_reward)
                # wake up rollout model
                # replace with wake_up method once supported
                self.checkpoint_manager.update_weights(self.global_steps)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # Store original inputs
            input_ids = test_batch.batch["prompts"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            # evaluate using reward_function
            reward_tensor, reward_extra_info = extract_reward(test_batch)
            test_batch.batch["token_level_scores"] = reward_tensor
            if reward_extra_info:
                test_batch.non_tensor_batch.update({key: np.asarray(value) for key, value in reward_extra_info.items()})

            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)
            val_aux_trajectory_rows.extend(
                self._aux_trajectory_rows(
                    test_batch,
                    split="val",
                    sample_count=max(0, val_aux_trajectory_sample_count - len(val_aux_trajectory_rows)),
                    max_chars=int(self.config.trainer.get("log_train_rollout_max_chars", 6000) or 6000),
                    seed_offset=1009,
                )
            )
            self._maybe_save_runtime_rollout_artifacts(
                test_batch,
                split="val_rollout",
                selected_uids=selected_val_runtime_uids,
            )

            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
                if key not in reward_extra_infos_dict:
                    reward_extra_infos_dict[key] = []
                if isinstance(values, np.ndarray):
                    reward_extra_infos_dict[key].extend(values.tolist())
                else:
                    reward_extra_infos_dict[key].extend(values if isinstance(values, list) else [values])

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])
            if "__num_tool_calls__" in test_batch.non_tensor_batch:
                sample_tool_calls.append(test_batch.non_tensor_batch["__num_tool_calls__"])
            if "__tool_call_clipped_without_answer__" in test_batch.non_tensor_batch:
                sample_tool_call_clips.append(test_batch.non_tensor_batch["__tool_call_clipped_without_answer__"])
            if "__response_len_clipped_without_answer__" in test_batch.non_tensor_batch:
                sample_response_len_clips.append(test_batch.non_tensor_batch["__response_len_clipped_without_answer__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)
        self._maybe_log_aux_trajectories_to_wandb(
            "val-aux/trajectories", val_aux_trajectory_rows[:val_aux_trajectory_sample_count]
        )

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

        if merged:
            print("_merge_validation_results validate result will be merged")
            return {
                "data_sources": data_source_lst,
                "sample_uids": sample_uids,
                "sample_turns": sample_turns,
                "sample_tool_calls": sample_tool_calls,
                "sample_tool_call_clips": sample_tool_call_clips,
                "sample_response_len_clips": sample_response_len_clips,
                "reward_extra_infos_dict": reward_extra_infos_dict,
            }
        data_sources = np.concatenate(data_source_lst, axis=0)
        return self._val_metrics_update(
            data_sources,
            sample_uids,
            reward_extra_infos_dict,
            sample_turns,
            sample_tool_calls,
            sample_tool_call_clips,
            sample_response_len_clips,
        )

    def _val_metrics_update(
        self,
        data_sources,
        sample_uids,
        reward_extra_infos_dict,
        sample_turns,
        sample_tool_calls=None,
        sample_tool_call_clips=None,
        sample_response_len_clips=None,
    ):
        metric_dict = {}

        def _add_validation_metrics(data_src2var2metric2val, source_prefix: bool = False):
            for data_source, var2metric2val in data_src2var2metric2val.items():
                source = str(data_source).replace("/", "_")
                source_part = f"/by_dataset/{source}" if source_prefix else ""
                for var_name, metric2val in var2metric2val.items():
                    for metric_name, metric_val in metric2val.items():
                        metric_sec = "val-core" if var_name in {"reward", "acc", "score"} else "val-aux"
                        pfx = f"{metric_sec}{source_part}/{var_name}/{metric_name}"
                        metric_dict[pfx] = metric_val

        all_data_sources = np.array(["all"] * len(sample_uids), dtype=object)
        _add_validation_metrics(
            process_validation_metrics(all_data_sources, sample_uids, reward_extra_infos_dict),
            source_prefix=False,
        )

        data_sources = np.asarray(data_sources, dtype=object).reshape(-1)
        if data_sources.size == len(sample_uids):
            _add_validation_metrics(
                process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict),
                source_prefix=True,
            )

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        if sample_tool_calls and len(sample_tool_calls) > 0:
            sample_tool_calls = np.concatenate(sample_tool_calls)
            metric_dict["val-aux/num_tool_calls/min"] = sample_tool_calls.min()
            metric_dict["val-aux/num_tool_calls/max"] = sample_tool_calls.max()
            metric_dict["val-aux/num_tool_calls/mean"] = sample_tool_calls.mean()

        if sample_tool_call_clips and len(sample_tool_call_clips) > 0:
            metric_dict["val-aux/num_tool_call_clip_ratio"] = _mean_present_values(
                np.concatenate(sample_tool_call_clips)
            )

        if sample_response_len_clips and len(sample_response_len_clips) > 0:
            metric_dict["val-aux/response_len_clip_ratio"] = _mean_present_values(
                np.concatenate(sample_response_len_clips)
            )

        if "is_plain_text_response" in reward_extra_infos_dict:
            have_text_res_ratio = self._group_have_text_res_ratio_from_arrays(
                sample_uids,
                reward_extra_infos_dict["is_plain_text_response"],
            )
            if have_text_res_ratio is not None:
                metric_dict["val-aux/have_text_res_ratio"] = have_text_res_ratio

        if {
            "plain_text_correct",
            "is_plain_text_response",
        }.issubset(reward_extra_infos_dict):
            metric_dict["val-aux/text_acc"] = compute_conditional_accuracy(
                reward_extra_infos_dict["plain_text_correct"],
                reward_extra_infos_dict["is_plain_text_response"],
            )

        if {"code_correct", "is_code_response"}.issubset(reward_extra_infos_dict):
            metric_dict["val-aux/code_acc"] = compute_conditional_accuracy(
                reward_extra_infos_dict["code_correct"],
                reward_extra_infos_dict["is_code_response"],
            )

        return metric_dict

    @staticmethod
    def _group_correctness_ratios(batch: DataProto) -> tuple[float, float] | None:
        if "uid" not in batch.non_tensor_batch:
            return None

        uids = np.asarray(batch.non_tensor_batch["uid"], dtype=object).reshape(-1)
        try:
            acc = RayPPOTrainer._accuracy_values(batch)
        except (TypeError, ValueError):
            return None

        if acc is None or uids.size == 0 or uids.size != acc.size:
            return None

        group_correct: dict[str, bool] = defaultdict(bool)
        group_all_correct: dict[str, bool] = defaultdict(lambda: True)
        for uid, acc_value in zip(uids, acc, strict=True):
            uid = str(uid)
            is_correct = bool(acc_value > 0.0)
            group_correct[uid] = group_correct[uid] or is_correct
            group_all_correct[uid] = group_all_correct[uid] and is_correct

        if not group_correct:
            return None
        return (
            float(np.mean([not correct for correct in group_correct.values()])),
            float(np.mean(list(group_all_correct.values()))),
        )

    @staticmethod
    def _group_all_wrong_ratio(batch: DataProto) -> float | None:
        ratios = RayPPOTrainer._group_correctness_ratios(batch)
        return None if ratios is None else ratios[0]

    @staticmethod
    def _group_have_text_res_ratio_from_arrays(uids: Any, is_plain_text_response: Any) -> float | None:
        uids = np.asarray(uids, dtype=object).reshape(-1)
        try:
            is_plain_text_response = np.asarray(is_plain_text_response, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            return None

        if uids.size == 0 or uids.size != is_plain_text_response.size:
            return None

        group_has_text_response: dict[str, bool] = defaultdict(bool)
        for uid, is_plain_text in zip(uids, is_plain_text_response, strict=True):
            group_has_text_response[str(uid)] = group_has_text_response[str(uid)] or bool(is_plain_text > 0.0)

        if not group_has_text_response:
            return None
        return float(np.mean(list(group_has_text_response.values())))

    @staticmethod
    def _group_have_text_res_ratio(batch: DataProto) -> float | None:
        if "uid" not in batch.non_tensor_batch or "is_plain_text_response" not in batch.non_tensor_batch:
            return None
        return RayPPOTrainer._group_have_text_res_ratio_from_arrays(
            batch.non_tensor_batch["uid"],
            batch.non_tensor_batch["is_plain_text_response"],
        )

    @staticmethod
    def _group_have_code_res_ratio(batch: DataProto) -> float | None:
        if "uid" not in batch.non_tensor_batch:
            return None
        if "is_code_response" in batch.non_tensor_batch:
            code_values = batch.non_tensor_batch["is_code_response"]
        elif "__num_tool_calls__" in batch.non_tensor_batch:
            code_values = batch.non_tensor_batch["__num_tool_calls__"]
        else:
            return None
        return RayPPOTrainer._group_have_text_res_ratio_from_arrays(
            batch.non_tensor_batch["uid"],
            code_values,
        )

    @staticmethod
    def _is_beacon(adv_estimator: Any) -> bool:
        return adv_estimator in (
            AdvantageEstimator.BEACON,
            "beacon",
        )

    def _beacon_hint_mode(self) -> str:
        raw_mode = self.config.algorithm.get("hint_mode", None)
        if raw_mode is None:
            raw_mode = self.config.algorithm.get("beacon_hint_mode", "old")
        mode = str(raw_mode or "old").strip().lower().replace("-", "_")
        if mode in {"old", "legacy"}:
            return "old"
        if mode in {"structured", "v4"}:
            return "structured"
        raise ValueError(f"Unsupported BEACON hint_mode: {raw_mode!r}. Expected 'old' or 'structured'.")

    @classmethod
    def _uses_beacon_flow(cls, adv_estimator: Any) -> bool:
        return cls._is_beacon(adv_estimator)

    def _mixed_group_metric_prefix(self) -> str:
        return "beacon"

    @classmethod
    def _uses_beacon_hinted_rollout(cls, adv_estimator: Any) -> bool:
        return cls._is_beacon(adv_estimator)

    @staticmethod
    def _group_indices_by_uid(batch: DataProto) -> dict[str, np.ndarray]:
        uids = np.asarray(batch.non_tensor_batch.get("uid", []), dtype=object).reshape(-1)
        output: dict[str, list[int]] = defaultdict(list)
        for idx, uid in enumerate(uids):
            output[str(uid)].append(idx)
        return {uid: np.asarray(indices, dtype=np.int64) for uid, indices in output.items()}

    @staticmethod
    def _accuracy_values(batch: DataProto) -> np.ndarray | None:
        for key in ("acc", "accuracy_reward"):
            if key not in batch.non_tensor_batch:
                continue
            try:
                return np.asarray(batch.non_tensor_batch[key], dtype=np.float32).reshape(-1)
            except (TypeError, ValueError):
                return None
        return None

    @classmethod
    def _all_wrong_uids(cls, batch: DataProto) -> set[str]:
        acc = cls._accuracy_values(batch)
        if acc is None or "uid" not in batch.non_tensor_batch:
            return set()
        groups = cls._group_indices_by_uid(batch)
        return {uid for uid, indices in groups.items() if indices.size > 0 and not bool(np.any(acc[indices] > 0.0))}

    @classmethod
    def _all_correct_uids(cls, batch: DataProto) -> set[str]:
        acc = cls._accuracy_values(batch)
        if acc is None or "uid" not in batch.non_tensor_batch:
            return set()
        groups = cls._group_indices_by_uid(batch)
        return {uid for uid, indices in groups.items() if indices.size > 0 and bool(np.all(acc[indices] > 0.0))}

    @staticmethod
    def _plain_text_response_values(batch: DataProto) -> np.ndarray | None:
        if "is_plain_text_response" in batch.non_tensor_batch:
            try:
                return np.asarray(batch.non_tensor_batch["is_plain_text_response"], dtype=np.float32).reshape(-1) >= 0.5
            except (TypeError, ValueError):
                return None
        if "is_code_response" in batch.non_tensor_batch:
            try:
                return ~(np.asarray(batch.non_tensor_batch["is_code_response"], dtype=np.float32).reshape(-1) >= 0.5)
            except (TypeError, ValueError):
                return None
        return None

    @classmethod
    def _no_plain_text_correct_uids(cls, batch: DataProto) -> set[str]:
        acc = cls._accuracy_values(batch)
        is_plain_text_response = cls._plain_text_response_values(batch)
        if acc is None or is_plain_text_response is None or "uid" not in batch.non_tensor_batch:
            return set()
        groups = cls._group_indices_by_uid(batch)
        return {
            uid
            for uid, indices in groups.items()
            if indices.size > 0 and not bool(np.any((acc[indices] > 0.0) & is_plain_text_response[indices]))
        }

    @classmethod
    def _plain_text_correct_uids(cls, batch: DataProto) -> set[str]:
        acc = cls._accuracy_values(batch)
        is_plain_text_response = cls._plain_text_response_values(batch)
        if acc is None or is_plain_text_response is None or "uid" not in batch.non_tensor_batch:
            return set()
        groups = cls._group_indices_by_uid(batch)
        return {
            uid
            for uid, indices in groups.items()
            if indices.size > 0 and bool(np.any((acc[indices] > 0.0) & is_plain_text_response[indices]))
        }

    @classmethod
    def _code_correct_uids(cls, batch: DataProto) -> set[str]:
        acc = cls._accuracy_values(batch)
        is_plain_text_response = cls._plain_text_response_values(batch)
        if acc is None or is_plain_text_response is None or "uid" not in batch.non_tensor_batch:
            return set()
        groups = cls._group_indices_by_uid(batch)
        return {
            uid
            for uid, indices in groups.items()
            if indices.size > 0 and bool(np.any((acc[indices] > 0.0) & (~is_plain_text_response[indices])))
        }

    @classmethod
    def _assign_beacon_labels(cls, batch: DataProto | None, *, hinted: bool = False) -> None:
        if batch is None:
            return
        cls._ensure_non_tensor_key(batch, "beacon_label", "mask")
        cls._ensure_non_tensor_key(batch, "beacon_case", "")
        groups = cls._group_indices_by_uid(batch)
        text_correct_uids = cls._plain_text_correct_uids(batch)
        code_correct_uids = cls._code_correct_uids(batch)
        for uid, indices in groups.items():
            if indices.size == 0:
                continue
            if uid in text_correct_uids:
                batch.non_tensor_batch["beacon_label"][indices] = "text"
                batch.non_tensor_batch["beacon_case"][indices] = (
                    "wo_txt_crct_hinted" if hinted else "w_txt_crct"
                )
            elif uid in code_correct_uids:
                batch.non_tensor_batch["beacon_label"][indices] = "code"
                batch.non_tensor_batch["beacon_case"][indices] = (
                    "wo_txt_crct_hinted" if hinted else "wo_txt_crct_w_code_crct"
                )
            else:
                batch.non_tensor_batch["beacon_label"][indices] = "code"

    @classmethod
    def _mixed_correct_uids(cls, batch: DataProto) -> set[str]:
        acc = cls._accuracy_values(batch)
        if acc is None or "uid" not in batch.non_tensor_batch:
            return set()
        groups = cls._group_indices_by_uid(batch)
        mixed_uids = set()
        for uid, indices in groups.items():
            if indices.size == 0:
                continue
            is_correct = acc[indices] > 0.0
            if bool(np.any(is_correct)) and not bool(np.all(is_correct)):
                mixed_uids.add(uid)
        return mixed_uids

    @staticmethod
    def _format_raw_prompt_for_hint(raw_prompt: Any) -> str:
        if raw_prompt is None:
            return ""
        if isinstance(raw_prompt, list):
            parts = []
            for message in raw_prompt:
                if isinstance(message, dict):
                    role = message.get("role", "unknown")
                    content = message.get("content", "")
                    parts.append(f"[{role}] {content}")
                else:
                    parts.append(str(message))
            return "\n".join(parts)
        return str(raw_prompt)

    @staticmethod
    def _append_beacon_hint_to_raw_prompt(raw_prompt: Any, hint: str) -> list[dict[str, Any]]:
        messages = deepcopy(list(raw_prompt or []))
        hint_text = (
            "Helpful hint for this rollout. Do not reveal or copy a final answer; use this only as a strategy guide.\n"
            f"{hint.strip()}"
        ).strip()
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, list):
                content.append({"type": "text", "text": f"\n\n{hint_text}"})
            elif content:
                message["content"] = f"{content}\n\n{hint_text}".strip()
            else:
                message["content"] = hint_text
            return messages

        messages.append({"role": "user", "content": hint_text})
        return messages

    @staticmethod
    def _ensure_non_tensor_key(batch: DataProto, key: str, default: Any) -> None:
        if key in batch.non_tensor_batch:
            return
        values = np.empty(len(batch), dtype=object)
        values[:] = [default for _ in range(len(batch))]
        batch.non_tensor_batch[key] = values

    def _build_beacon_hint_requests(
        self,
        source_gen_batch: DataProto,
        all_wrong_uids: set[str],
    ) -> list[dict[str, Any]]:
        source_uids = np.asarray(source_gen_batch.non_tensor_batch["uid"], dtype=object).reshape(-1)
        raw_prompts = source_gen_batch.non_tensor_batch.get("raw_prompt")
        raw_images = source_gen_batch.non_tensor_batch.get("_raw_images")
        extra_infos = source_gen_batch.non_tensor_batch.get("extra_info")
        reward_models = source_gen_batch.non_tensor_batch.get("reward_model")
        requests = []
        for idx, uid_value in enumerate(source_uids):
            uid = str(uid_value)
            if uid not in all_wrong_uids:
                continue
            extra_info = extra_infos[idx] if extra_infos is not None else {}
            reward_model = reward_models[idx] if reward_models is not None else {}
            raw_prompt = raw_prompts[idx] if raw_prompts is not None else None
            question = ""
            if isinstance(extra_info, dict):
                question = str(extra_info.get("question") or extra_info.get("vlmeval_debug_prompt") or "")
            if not question:
                question = self._format_raw_prompt_for_hint(raw_prompt)
            ground_truth = ""
            if isinstance(reward_model, dict):
                ground_truth = str(reward_model.get("ground_truth") or "")
            if not ground_truth and isinstance(extra_info, dict):
                ground_truth = str(extra_info.get("answer") or "")
            requests.append(
                {
                    "uid": uid,
                    "question": question,
                    "ground_truth": ground_truth,
                    "raw_images": raw_images[idx] if raw_images is not None else None,
                }
            )
        return requests

    def _log_beacon_hint_samples(
        self,
        hint_requests: list[dict[str, Any]],
        hint_results: dict[str, Any],
        global_steps: int,
        original_batch: DataProto | None = None,
        hinted_batch: DataProto | None = None,
    ) -> None:
        max_chars = int(os.getenv("BEACON_HINTER_LOG_TRAJECTORY_MAX_CHARS", "6000") or 6000)
        request_by_uid = {str(request.get("uid")): request for request in hint_requests}
        rows = []
        for uid, result in hint_results.items():
            trajectory = str(getattr(result, "gemini_trajectory", "") or "")
            if not trajectory:
                continue
            request = request_by_uid.get(str(uid), {})
            question = str(request.get("question") or "")
            ground_truth = str(request.get("ground_truth") or "")
            hint = str(result.hint or "")
            subgoal = getattr(result, "subgoals", [])
            tool_steps = getattr(result, "tool_steps", [])
            rows.append(
                {
                    "uid": str(uid),
                    "question": question,
                    "ground_truth": ground_truth,
                    "hint": hint,
                    "subgoal": self._stringify_for_wandb_table(subgoal, max_chars),
                    "tool_steps": self._stringify_for_wandb_table(tool_steps, max_chars),
                    "trajectory": trajectory,
                    "gemini_used_code": bool(getattr(result, "gemini_used_code", False)),
                    "gemini_correct": bool(getattr(result, "gemini_correct", False)),
                    "success": bool(getattr(result, "success", False)),
                    "gemini_score": float(getattr(result, "gemini_score", 0.0) or 0.0),
                    "judge": str(getattr(result, "judge", "") or ""),
                    "judge_reason": str(getattr(result, "judge_reason", "") or ""),
                    "attempts": int(getattr(result, "attempts", 0) or 0),
                    "error": str(getattr(result, "error", "") or ""),
                }
            )

        if not rows:
            print("[beacon_hinter] no Gemini trajectories to print/upload this step.", flush=True)
            return

        selected_rows = []
        for used_code in (True, False):
            bucket = [row for row in rows if row["gemini_used_code"] == used_code]
            selected_rows.extend(bucket[:3])
        for row in selected_rows:
            row["step"] = int(global_steps)
            row["model_trajectory_before_hint"] = self._format_model_trajectory_group_for_wandb(
                original_batch, row["uid"], max_chars
            )
            row["model_trajectory_after_hint"] = self._format_model_trajectory_group_for_wandb(
                hinted_batch, row["uid"], max_chars
            )

        print(f"[beacon_hinter] showing {len(selected_rows)} Gemini trajectory samples:", flush=True)
        for sample_idx, row in enumerate(selected_rows, start=1):
            mode = "with_code" if row["gemini_used_code"] else "without_code"
            print(
                f"[beacon_hinter][gemini_trajectory {sample_idx}] uid={row['uid']} "
                f"mode={mode}, success={row['success']}, score={row['gemini_score']:.3f}, "
                f"judge={row['judge'] or '<none>'}, attempts={row['attempts']}, "
                f"error={row['error'] or '<none>'}\n"
                f"question:\n{RayPPOTrainer._truncate_for_console(row['question'], max_chars)}\n"
                f"ground_truth:\n{RayPPOTrainer._truncate_for_console(row['ground_truth'], max_chars)}\n"
                f"judge_reason:\n{RayPPOTrainer._truncate_for_console(row['judge_reason'], max_chars)}\n"
                f"hint:\n{RayPPOTrainer._truncate_for_console(row['hint'], max_chars)}\n"
                f"gemini_trajectory:\n{RayPPOTrainer._truncate_for_console(row['trajectory'], max_chars)}",
                flush=True,
            )

        try:
            import wandb

            if wandb.run is not None:
                if not hasattr(self, "_beacon_hint_wandb_sample_rows"):
                    self._beacon_hint_wandb_sample_rows = []
                self._beacon_hint_wandb_sample_rows.extend(dict(row) for row in selected_rows)
                max_history_rows = int(os.getenv("BEACON_HINTER_WANDB_TABLE_MAX_ROWS", "0") or 0)
                if max_history_rows > 0 and len(self._beacon_hint_wandb_sample_rows) > max_history_rows:
                    self._beacon_hint_wandb_sample_rows = self._beacon_hint_wandb_sample_rows[-max_history_rows:]

                columns = [
                    "step",
                    "uid",
                    "gemini_used_code",
                    "gemini_correct",
                    "success",
                    "gemini_score",
                    "judge",
                    "judge_reason",
                    "attempts",
                    "error",
                    "question",
                    "ground_truth",
                    "hint",
                    "subgoal",
                    "tool_steps",
                    "gemini_trajectory",
                    "model_trajectory_before_hint",
                    "model_trajectory_after_hint",
                ]
                table = wandb.Table(columns=columns)
                for row in self._beacon_hint_wandb_sample_rows:
                    table.add_data(
                        row["step"],
                        row["uid"],
                        row["gemini_used_code"],
                        row["gemini_correct"],
                        row["success"],
                        row["gemini_score"],
                        row["judge"],
                        RayPPOTrainer._truncate_for_console(row["judge_reason"], max_chars),
                        row["attempts"],
                        row["error"],
                        RayPPOTrainer._truncate_for_console(row["question"], max_chars),
                        RayPPOTrainer._truncate_for_console(row["ground_truth"], max_chars),
                        RayPPOTrainer._truncate_for_console(row["hint"], max_chars),
                        row["subgoal"],
                        row["tool_steps"],
                        RayPPOTrainer._truncate_for_console(row["trajectory"], max_chars),
                        row["model_trajectory_before_hint"],
                        row["model_trajectory_after_hint"],
                    )
                wandb.log({"hinted_rollout/question_hint_gemini_trajectory_samples": table}, step=global_steps)
        except Exception as exc:
            print(f"[beacon_hinter] failed to upload Gemini trajectory samples to wandb: {exc}", flush=True)

    def _format_model_trajectory_group_for_wandb(
        self,
        batch: DataProto | None,
        uid: str,
        max_chars: int,
    ) -> str:
        if batch is None or "uid" not in batch.non_tensor_batch:
            return ""

        indices = [
            idx
            for idx, uid_value in enumerate(np.asarray(batch.non_tensor_batch["uid"], dtype=object).reshape(-1))
            if str(uid_value) == uid
        ]
        if not indices:
            return ""

        sample_count = int(os.getenv("BEACON_HINTER_WANDB_ROLLOUT_SAMPLE_COUNT", "5") or 5)
        edge_chars = int(os.getenv("BEACON_HINTER_WANDB_ROLLOUT_EDGE_CHARS", "2000") or 2000)
        indexed_indices = list(enumerate(indices, start=1))
        if sample_count > 0 and len(indexed_indices) > sample_count:
            uid_seed = sum(ord(char) for char in str(uid))
            rng = np.random.default_rng(seed=int(self.global_steps) + uid_seed)
            selected_positions = sorted(
                int(position) for position in rng.choice(len(indexed_indices), size=sample_count, replace=False)
            )
            indexed_indices = [indexed_indices[position] for position in selected_positions]

        parts = []
        for sample_no, idx in indexed_indices:
            metadata = [
                f"idx={idx}",
                f"sampled_rollouts={len(indexed_indices)}/{len(indices)}",
                f"acc={self._non_tensor_value(batch, 'acc', idx)}",
                f"num_turns={self._non_tensor_value(batch, '__num_turns__', idx)}",
                f"num_tool_calls={self._non_tensor_value(batch, '__num_tool_calls__', idx)}",
            ]
            trace = self._non_tensor_value(batch, "vlmeval_trace", idx, default=[])
            try:
                response = self._decode_valid_response(batch, idx)
            except Exception as exc:
                response = f"<failed to decode response: {type(exc).__name__}: {exc}>"
            trajectory = self._format_trace_without_truncation(trace) or response
            trajectory = self._truncate_head_tail(trajectory, edge_chars)
            parts.append(f"[rollout {sample_no} {' '.join(metadata)}]\n{trajectory}")

        return "\n\n".join(parts)

    @staticmethod
    def _truncate_head_tail(text: Any, edge_chars: int) -> str:
        text = "" if text is None else str(text)
        if edge_chars <= 0:
            return text
        keep_chars = edge_chars * 2
        if len(text) <= keep_chars:
            return text
        omitted_chars = len(text) - keep_chars
        return text[:edge_chars] + f"\n... [truncated middle {omitted_chars} chars] ...\n" + text[-edge_chars:]

    @staticmethod
    def _print_beacon_hint_driver_start(hint_requests: list[dict[str, Any]]) -> None:
        api_key_present = bool(
            os.getenv("BEACON_HINTER_API_KEY")
            or os.getenv("GEMINI_JUDGE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("NOVITA_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        max_workers = os.getenv("BEACON_HINTER_MAX_WORKERS", str(min(8, len(hint_requests))))
        model = os.getenv("BEACON_HINTER_MODEL", "pa/gemini-3.1-pro-preview")
        base_url = os.getenv(
            "BEACON_HINTER_BASE_URL",
            os.getenv("GEMINI_JUDGE_BASE_URL", "https://api.novita.ai/openai"),
        )
        print(
            "[beacon_hinter][driver] hint generation start: "
            f"requests={len(hint_requests)}, max_workers={max_workers}, model={model}, "
            f"base_url={base_url}, api_key_present={api_key_present}",
            flush=True,
        )
        for idx, request in enumerate(hint_requests[:3]):
            question = str(request.get("question") or "").replace("\n", " ")[:240]
            raw_images = request.get("raw_images")
            print(
                "[beacon_hinter][driver] request_preview "
                f"idx={idx}, uid={request.get('uid')}, ground_truth_present={bool(request.get('ground_truth'))}, "
                f"raw_images_type={type(raw_images).__name__}, question={question!r}",
                flush=True,
            )

    @staticmethod
    def _print_beacon_hint_driver_result(hint_results: dict[str, Any]) -> None:
        errors = Counter(str(getattr(result, "error", "")) for result in hint_results.values() if getattr(result, "error", ""))
        error_preview = "; ".join(f"{error} x{count}" for error, count in errors.most_common(5))
        print(
            "[beacon_hinter][driver] hint result debug: "
            f"results={len(hint_results)}, top_errors={error_preview or '<none>'}",
            flush=True,
        )

    def _build_hinted_rollout_inputs(
        self,
        source_gen_batch: DataProto,
        source_base_batch: DataProto,
        hint_results: dict[str, Any],
    ) -> tuple[DataProto | None, DataProto | None, list[str]]:
        source_uids = np.asarray(source_gen_batch.non_tensor_batch["uid"], dtype=object).reshape(-1)
        source_idx_by_uid = {str(uid): idx for idx, uid in enumerate(source_uids)}
        hinted_uids = [uid for uid, result in hint_results.items() if result.success and uid in source_idx_by_uid]
        if not hinted_uids:
            return None, None, []

        source_indices = [source_idx_by_uid[uid] for uid in hinted_uids]
        hinted_gen_batch = source_gen_batch.select_idxs(np.asarray(source_indices, dtype=np.int64))
        hinted_base_batch = source_base_batch.select_idxs(np.asarray(source_indices, dtype=np.int64))

        raw_prompts = hinted_gen_batch.non_tensor_batch["raw_prompt"].copy()
        raw_prompt_for_training = raw_prompts.copy()
        hints = np.empty(len(hinted_uids), dtype=object)
        subgoals = np.empty(len(hinted_uids), dtype=object)
        tool_steps = np.empty(len(hinted_uids), dtype=object)
        hint_used_code = np.zeros(len(hinted_uids), dtype=np.float32)
        for local_idx, uid in enumerate(hinted_uids):
            result = hint_results[uid]
            raw_prompts[local_idx] = self._append_beacon_hint_to_raw_prompt(raw_prompts[local_idx], result.hint)
            hints[local_idx] = result.hint
            subgoals[local_idx] = result.subgoals
            tool_steps[local_idx] = getattr(result, "tool_steps", [])
            hint_used_code[local_idx] = float(result.used_code)

        hinted_gen_batch.non_tensor_batch["raw_prompt"] = raw_prompts
        hinted_gen_batch.non_tensor_batch["raw_prompt_for_training"] = raw_prompt_for_training
        hinted_gen_batch.non_tensor_batch["beacon_hint"] = hints
        hinted_gen_batch.non_tensor_batch["beacon_hint_subgoals"] = subgoals
        hinted_gen_batch.non_tensor_batch["beacon_hint_tool_steps"] = tool_steps
        hinted_gen_batch.non_tensor_batch["beacon_hint_used_code"] = hint_used_code

        repeat_n = self.config.actor_rollout_ref.rollout.n
        return (
            hinted_gen_batch.repeat(repeat_times=repeat_n, interleave=True),
            hinted_base_batch.repeat(repeat_times=repeat_n, interleave=True),
            hinted_uids,
        )

    def _hinted_rollout_metrics(self, hinted_batch: DataProto, gemini_correct_uids: list[str]) -> dict[str, float]:
        metric_uids = list(dict.fromkeys(str(uid) for uid in gemini_correct_uids))
        metrics: dict[str, float] = {
            "hinted_rollout/gemini_correct_samples": float(len(metric_uids)),
        }
        if not metric_uids:
            return metrics

        hinted_all_wrong_uids = self._all_wrong_uids(hinted_batch)
        metrics["hinted_rollout/group_all_wrong_ratio"] = float(
            sum(uid in hinted_all_wrong_uids for uid in metric_uids) / len(metric_uids)
        )
        hinted_all_correct_uids = self._all_correct_uids(hinted_batch)
        metrics["hinted_rollout/group_all_correct_ratio"] = float(
            sum(uid in hinted_all_correct_uids for uid in metric_uids) / len(metric_uids)
        )
        hinted_have_correct_uids = [uid for uid in metric_uids if uid not in hinted_all_wrong_uids]

        text_response_uids: set[str] = set()
        if "is_plain_text_response" in hinted_batch.non_tensor_batch:
            metric_uid_set = set(metric_uids)
            uids = np.asarray(hinted_batch.non_tensor_batch["uid"], dtype=object).reshape(-1)
            try:
                text_response_flags = np.asarray(
                    hinted_batch.non_tensor_batch["is_plain_text_response"], dtype=np.float32
                ).reshape(-1)
            except (TypeError, ValueError):
                text_response_flags = np.asarray([], dtype=np.float32)
            if uids.size == text_response_flags.size:
                for uid, value in zip(uids, text_response_flags, strict=True):
                    uid = str(uid)
                    if uid in metric_uid_set and float(value) > 0.0:
                        text_response_uids.add(uid)
        metrics["hinted_rollout/have_text_res_ratio"] = (
            float(np.mean([uid in text_response_uids for uid in hinted_have_correct_uids]))
            if hinted_have_correct_uids
            else 0.0
        )

        per_trajectory_tool_calls = []
        tool_calls_by_uid = {uid: 0.0 for uid in metric_uids}
        if "__num_tool_calls__" in hinted_batch.non_tensor_batch:
            uids = np.asarray(hinted_batch.non_tensor_batch["uid"], dtype=object).reshape(-1)
            tool_calls = np.asarray(hinted_batch.non_tensor_batch["__num_tool_calls__"], dtype=np.float32).reshape(-1)
            for uid, value in zip(uids, tool_calls, strict=True):
                uid = str(uid)
                if uid in tool_calls_by_uid:
                    per_trajectory_tool_calls.append(float(value))
                    tool_calls_by_uid[uid] += float(value)

        metrics.update(_mean_max_min_metrics("hinted_rollout/num_tool_calls", per_trajectory_tool_calls))
        metrics["hinted_rollout/group_have_code_ratio"] = float(
            np.mean([tool_calls_by_uid[uid] > 0.0 for uid in metric_uids])
        )
        return metrics

    def _replace_groups_with_hinted(
        self,
        batch: DataProto,
        hinted_batch: DataProto,
        replace_uids: set[str],
    ) -> dict[str, Any]:
        if not replace_uids:
            return {}

        self._ensure_non_tensor_key(batch, "is_hinted_rollout", 0.0)
        self._ensure_non_tensor_key(batch, "beacon_hint", "")
        self._ensure_non_tensor_key(batch, "beacon_hint_subgoals", [])
        self._ensure_non_tensor_key(batch, "beacon_hint_used_code", 0.0)

        batch_groups = self._group_indices_by_uid(batch)
        hinted_groups = self._group_indices_by_uid(hinted_batch)
        required_policy_keys = {
            "policy_prompts",
            "policy_input_ids",
            "policy_attention_mask",
            "policy_position_ids",
        }
        if not required_policy_keys.issubset(set(hinted_batch.batch.keys())):
            return {}
        policy_indices: list[int] = []
        policy_batch_values: dict[str, list[torch.Tensor]] = defaultdict(list)
        policy_mmis: list[Any] = []

        for uid in sorted(replace_uids):
            if uid not in batch_groups or uid not in hinted_groups:
                continue
            dst = batch_groups[uid]
            src = hinted_groups[uid]
            if dst.size != src.size:
                continue
            dst_t = torch.as_tensor(dst, dtype=torch.long)
            src_t = torch.as_tensor(src, dtype=torch.long)
            for key, value in hinted_batch.batch.items():
                if key.startswith("policy_"):
                    continue
                if key in batch.batch:
                    batch.batch[key][dst_t] = value[src_t].to(batch.batch[key].device)
            for key, value in hinted_batch.non_tensor_batch.items():
                if key == "policy_multi_modal_inputs":
                    continue
                if key not in batch.non_tensor_batch:
                    batch.non_tensor_batch[key] = np.empty(len(batch), dtype=object)
                    batch.non_tensor_batch[key][:] = [None for _ in range(len(batch))]
                batch.non_tensor_batch[key][dst] = value[src]

            policy_indices.extend(dst.tolist())
            for src_key, dst_key in (
                ("policy_prompts", "prompts"),
                ("policy_input_ids", "input_ids"),
                ("policy_attention_mask", "attention_mask"),
                ("policy_position_ids", "position_ids"),
            ):
                if src_key in hinted_batch.batch:
                    policy_batch_values[dst_key].append(hinted_batch.batch[src_key][src_t])
            if "policy_multi_modal_inputs" in hinted_batch.non_tensor_batch:
                policy_mmis.extend(hinted_batch.non_tensor_batch["policy_multi_modal_inputs"][src].tolist())

        if not policy_indices:
            return {}
        return {
            "indices": np.asarray(policy_indices, dtype=np.int64),
            "batch": {key: torch.cat(values, dim=0) for key, values in policy_batch_values.items()},
            "multi_modal_inputs": np.asarray(policy_mmis, dtype=object) if policy_mmis else None,
        }

    @staticmethod
    def _debug_tensor_rows(value: Any, mask: Any = None, max_rows: int = 4) -> list[dict[str, Any]]:
        if not isinstance(value, torch.Tensor):
            return []
        tensor = value.detach()
        if tensor.ndim == 0:
            tensor = tensor.reshape(1, 1)
        elif tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        rows = []
        row_count = min(int(tensor.shape[0]), max_rows)
        for row_idx in range(row_count):
            row = tensor[row_idx]
            if isinstance(mask, torch.Tensor) and mask.shape == value.shape and value.ndim >= 2:
                row = row[mask[row_idx].detach().to(dtype=torch.bool)]
            flat = row.detach().reshape(-1).cpu()
            if flat.numel() == 0:
                rows.append({"row": row_idx, "numel": 0, "sum_mod": 0, "head": [], "tail": []})
                continue
            if flat.dtype.is_floating_point:
                flat_for_sum = flat.float()
                sum_mod = float(flat_for_sum.sum().item())
                head = [float(x) for x in flat_for_sum[:8].tolist()]
                tail = [float(x) for x in flat_for_sum[-8:].tolist()]
            else:
                flat_for_sum = flat.to(dtype=torch.int64)
                sum_mod = int((flat_for_sum.sum() % 1_000_000_007).item())
                head = [int(x) for x in flat_for_sum[:8].tolist()]
                tail = [int(x) for x in flat_for_sum[-8:].tolist()]
            rows.append(
                {
                    "row": row_idx,
                    "numel": int(flat.numel()),
                    "sum_mod": sum_mod,
                    "head": head,
                    "tail": tail,
                }
            )
        return rows

    @staticmethod
    def _debug_numeric_stats(values: Any) -> dict[str, float]:
        try:
            arr = np.asarray(values, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            return {}
        if arr.size == 0:
            return {"min": 0.0, "mean": 0.0, "max": 0.0}
        return {"min": float(arr.min()), "mean": float(arr.mean()), "max": float(arr.max())}

    def _debug_batch_fingerprint(self, batch: DataProto | None) -> dict[str, Any]:
        if batch is None:
            return {}
        payload: dict[str, Any] = {
            "batch_size": int(len(batch)),
            "tensor_keys": sorted(str(key) for key in batch.batch.keys()),
            "non_tensor_keys": sorted(str(key) for key in batch.non_tensor_batch.keys()),
        }
        response_mask = batch.batch.get("response_mask", None)
        attention_mask = batch.batch.get("attention_mask", None)
        if isinstance(response_mask, torch.Tensor):
            response_tokens = response_mask.detach().float().sum(dim=-1).cpu()
            payload["response_tokens"] = {
                "min": float(response_tokens.min().item()) if response_tokens.numel() else 0.0,
                "mean": float(response_tokens.mean().item()) if response_tokens.numel() else 0.0,
                "max": float(response_tokens.max().item()) if response_tokens.numel() else 0.0,
            }
        if isinstance(attention_mask, torch.Tensor):
            attention_tokens = attention_mask.detach().float().sum(dim=-1).cpu()
            payload["attention_tokens"] = {
                "min": float(attention_tokens.min().item()) if attention_tokens.numel() else 0.0,
                "mean": float(attention_tokens.mean().item()) if attention_tokens.numel() else 0.0,
                "max": float(attention_tokens.max().item()) if attention_tokens.numel() else 0.0,
            }
        token_fingerprints = {}
        for key in ("prompts", "responses", "input_ids", "attention_mask", "position_ids"):
            if key not in batch.batch:
                continue
            mask = attention_mask if key in ("input_ids", "attention_mask", "position_ids") else None
            token_fingerprints[key] = self._debug_tensor_rows(batch.batch[key], mask=mask)
        if token_fingerprints:
            payload["token_fingerprints"] = token_fingerprints
        non_tensor_samples = {}
        for key in (
            "uid",
            "data_source",
            "beacon_label",
            "beacon_case",
            "is_hinted_rollout",
            "acc",
            "accuracy_reward",
            "format_reward",
            "is_plain_text_response",
            "is_code_response",
        ):
            if key not in batch.non_tensor_batch:
                continue
            values = np.asarray(batch.non_tensor_batch[key], dtype=object).reshape(-1)
            non_tensor_samples[key] = values[:8]
            stats = self._debug_numeric_stats(values)
            if stats:
                non_tensor_samples[f"{key}_stats"] = stats
        if non_tensor_samples:
            payload["non_tensor_samples"] = non_tensor_samples
        return payload

    @staticmethod
    def _debug_policy_overrides_summary(overrides: dict[str, Any] | None) -> dict[str, Any]:
        if not overrides:
            return {"present": False, "indices_count": 0}
        indices = np.asarray(overrides.get("indices", []), dtype=np.int64).reshape(-1)
        batch_values = overrides.get("batch", {}) or {}
        multi_modal_inputs = overrides.get("multi_modal_inputs")
        return {
            "present": True,
            "indices_count": int(indices.size),
            "indices_sample": indices[:16],
            "batch_keys": sorted(str(key) for key in batch_values.keys()),
            "batch_shapes": {
                str(key): list(value.shape) if isinstance(value, torch.Tensor) else repr(type(value))
                for key, value in batch_values.items()
            },
            "multi_modal_inputs_count": int(len(multi_modal_inputs)) if multi_modal_inputs is not None else 0,
        }

    def _write_policy_context_debug(
        self,
        stage: str,
        batch: DataProto | None,
        policy_context_overrides: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            "stage": stage,
            "global_step": int(self.global_steps),
            "batch": self._debug_batch_fingerprint(batch),
            "policy_context_overrides": self._debug_policy_overrides_summary(policy_context_overrides),
        }
        if extra:
            payload.update(extra)
        write_debug_jsonl("policy_context_debug", payload)

    def _apply_policy_context_overrides(self, batch: DataProto, overrides: dict[str, Any] | None) -> None:
        if not overrides:
            return
        indices = np.asarray(overrides.get("indices", []), dtype=np.int64)
        if indices.size == 0:
            return
        for key, value in overrides.get("batch", {}).items():
            if key not in batch.batch:
                continue
            idx = torch.as_tensor(indices, dtype=torch.long, device=batch.batch[key].device)
            batch.batch[key][idx] = value.to(batch.batch[key].device)
        policy_mmis = overrides.get("multi_modal_inputs")
        if policy_mmis is not None and "multi_modal_inputs" in batch.non_tensor_batch:
            multi_modal_inputs = batch.non_tensor_batch["multi_modal_inputs"].copy()
            multi_modal_inputs[indices] = policy_mmis
            batch.non_tensor_batch["multi_modal_inputs"] = multi_modal_inputs

    @staticmethod
    def _policy_context_overrides_for_indices(
        batch: DataProto,
        src_indices: np.ndarray,
        dst_offset: int = 0,
    ) -> dict[str, Any]:
        src_indices = np.asarray(src_indices, dtype=np.int64)
        dst_indices = np.arange(dst_offset, dst_offset + src_indices.size, dtype=np.int64)
        return RayPPOTrainer._policy_context_overrides_for_index_mapping(batch, src_indices, dst_indices)

    @staticmethod
    def _policy_context_overrides_for_index_mapping(
        batch: DataProto,
        src_indices: np.ndarray,
        dst_indices: np.ndarray,
    ) -> dict[str, Any]:
        required_policy_keys = {
            "policy_prompts",
            "policy_input_ids",
            "policy_attention_mask",
            "policy_position_ids",
        }
        if not required_policy_keys.issubset(set(batch.batch.keys())):
            return {}
        src_indices = np.asarray(src_indices, dtype=np.int64)
        dst_indices = np.asarray(dst_indices, dtype=np.int64)
        if src_indices.size == 0:
            return {}
        if src_indices.size != dst_indices.size:
            raise ValueError(
                "policy context override source and destination index sizes must match: "
                f"{src_indices.size=} {dst_indices.size=}."
            )

        src_t = torch.as_tensor(src_indices, dtype=torch.long)
        policy_batch = {}
        for src_key, dst_key in (
            ("policy_prompts", "prompts"),
            ("policy_input_ids", "input_ids"),
            ("policy_attention_mask", "attention_mask"),
            ("policy_position_ids", "position_ids"),
        ):
            policy_batch[dst_key] = batch.batch[src_key][src_t]

        policy_mmis = None
        if "policy_multi_modal_inputs" in batch.non_tensor_batch:
            policy_mmis = batch.non_tensor_batch["policy_multi_modal_inputs"][src_indices].copy()

        return {
            "indices": dst_indices,
            "batch": policy_batch,
            "multi_modal_inputs": policy_mmis,
        }

    @staticmethod
    def _slice_policy_context_overrides_for_indices(
        overrides: dict[str, Any],
        indices: np.ndarray,
    ) -> dict[str, Any]:
        if not overrides:
            return {}
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            return {}

        local_by_abs = {int(abs_idx): local_idx for local_idx, abs_idx in enumerate(indices.tolist())}
        override_indices = np.asarray(overrides.get("indices", []), dtype=np.int64).reshape(-1)
        selected_positions = []
        local_indices = []
        for pos, abs_idx in enumerate(override_indices.tolist()):
            if int(abs_idx) not in local_by_abs:
                continue
            selected_positions.append(pos)
            local_indices.append(local_by_abs[int(abs_idx)])
        if not selected_positions:
            return {}

        pos_t = torch.as_tensor(selected_positions, dtype=torch.long)
        batch_values = {
            key: value[pos_t]
            for key, value in overrides.get("batch", {}).items()
            if value is not None and len(value) >= len(override_indices)
        }
        policy_mmis = overrides.get("multi_modal_inputs")
        if policy_mmis is not None:
            policy_mmis = np.asarray(policy_mmis, dtype=object).reshape(-1)[selected_positions].copy()
        return {
            "indices": np.asarray(local_indices, dtype=np.int64),
            "batch": batch_values,
            "multi_modal_inputs": policy_mmis,
        }

    @staticmethod
    def _drop_policy_context_fields(batch: DataProto) -> None:
        batch_keys = [
            key
            for key in (
                "policy_prompts",
                "policy_input_ids",
                "policy_attention_mask",
                "policy_position_ids",
            )
            if key in batch.batch.keys()
        ]
        non_tensor_keys = [key for key in ("policy_multi_modal_inputs",) if key in batch.non_tensor_batch]
        if batch_keys or non_tensor_keys:
            batch.pop(batch_keys=batch_keys, non_tensor_batch_keys=non_tensor_keys)

    @staticmethod
    def _merge_policy_context_overrides(overrides: list[dict[str, Any]]) -> dict[str, Any]:
        overrides = [override for override in overrides if override and len(override.get("indices", [])) > 0]
        if not overrides:
            return {}

        merged_batch_values: dict[str, list[torch.Tensor]] = defaultdict(list)
        merged_indices = []
        merged_mmis = []
        has_mmis = False
        for override in overrides:
            merged_indices.append(np.asarray(override["indices"], dtype=np.int64))
            for key, value in override.get("batch", {}).items():
                merged_batch_values[key].append(value)
            policy_mmis = override.get("multi_modal_inputs")
            if policy_mmis is not None:
                has_mmis = True
                merged_mmis.extend(np.asarray(policy_mmis, dtype=object).reshape(-1).tolist())

        return {
            "indices": np.concatenate(merged_indices, axis=0),
            "batch": {key: torch.cat(values, dim=0) for key, values in merged_batch_values.items()},
            "multi_modal_inputs": np.asarray(merged_mmis, dtype=object) if has_mmis else None,
        }

    @staticmethod
    def _remap_policy_context_overrides_after_reorder(
        overrides: dict[str, Any],
        reorder_idx: torch.Tensor | None,
    ) -> dict[str, Any]:
        if not overrides or reorder_idx is None:
            return overrides
        indices = np.asarray(overrides.get("indices", []), dtype=np.int64)
        if indices.size == 0:
            return overrides

        old_to_new = np.empty(len(reorder_idx), dtype=np.int64)
        old_to_new[reorder_idx.detach().cpu().numpy()] = np.arange(len(reorder_idx), dtype=np.int64)
        remapped = dict(overrides)
        remapped["indices"] = old_to_new[indices]
        return remapped

    @staticmethod
    def _concat_dataproto_with_non_tensor_defaults(chunks: list[DataProto]) -> DataProto:
        if not chunks:
            raise ValueError("Cannot concatenate an empty list of DataProto chunks.")
        non_tensor_keys = set()
        for chunk in chunks:
            non_tensor_keys.update(chunk.non_tensor_batch.keys())
        for chunk in chunks:
            for key in non_tensor_keys:
                if key in chunk.non_tensor_batch:
                    continue
                values = np.empty(len(chunk), dtype=object)
                values[:] = [None for _ in range(len(chunk))]
                chunk.non_tensor_batch[key] = values
        return DataProto.concat(chunks)

    @staticmethod
    def _refresh_batch_token_meta(batch: DataProto) -> None:
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
        images_seqlens_all = []
        for multi_modal_input in batch.non_tensor_batch.get("multi_modal_inputs", []):
            if not multi_modal_input:
                continue
            if "image_grid_thw" not in multi_modal_input.keys():
                continue
            images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
        batch.meta_info["images_seqlens"] = images_seqlens_all

    @staticmethod
    def _beacon_debug_enabled() -> bool:
        value = os.getenv("BEACON_DEBUG", "1")
        return value.strip().lower() not in ("0", "false", "no", "off")

    @classmethod
    def _beacon_group_summary(cls, batch: DataProto | None) -> dict[str, Any]:
        if batch is None:
            return {"trajectories": 0, "groups": 0}
        groups = cls._group_indices_by_uid(batch)
        acc = cls._accuracy_values(batch)
        summary: dict[str, Any] = {
            "trajectories": len(batch),
            "groups": len(groups),
            "has_acc": acc is not None,
        }
        if acc is None:
            return summary
        all_wrong = 0
        all_correct = 0
        mixed = 0
        for indices in groups.values():
            if indices.size == 0:
                continue
            correct = acc[indices] > 0.0
            if bool(np.all(correct)):
                all_correct += 1
            elif bool(np.any(correct)):
                mixed += 1
            else:
                all_wrong += 1
        summary.update(
            {
                "all_wrong_groups": all_wrong,
                "mixed_groups": mixed,
                "all_correct_groups": all_correct,
            }
        )
        return summary

    def _record_beacon_prefilter_acc(self, batch: DataProto) -> None:
        if not self._uses_beacon_flow(self.config.algorithm.adv_estimator):
            return
        acc = self._accuracy_values(batch)
        if acc is None:
            return
        self._beacon_prefilter_acc_values.append(np.asarray(acc, dtype=np.float32).reshape(-1))
        summary = self._beacon_group_summary(batch)
        self._beacon_prefilter_group_counts.append(
            (
                int(summary.get("all_wrong_groups", 0) or 0),
                int(summary.get("all_correct_groups", 0) or 0),
                int(summary.get("groups", 0) or 0),
            )
        )

    def _beacon_prefilter_acc_metrics(self, *, clear: bool = False) -> dict[str, float]:
        if not self._beacon_prefilter_acc_values:
            return {}
        values = np.concatenate(self._beacon_prefilter_acc_values, axis=0)
        metric_prefix = self._mixed_group_metric_prefix()
        metrics = {"train-core/acc_before_filtering/mean": float(np.mean(values)) if values.size else float("nan")}
        total_all_wrong = sum(counts[0] for counts in self._beacon_prefilter_group_counts)
        total_all_correct = sum(counts[1] for counts in self._beacon_prefilter_group_counts)
        total_groups = sum(counts[2] for counts in self._beacon_prefilter_group_counts)
        metrics[f"{metric_prefix}/all_wrong_ratio_before_filtering"] = (
            float(total_all_wrong / total_groups) if total_groups else float("nan")
        )
        metrics[f"{metric_prefix}/all_correct_ratio_before_filtering"] = (
            float(total_all_correct / total_groups) if total_groups else float("nan")
        )
        if clear:
            self._beacon_prefilter_acc_values = []
            self._beacon_prefilter_group_counts = []
        return metrics

    @staticmethod
    def _beacon_length_summary(batch: DataProto | None) -> dict[str, Any]:
        if batch is None or batch.batch is None or "attention_mask" not in batch.batch:
            return {}

        def _stats(values: Any) -> dict[str, float]:
            arr = np.asarray(values, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                return {"min": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
            return {
                "min": float(np.min(arr)),
                "mean": float(np.mean(arr)),
                "p95": float(np.percentile(arr, 95)),
                "max": float(np.max(arr)),
            }

        attention_mask = batch.batch["attention_mask"]
        total_tokens = attention_mask.view(attention_mask.shape[0], -1).sum(-1).detach().cpu().numpy()
        output: dict[str, Any] = {"total_tokens": _stats(total_tokens)}
        if "response_mask" in batch.batch:
            response_tokens = batch.batch["response_mask"].view(len(batch), -1).sum(-1).detach().cpu().numpy()
            output["response_tokens"] = _stats(response_tokens)
        if "prompts" in batch.batch:
            prompt_width = int(batch.batch["prompts"].shape[-1])
            output["prompt_width"] = prompt_width
        if "responses" in batch.batch:
            output["response_width"] = int(batch.batch["responses"].shape[-1])
        return output

    def _print_beacon_debug(
        self,
        stage: str,
        batch: DataProto | None = None,
        policy_context_overrides: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self._uses_beacon_flow(self.config.algorithm.adv_estimator):
            return
        if not self._beacon_debug_enabled():
            return
        parts: dict[str, Any] = {
            "step": self.global_steps,
            "stage": stage,
        }
        if batch is not None:
            parts.update(self._beacon_group_summary(batch))
            parts.update(self._beacon_length_summary(batch))
            if "is_hinted_rollout" in batch.non_tensor_batch:
                try:
                    hinted = np.asarray(batch.non_tensor_batch["is_hinted_rollout"], dtype=np.float32).reshape(-1)
                    parts["hinted_trajectories"] = int(np.sum(hinted > 0.0))
                except (TypeError, ValueError):
                    parts["hinted_trajectories"] = "unavailable"
        if policy_context_overrides:
            parts["policy_override_indices"] = int(len(policy_context_overrides.get("indices", [])))
            parts["policy_override_keys"] = sorted(policy_context_overrides.get("batch", {}).keys())
        if extra:
            parts.update(extra)
        print(f"[beacon_debug] {parts}", flush=True)

    def _beacon_mixed_group_chunks(
        self,
        batch: DataProto,
        policy_context_overrides: dict[str, Any] | None = None,
        replaced_indices: set[int] | None = None,
    ) -> list[tuple[DataProto, dict[str, Any]]]:
        mixed_uids = self._beacon_mixed_group_uids(batch)
        if not mixed_uids:
            return []

        for key, default in (
            ("is_hinted_rollout", 0.0),
            ("beacon_hint", ""),
            ("beacon_hint_subgoals", []),
            ("beacon_hint_tool_steps", []),
            ("beacon_hint_used_code", 0.0),
        ):
            self._ensure_non_tensor_key(batch, key, default)

        groups = self._group_indices_by_uid(batch)
        uid_order = list(dict.fromkeys(str(uid) for uid in np.asarray(batch.non_tensor_batch["uid"], dtype=object)))
        chunks = []
        replaced_indices = set(replaced_indices or set())
        for uid in uid_order:
            if uid not in mixed_uids or uid not in groups:
                continue
            indices = groups[uid]
            base_src_indices = np.asarray([idx for idx in indices.tolist() if int(idx) not in replaced_indices])
            base_dst_indices = np.asarray(
                [local_idx for local_idx, idx in enumerate(indices.tolist()) if int(idx) not in replaced_indices],
                dtype=np.int64,
            )
            base_policy_overrides = self._policy_context_overrides_for_index_mapping(
                batch,
                base_src_indices,
                base_dst_indices,
            )
            replacement_policy_overrides = self._slice_policy_context_overrides_for_indices(
                policy_context_overrides or {},
                indices,
            )
            policy_overrides = self._merge_policy_context_overrides(
                [base_policy_overrides, replacement_policy_overrides]
            )
            group_batch = batch.select_idxs(indices)
            self._drop_policy_context_fields(group_batch)
            chunks.append((group_batch, policy_overrides))
        return chunks

    def _beacon_mixed_group_uids(self, batch: DataProto) -> set[str]:
        return self._mixed_correct_uids(batch)

    def _should_skip_hinted_rollout_original_fills_buffer(self, batch: DataProto) -> tuple[bool, int, int, int]:
        target_prompt_bsz = int(self.config.data.train_batch_size)
        buffered_groups = len(self._beacon_group_buffer)
        original_mixed_groups = len(self._beacon_mixed_group_uids(batch))
        return (
            buffered_groups + original_mixed_groups >= target_prompt_bsz,
            buffered_groups,
            original_mixed_groups,
            target_prompt_bsz,
        )

    def _beacon_accumulate_batch(
        self,
        batch: DataProto,
        hinted_batch: DataProto | None,
        batch_policy_context_overrides: dict[str, Any] | None = None,
        batch_replaced_indices: set[int] | None = None,
    ) -> tuple[DataProto | None, dict[str, Any], dict[str, float]]:
        target_prompt_bsz = int(self.config.data.train_batch_size)
        original_chunks = self._beacon_mixed_group_chunks(
            batch,
            policy_context_overrides=batch_policy_context_overrides,
            replaced_indices=batch_replaced_indices,
        )
        hinted_chunks = self._beacon_mixed_group_chunks(hinted_batch) if hinted_batch is not None else []
        self._print_beacon_debug(
            "accumulate_input_original",
            batch,
            extra={"new_mixed_groups": len(original_chunks)},
        )
        if hinted_batch is not None:
            self._print_beacon_debug(
                "accumulate_input_hinted",
                hinted_batch,
                extra={"new_mixed_groups": len(hinted_chunks)},
            )

        self._beacon_group_buffer.extend(original_chunks)
        self._beacon_group_buffer.extend(hinted_chunks)
        self._beacon_num_gen_batches += 1

        metric_prefix = self._mixed_group_metric_prefix()
        metrics = {
            f"{metric_prefix}/original_mixed_groups": float(len(original_chunks)),
            f"{metric_prefix}/hinted_mixed_groups": float(len(hinted_chunks)),
            f"{metric_prefix}/buffer_groups": float(len(self._beacon_group_buffer)),
            f"{metric_prefix}/gen_batches": float(self._beacon_num_gen_batches),
        }

        if len(self._beacon_group_buffer) < target_prompt_bsz:
            max_num_gen_batches = 0
            filter_groups_cfg = self.config.algorithm.get("filter_groups", None)
            if filter_groups_cfg is not None:
                max_num_gen_batches = int(filter_groups_cfg.get("max_num_gen_batches", 0) or 0)
            print(
                "[beacon] mixed-group buffer not full: "
                f"buffer_groups={len(self._beacon_group_buffer)}, "
                f"target_prompt_bsz={target_prompt_bsz}, "
                f"gen_batches={self._beacon_num_gen_batches}, "
                f"max_num_gen_batches={max_num_gen_batches}. Keep generating...",
                flush=True,
            )
            if max_num_gen_batches > 0 and self._beacon_num_gen_batches >= max_num_gen_batches:
                raise ValueError(
                    "BEACON generated too many batches without enough mixed groups: "
                    f"buffer_groups={len(self._beacon_group_buffer)}, "
                    f"target_prompt_bsz={target_prompt_bsz}, "
                    f"gen_batches={self._beacon_num_gen_batches}, "
                    f"max_num_gen_batches={max_num_gen_batches}."
                )
            return None, {}, metrics

        selected = self._beacon_group_buffer[:target_prompt_bsz]
        discarded_groups = max(len(self._beacon_group_buffer) - target_prompt_bsz, 0)
        self._beacon_group_buffer = []
        selected_batches = [group_batch for group_batch, _ in selected]
        shifted_overrides = []
        offset = 0
        for group_batch, policy_overrides in selected:
            if policy_overrides:
                shifted = dict(policy_overrides)
                shifted["indices"] = np.asarray(policy_overrides["indices"], dtype=np.int64) + offset
                shifted_overrides.append(shifted)
            offset += len(group_batch)

        train_batch = self._concat_dataproto_with_non_tensor_defaults(selected_batches)
        policy_context_overrides = self._merge_policy_context_overrides(shifted_overrides)
        metrics[f"{metric_prefix}/selected_groups"] = float(target_prompt_bsz)
        metrics[f"{metric_prefix}/discarded_overflow_groups"] = float(discarded_groups)
        metrics[f"{metric_prefix}/remaining_buffer_groups"] = 0.0
        metrics[f"{metric_prefix}/selected_trajectories"] = float(len(train_batch))
        self._print_beacon_debug(
            "selected_train_batch_before_balance",
            train_batch,
            policy_context_overrides=policy_context_overrides,
            extra={"discarded_overflow_groups": discarded_groups},
        )
        self._beacon_num_gen_batches = 0
        return train_batch, policy_context_overrides, metrics

    def _maybe_resize_beacon_additional_rollout_batch(
        self,
        batch: DataProto,
        metrics: dict[str, Any],
    ) -> DataProto:
        if not self._uses_beacon_flow(self.config.algorithm.adv_estimator):
            return batch
        if self._beacon_num_gen_batches <= 0:
            return batch

        additional_bsz = int(self.config.data.get("buffer_additional_rollout_train_batch_size", 32) or 0)
        if additional_bsz <= 0:
            raise ValueError(
                "data.buffer_additional_rollout_train_batch_size must be positive when using BEACON; "
                f"got {additional_bsz}."
            )

        original_bsz = len(batch)
        if original_bsz <= additional_bsz:
            return batch

        batch = batch.select_idxs(np.arange(additional_bsz, dtype=np.int64))
        self._print_beacon_debug(
            "additional_rollout_batch_resized",
            batch,
            extra={
                "original_prompt_bsz": original_bsz,
                "additional_rollout_train_batch_size": additional_bsz,
                "gen_batches_so_far": self._beacon_num_gen_batches,
            },
        )
        return batch

    def _run_beacon_hinted_rollout(
        self,
        batch: DataProto,
        source_base_batch: DataProto,
        source_gen_batch: DataProto,
        timing_raw: dict[str, Any],
        curr_step_profile: bool,
        target_uids: set[str] | None = None,
    ) -> tuple[DataProto | None, list[str], dict[str, float]]:
        all_wrong_uids = self._all_wrong_uids(batch)
        if target_uids is not None:
            all_wrong_uids = all_wrong_uids.intersection({str(uid) for uid in target_uids})
        if not all_wrong_uids:
            return None, [], {}

        with marked_timer("beacon_hint", timing_raw, color="magenta"):
            if self._beacon_hint_mode() == "structured":
                from custom_examples.Beacon.hint_design.hinter_1 import (
                    generate_hints_for_groups,
                    summarize_hint_generation,
                )
            else:
                from custom_examples.Beacon.hinter import generate_hints_for_groups, summarize_hint_generation

            hint_requests = self._build_beacon_hint_requests(source_gen_batch, all_wrong_uids)
            self._print_beacon_hint_driver_start(hint_requests)
            hint_start = time.monotonic()
            hint_results = generate_hints_for_groups(hint_requests)
            hint_elapsed = time.monotonic() - hint_start
            self._print_beacon_hint_driver_result(hint_results)

        hint_metrics = {
            f"hinted_rollout/{key}": value
            for key, value in summarize_hint_generation(
                total=len(hint_requests),
                results=hint_results,
                elapsed=hint_elapsed,
            ).items()
        }
        hint_metrics["hinted_rollout/gemini_correct_samples"] = 0.0

        hinted_gen_batch, hinted_base_batch, hinted_uids = self._build_hinted_rollout_inputs(
            source_gen_batch,
            source_base_batch,
            hint_results,
        )
        if hinted_gen_batch is None or hinted_base_batch is None:
            self._log_beacon_hint_samples(
                hint_requests,
                hint_results,
                self.global_steps,
                original_batch=batch,
            )
            hint_metrics["hinted_rollout/transform_ratio"] = 0.0
            return None, [], hint_metrics

        selected_hinted_runtime_uids = self._select_runtime_trace_uids_from_values(hinted_uids, seed_offset=2003)
        hinted_rollout_size = len(hinted_gen_batch)
        size_divisor = int(self.config.actor_rollout_ref.rollout.agent.num_workers)
        hinted_gen_batch_padded, hinted_pad_size = pad_dataproto_to_divisor(hinted_gen_batch, size_divisor)
        if hinted_pad_size:
            print(
                "[beacon_hinter] padded hinted rollout batch: "
                f"real_size={hinted_rollout_size}, padded_size={len(hinted_gen_batch_padded)}, "
                f"pad_size={hinted_pad_size}, size_divisor={size_divisor}",
                flush=True,
            )

        hinted_gen_batch_padded.meta_info["global_steps"] = self.global_steps
        hinted_gen_batch_padded.meta_info["rollout_show_progress"] = True
        hinted_gen_batch_padded.meta_info["rollout_progress_total"] = hinted_rollout_size
        hinted_gen_batch_padded.meta_info["rollout_progress_label"] = "Hinted Rollout"
        hinted_gen_batch_padded.meta_info["rollout_progress_position"] = _PROGRESS_POSITIONS["train_baseline_rollout"]
        hinted_gen_batch_padded.meta_info["rollout_verbose"] = False
        hinted_gen_batch_padded.meta_info["rollout_real_total"] = hinted_rollout_size
        hinted_gen_batch_padded.meta_info["rollout_pad_size"] = hinted_pad_size
        self._set_runtime_trace_uids(hinted_gen_batch_padded, selected_hinted_runtime_uids)

        with marked_timer("hinted_gen", timing_raw, color="magenta"):
            if curr_step_profile:
                self.async_rollout_manager.start_profile()
            hinted_output_padded = self.async_rollout_manager.generate_sequences(hinted_gen_batch_padded)
            self.checkpoint_manager.sleep_replicas()
            if curr_step_profile:
                self.async_rollout_manager.stop_profile()
            timing_raw.update(
                {f"hinted_{key}": value for key, value in hinted_output_padded.meta_info.get("timing", {}).items()}
            )
            hinted_output = unpad_dataproto(hinted_output_padded, pad_size=hinted_pad_size)
            hinted_output.meta_info.pop("timing", None)

        hinted_batch = hinted_base_batch.union(hinted_output)
        if "response_mask" not in hinted_batch.batch.keys():
            hinted_batch.batch["response_mask"] = compute_response_mask(hinted_batch)

        if self.use_rm and "rm_scores" not in hinted_batch.batch.keys():
            hinted_reward = self._compute_reward_colocate(hinted_batch)
            hinted_batch = hinted_batch.union(hinted_reward)

        if "rm_scores" in hinted_batch.batch.keys():
            _, hinted_reward_extra_infos_dict = extract_reward(hinted_batch)
            if hinted_reward_extra_infos_dict:
                hinted_batch.non_tensor_batch.update(
                    {k: np.array(v) for k, v in hinted_reward_extra_infos_dict.items()}
                )

        for key, default in (
            ("is_hinted_rollout", 1.0),
            ("beacon_hint", ""),
            ("beacon_hint_subgoals", []),
            ("beacon_hint_tool_steps", []),
            ("beacon_hint_used_code", 0.0),
        ):
            self._ensure_non_tensor_key(hinted_batch, key, default)
        uid_to_hint = {uid: hint_results[uid] for uid in hinted_uids if uid in hint_results}
        for idx, uid_value in enumerate(np.asarray(hinted_batch.non_tensor_batch["uid"], dtype=object).reshape(-1)):
            result = uid_to_hint.get(str(uid_value))
            if result is None:
                continue
            hinted_batch.non_tensor_batch["is_hinted_rollout"][idx] = 1.0
            hinted_batch.non_tensor_batch["beacon_hint"][idx] = result.hint
            hinted_batch.non_tensor_batch["beacon_hint_subgoals"][idx] = result.subgoals
            hinted_batch.non_tensor_batch["beacon_hint_tool_steps"][idx] = getattr(result, "tool_steps", [])
            hinted_batch.non_tensor_batch["beacon_hint_used_code"][idx] = float(result.used_code)

        self._log_beacon_hint_samples(
            hint_requests,
            hint_results,
            self.global_steps,
            original_batch=batch,
            hinted_batch=hinted_batch,
        )
        self._maybe_save_hinted_runtime_artifacts(
            hint_requests=hint_requests,
            hint_results=hint_results,
            original_batch=batch,
            hinted_batch=hinted_batch,
            selected_uids=selected_hinted_runtime_uids,
        )

        metrics = hint_metrics
        metrics.update(self._hinted_rollout_metrics(hinted_batch, hinted_uids))
        hinted_all_wrong_uids = self._all_wrong_uids(hinted_batch)
        hinted_uid_set = set(hinted_uids)
        transformed_uids = [
            uid for uid in all_wrong_uids if uid in hinted_uid_set and uid not in hinted_all_wrong_uids
        ]
        metrics["hinted_rollout/transform_ratio"] = (
            float(len(transformed_uids) / len(all_wrong_uids)) if all_wrong_uids else 0.0
        )
        return hinted_batch, hinted_uids, metrics

    def _maybe_apply_beacon_hinted_rollout(
        self,
        batch: DataProto,
        source_base_batch: DataProto,
        source_gen_batch: DataProto,
        timing_raw: dict[str, Any],
        curr_step_profile: bool,
    ) -> tuple[DataProto, DataProto | None, dict[str, float], dict[str, Any]]:
        if not self._uses_beacon_hinted_rollout(self.config.algorithm.adv_estimator):
            return batch, None, {}, {}

        hinted_batch, _, metrics = self._run_beacon_hinted_rollout(
            batch=batch,
            source_base_batch=source_base_batch,
            source_gen_batch=source_gen_batch,
            timing_raw=timing_raw,
            curr_step_profile=curr_step_profile,
        )
        metrics.setdefault("hinted_rollout/transform_ratio", 0.0)
        if hinted_batch is None:
            return batch, None, metrics, {}

        return batch, hinted_batch, metrics, {}

    def _apply_policy_context_before_old_log_prob(self, policy_context_overrides: dict[str, Any]) -> bool:
        hinted_old_log_prob_prompt = str(self.config.algorithm.get("hinted_old_log_prob_prompt", "hinted")).strip()
        hinted_old_log_prob_prompt = hinted_old_log_prob_prompt.lower().replace("-", "_")
        if hinted_old_log_prob_prompt in ("hinted", "with_hint"):
            return False
        if hinted_old_log_prob_prompt in ("no_hint", "without_hint", "original"):
            return True
        raise ValueError(
            "algorithm.hinted_old_log_prob_prompt must be one of "
            "'hinted', 'with_hint', 'no_hint', 'without_hint', or 'original'; "
            f"got {hinted_old_log_prob_prompt!r}."
        )

    def _compute_train_reward_metrics(self, batch: DataProto) -> dict[str, Any]:
        response_length = batch.batch["response_mask"].sum(-1)
        non_aborted_mask = ~(response_length == 0).bool()
        metric_dict = {}

        reward_specs = {
            "reward": batch.batch.get("token_level_rewards"),
            "score": batch.batch.get("token_level_scores"),
        }
        for metric_name, token_values in reward_specs.items():
            if token_values is None:
                continue
            values = token_values.sum(-1)[non_aborted_mask]
            metric_dict.update(_mean_max_min_metrics(f"train-core/{metric_name}", values))

        if "acc" in batch.non_tensor_batch:
            metric_dict.update(_mean_max_min_metrics("train-core/acc", batch.non_tensor_batch["acc"]))
            metric_dict.update(compute_train_acc_by_dataset_metrics(batch))

        for key in (
            "adaptive_reward",
            "beacon_format_reward",
            "beacon_acc_reward",
            "beacon_score",
        ):
            if key in batch.non_tensor_batch:
                metric_dict.update(_mean_max_min_metrics(f"train-core/{key}", batch.non_tensor_batch[key]))

        if "__num_turns__" in batch.non_tensor_batch:
            metric_dict.update(_mean_max_min_metrics("train-aux/num_turns", batch.non_tensor_batch["__num_turns__"]))

        if "__num_tool_calls__" in batch.non_tensor_batch:
            tool_call_counts = np.asarray(batch.non_tensor_batch["__num_tool_calls__"], dtype=np.float32).reshape(-1)
            tool_call_counts = tool_call_counts[tool_call_counts > 0]
            metric_dict.update(
                _mean_max_min_metrics("train-aux/num_tool_calls", tool_call_counts)
            )

        if "__tool_call_clipped_without_answer__" in batch.non_tensor_batch:
            metric_dict["train-aux/num_tool_call_clip_ratio"] = _mean_present_values(
                batch.non_tensor_batch["__tool_call_clipped_without_answer__"]
            )

        if "__response_len_clipped_without_answer__" in batch.non_tensor_batch:
            metric_dict["train-aux/response_len_clip_ratio"] = _mean_present_values(
                batch.non_tensor_batch["__response_len_clipped_without_answer__"]
            )

        for key in ("code_correct", "plain_text_correct", "is_code_response"):
            if key in batch.non_tensor_batch:
                metric_dict.update(_mean_max_min_metrics(f"train-aux/{key}", batch.non_tensor_batch[key]))

        if {
            "plain_text_correct",
            "is_plain_text_response",
        }.issubset(batch.non_tensor_batch):
            metric_dict["train-aux/text_acc"] = compute_conditional_accuracy(
                batch.non_tensor_batch["plain_text_correct"],
                batch.non_tensor_batch["is_plain_text_response"],
            )

        if {"code_correct", "is_code_response"}.issubset(batch.non_tensor_batch):
            metric_dict["train-aux/code_acc"] = compute_conditional_accuracy(
                batch.non_tensor_batch["code_correct"],
                batch.non_tensor_batch["is_code_response"],
            )

        group_correctness_ratios = self._group_correctness_ratios(batch)
        if group_correctness_ratios is not None:
            group_all_wrong_ratio, group_all_correct_ratio = group_correctness_ratios
            metric_dict["train-aux/group_all_wrong_ratio"] = group_all_wrong_ratio
            metric_dict["train-aux/group_all_correct_ratio"] = group_all_correct_ratio

        have_text_res_ratio = self._group_have_text_res_ratio(batch)
        if have_text_res_ratio is not None:
            metric_dict["train-aux/have_text_res_ratio"] = have_text_res_ratio

        have_code_res_ratio = self._group_have_code_res_ratio(batch)
        if have_code_res_ratio is not None:
            metric_dict["train-aux/have_code_res_ratio"] = have_code_res_ratio

        if self._is_beacon(self.config.algorithm.adv_estimator):
            metric_dict.update(compute_beacon_metrics(batch))

        return metric_dict

    def _merge_validation_results(self, result_a, result_b):
        if result_a is None and result_b is None:
            return {}
        if result_a is None:
            result_a = {
                "data_sources": [],
                "sample_uids": [],
                "sample_turns": [],
                "sample_tool_calls": [],
                "sample_tool_call_clips": [],
                "sample_response_len_clips": [],
                "reward_extra_infos_dict": {},
            }
        if result_b is None:
            result_b = {
                "data_sources": [],
                "sample_uids": [],
                "sample_turns": [],
                "sample_tool_calls": [],
                "sample_tool_call_clips": [],
                "sample_response_len_clips": [],
                "reward_extra_infos_dict": {},
            }

        if not result_a.get("data_sources") and not result_b.get("data_sources"):
            return {}

        data_sources = np.concatenate(result_a["data_sources"] + result_b["data_sources"], axis=0)
        sample_uids = result_a["sample_uids"] + result_b["sample_uids"]
        sample_turns = result_a["sample_turns"] + result_b["sample_turns"]
        sample_tool_calls = result_a.get("sample_tool_calls", []) + result_b.get("sample_tool_calls", [])
        sample_tool_call_clips = result_a.get("sample_tool_call_clips", []) + result_b.get(
            "sample_tool_call_clips", []
        )
        sample_response_len_clips = result_a.get("sample_response_len_clips", []) + result_b.get(
            "sample_response_len_clips", []
        )

        reward_extra_infos_dict = {}
        all_keys = set(result_a["reward_extra_infos_dict"].keys()) | set(result_b["reward_extra_infos_dict"].keys())
        for key in all_keys:
            list_a = result_a["reward_extra_infos_dict"].get(key, [])
            list_b = result_b["reward_extra_infos_dict"].get(key, [])
            reward_extra_infos_dict[key] = list_a + list_b

        return self._val_metrics_update(
            data_sources,
            sample_uids,
            reward_extra_infos_dict,
            sample_turns,
            sample_tool_calls,
            sample_tool_call_clips,
            sample_response_len_clips,
        )

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        if self.hybrid_engine:
            actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[actor_role],
                config=self.config.actor_rollout_ref,
                distillation_config=self.config.get("distillation"),
                role=str(actor_role),
            )
            self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)

            from verl.workers.config import CriticConfig

            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)

            if self.use_legacy_worker_impl == "disable":
                # convert critic_cfg into TrainingWorkerConfig
                from verl.workers.engine_workers import TrainingWorkerConfig

                orig_critic_cfg = critic_cfg
                engine_config: EngineConfig = orig_critic_cfg.engine
                engine_config.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
                engine_config.max_token_len_per_gpu = critic_cfg.ppo_max_token_len_per_gpu

                critic_cfg = TrainingWorkerConfig(
                    model_type="value_model",
                    model_config=orig_critic_cfg.model,
                    engine_config=engine_config,
                    optimizer_config=orig_critic_cfg.optim,
                    checkpoint_config=orig_critic_cfg.checkpoint,
                )

            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy and Role.RefPolicy in self.role_worker_mapping:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.RefPolicy)] = ref_policy_cls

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
            if not class_dict:
                continue
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            if self.use_legacy_worker_impl == "disable":
                self.critic_wg.reset()
                # assign critic loss
                from functools import partial

                from verl.workers.utils.losses import value_loss

                value_loss_ = partial(value_loss, config=orig_critic_cfg)
                self.critic_wg.set_loss_fn(value_loss_)
            else:
                self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            if str(Role.RefPolicy) in all_wg:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                # Model engine: ActorRolloutRefWorker
                assert str(Role.ActorRolloutRef) in all_wg, f"{all_wg.keys()=}"
                self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()

        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        # create reward loop manager
        from verl.experimental.reward_loop import RewardLoopManager

        # initalize reward loop manager
        # reward model (colocate or standalone): get resource_pool
        # no reward model: resource_pool = None
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel) if self.use_rm else None
        self.reward_loop_manager = RewardLoopManager(
            config=self.config,
            rm_resource_pool=resource_pool,
        )

        # create async rollout manager and request scheduler
        # Note: mode is always "async" since sync mode is deprecated
        self.async_rollout_mode = True

        # initialize teacher loop manager
        if self.use_teacher_policy:
            from verl.experimental.teacher_loop import TeacherModelManager

            teacher_resource_pool = self.resource_pool_manager.get_resource_pool(Role.TeacherModel)
            self.teacher_model_manager = TeacherModelManager(
                config=self.config.distillation,
                resource_pool=teacher_resource_pool,
            )
            self.distillation_config: DistillationConfig = omega_conf_to_dataclass(self.config.distillation)
        else:
            self.teacher_model_manager = None
            self.distillation_config = None

        # Support custom AgentLoopManager via config
        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            AgentLoopManager = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            from verl.experimental.agent_loop import AgentLoopManager

        # infrastructure overview: https://verl.readthedocs.io/en/latest/advance/reward_loop.html#architecture-design
        # agent_reward_loop: streaming reward computation with actor rollout
        # two conditions satisfied: (1) no reward model, or (2) reward model with extra resource pool
        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool

        # if enable_agent_reward_loop, we directly pass reward_loop_workers to agent loop manager
        # to stream reward computation with actor rollout
        # To stream teacher computation with actor rollout, we instead pass the full manager so that the
        # teacher loop workers can sleep/wake together with rollout workers
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None
        self.async_rollout_manager = AgentLoopManager.create(
            config=self.config,
            worker_group=self.actor_rollout_wg,
            rollout_resource_pool=actor_rollout_resource_pool,
            reward_loop_worker_handles=reward_loop_worker_handles,
            teacher_model_manager=self.teacher_model_manager,
            tokenizer=self.tokenizer,
        )

        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        # Support custom CheckpointEngineManager via config
        checkpoint_manager_class_fqn = self.config.actor_rollout_ref.rollout.get("checkpoint_manager_class")
        if checkpoint_manager_class_fqn:
            CheckpointEngineManager = load_class_from_fqn(checkpoint_manager_class_fqn, "CheckpointEngineManager")
        else:
            from verl.checkpoint_engine import CheckpointEngineManager
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            trainer=self.actor_rollout_wg,
            replicas=self.async_rollout_manager.rollout_replicas,
        )

        # sleep all replicas to load checkpoint
        self.checkpoint_manager.sleep_replicas()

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
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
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
        if (
            hasattr(self.config.actor_rollout_ref.actor.checkpoint, "async_save")
            and self.config.actor_rollout_ref.actor.checkpoint.async_save
        ) or (
            "async_save" in self.config.actor_rollout_ref.actor.checkpoint
            and self.config.actor_rollout_ref.actor.checkpoint["async_save"]
        ):
            print("skip write latest_checkpointed_iteration.txt when async_save is True")
            return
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
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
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
            steps_per_epoch = len(self.train_dataloader)
            at_epoch_boundary = steps_per_epoch > 0 and self.global_steps % steps_per_epoch == 0
            if at_epoch_boundary:
                print(
                    f"Skipping dataloader state restore: global_steps={self.global_steps} "
                    f"is at an epoch boundary (steps_per_epoch={steps_per_epoch}). "
                    f"The saved state marks the dataloader as exhausted. "
                    f"Next epoch will iterate from scratch."
                )
            else:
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

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()

    def _get_dp_size(self, worker_group, role: str) -> int:
        """Get data parallel size from worker group dispatch info.

        This method retrieves the data parallel size by querying the dispatch info
        for the specified role. The dispatch info is cached for subsequent calls.

        Args:
            worker_group: The worker group to query dispatch info from.
            role: The role name (e.g., "actor", "critic") to get DP size for.

        Returns:
            The data parallel size (number of DP ranks).
        """
        if role not in worker_group._dispatch_info:
            dp_rank_mapping = worker_group._query_dispatch_info(role)
            worker_group._dispatch_info[role] = dp_rank_mapping
        else:
            dp_rank_mapping = worker_group._dispatch_info[role]
        return max(dp_rank_mapping) + 1

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        """Reorder the data on single controller such that each dp rank gets similar total tokens.

        When use_prefix_grouper is enabled, uses group-level balancing to keep samples with
        the same uid together on the same rank for prefix sharing optimization.
        """
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1)  # (train_batch_size,)
        workload_lst = calculate_workload(global_seqlen_lst)
        # Get dp_size from dispatch info to correctly balance across data parallel ranks
        # Note: world_size may include tensor/pipeline parallel dimensions, but we only want DP
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")

        # Use group-level balancing for PrefixGrouper to keep same-uid samples together
        if getattr(self, "use_prefix_grouper", False) and "uid" in batch.non_tensor_batch:
            from verl.utils.seqlen_balancing import get_group_balanced_partitions

            uid_list = list(batch.non_tensor_batch["uid"])
            seqlen_list = global_seqlen_lst.tolist()

            # Count number of uid groups
            num_groups = len(set(uid_list))

            if num_groups % dp_size != 0:
                raise ValueError(
                    f"PrefixGrouper with balance_batch requires num_uid_groups ({num_groups}) "
                    f"% dp_size ({dp_size}) == 0. "
                    f"This ensures each rank gets equal number of groups. "
                    f"Current batch_size={batch_size}, adjust batch_size to be a multiple of "
                    f"dp_size * rollout.n."
                )

            global_partition_lst = get_group_balanced_partitions(
                seqlen_list=seqlen_list,
                uid_list=uid_list,
                k_partitions=dp_size,
            )

        elif keep_minibatch:
            # Decouple the DP balancing and mini-batching.
            minibatch_size = self.config.actor_rollout_ref.actor.get("ppo_mini_batch_size")
            minibatch_num = len(workload_lst) // minibatch_size
            global_partition_lst = [[] for _ in range(dp_size)]
            for i in range(minibatch_num):
                rearrange_minibatch_lst = get_seqlen_balanced_partitions(
                    workload_lst[i * minibatch_size : (i + 1) * minibatch_size],
                    k_partitions=dp_size,
                    equal_size=True,
                )
                for j, part in enumerate(rearrange_minibatch_lst):
                    global_partition_lst[j].extend([x + minibatch_size * i for x in part])
        else:
            global_partition_lst = get_seqlen_balanced_partitions(workload_lst, k_partitions=dp_size, equal_size=True)
        # Place smaller micro-batches at both ends to reduce the bubbles in pipeline parallel.
        # Skip reordering within partitions for PrefixGrouper to maintain uid grouping
        if not getattr(self, "use_prefix_grouper", False):
            for idx, partition in enumerate(global_partition_lst):
                partition.sort(key=lambda x: (workload_lst[x], x))
                ordered_partition = partition[::2] + partition[1::2][::-1]
                global_partition_lst[idx] = ordered_partition

        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst.tolist(), partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)
        return global_idx

    def _compute_values(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, compute_loss=False)
            output = self.critic_wg.infer_batch(batch_td)
            output = output.get()
            values = tu.get(output, "values")
            values = no_padding_2_padding(values, batch_td)
            values = tu.get_tensordict({"values": values.float()})
            values = DataProto.from_tensordict(values)
        else:
            values = self.critic_wg.compute_values(batch)
        return values

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        batch.meta_info["log_prob_show_progress"] = True
        batch.meta_info["log_prob_progress_desc"] = "Ref Compute Log Prob"
        batch.meta_info["log_prob_progress_position"] = _PROGRESS_POSITIONS["ref_log_prob"]
        batch.meta_info["log_prob_progress_rank"] = 0
        if self.use_legacy_worker_impl == "disable":
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            metadata = {"calculate_entropy": False, "compute_loss": False}
            if self.ref_in_actor:
                metadata["no_lora_adapter"] = True
            metadata.update(
                {
                    "micro_batch_progress_show": True,
                    "micro_batch_progress_desc": "Ref Compute Log Prob",
                    "micro_batch_progress_position": _PROGRESS_POSITIONS["ref_log_prob"],
                    "micro_batch_progress_rank": 0,
                }
            )
            tu.assign_non_tensor(batch_td, **metadata)
            if self.ref_in_actor:
                output = self.actor_rollout_wg.compute_log_prob(batch_td)
            else:
                output = self.ref_policy_wg.compute_ref_log_prob(batch_td)
            # gather output
            log_probs = tu.get(output, "log_probs")
            # step 4. No padding to padding
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            ref_log_prob = tu.get_tensordict({"ref_log_prob": log_probs.float()})
            ref_log_prob = DataProto.from_tensordict(ref_log_prob)
        else:
            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)

        return ref_log_prob

    def _compute_old_log_prob(self, batch: DataProto):
        batch.meta_info["log_prob_show_progress"] = True
        batch.meta_info["log_prob_progress_desc"] = "Actor Compute Log Prob"
        batch.meta_info["log_prob_progress_position"] = _PROGRESS_POSITIONS["actor_log_prob"]
        batch.meta_info["log_prob_progress_rank"] = 0
        rollout_config = self.config.actor_rollout_ref.rollout
        print_log_prob_debug(
            "trainer_old_log_prob_input",
            batch,
            extra={
                "use_legacy_worker_impl": self.use_legacy_worker_impl,
                "actor_calculate_entropy": self.config.actor_rollout_ref.actor.calculate_entropy,
                "actor_entropy_coeff": self.config.actor_rollout_ref.actor.entropy_coeff,
                "rollout_log_prob_micro_batch_size_per_gpu": rollout_config.log_prob_micro_batch_size_per_gpu,
                "rollout_log_prob_use_dynamic_bsz": rollout_config.log_prob_use_dynamic_bsz,
                "rollout_log_prob_max_token_len_per_gpu": rollout_config.log_prob_max_token_len_per_gpu,
            },
        )
        old_log_prob_start = time.monotonic()
        if self.use_legacy_worker_impl == "disable":
            # TODO: remove step 1, 2, 4 after we make the whole training tensordict and padding free
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
                self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
            )
            tu.assign_non_tensor(
                batch_td,
                calculate_entropy=calculate_entropy,
                compute_loss=False,
                micro_batch_progress_show=True,
                micro_batch_progress_desc="Actor Compute Log Prob",
                micro_batch_progress_position=_PROGRESS_POSITIONS["actor_log_prob"],
                micro_batch_progress_rank=0,
            )
            output = self.actor_rollout_wg.compute_log_prob(batch_td)
            # gather output
            entropy = tu.get(output, "entropy") if calculate_entropy else None
            log_probs = tu.get(output, "log_probs")
            routed_experts = tu.get(output, "routed_experts")

            old_log_prob_mfu = tu.get(output, "metrics")["mfu"]
            # step 4. No padding to padding
            if calculate_entropy:
                entropy = no_padding_2_padding(entropy, batch_td)
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            tensors = {"old_log_probs": log_probs.float()}
            if calculate_entropy:
                tensors["entropys"] = entropy.float()
            if routed_experts is not None:
                tensors["routed_experts"] = routed_experts
            old_log_prob = tu.get_tensordict(tensors)
            old_log_prob = DataProto.from_tensordict(old_log_prob)
        else:
            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
            old_log_prob_mfu = 0
        print_log_prob_debug(
            "trainer_old_log_prob_returned",
            old_log_prob,
            extra={"elapsed_sec": round(time.monotonic() - old_log_prob_start, 3)},
        )
        return old_log_prob, old_log_prob_mfu

    def _update_actor(self, batch: DataProto) -> DataProto:
        rollout_config = self.config.actor_rollout_ref.rollout
        self._write_policy_context_debug("before_update_actor", batch, None)
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        # TODO: Make "temperature" single source of truth from generation.
        batch.meta_info["temperature"] = rollout_config.temperature
        batch.meta_info["update_policy_show_progress"] = True
        batch.meta_info["update_policy_progress_desc"] = "Update Policy"
        batch.meta_info["update_policy_progress_position"] = _PROGRESS_POSITIONS["update_actor"]
        batch.meta_info["update_policy_progress_rank"] = 0
        # update actor
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to no-padding
            batch_td = left_right_2_no_padding(batch_td)
            calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
                self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
            )
            distillation_use_topk = (
                self.distillation_config.distillation_loss.loss_settings.use_topk
                if is_distillation_enabled(self.config.get("distillation"))
                else False
            )
            ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
            seed = self.config.actor_rollout_ref.actor.data_loader_seed
            shuffle = self.config.actor_rollout_ref.actor.shuffle
            tu.assign_non_tensor(
                batch_td,
                calculate_entropy=calculate_entropy,
                distillation_use_topk=distillation_use_topk,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
                compute_loss=True,
                micro_batch_progress_show=True,
                micro_batch_progress_desc="Update Policy",
                micro_batch_progress_position=_PROGRESS_POSITIONS["update_actor"],
                micro_batch_progress_rank=0,
                debug_global_step=self.global_steps,
            )
            actor_output = self.actor_rollout_wg.update_actor(batch_td)
            actor_output = tu.get(actor_output, "metrics")
            actor_output = rename_dict(actor_output, "actor/")
            # modify key name
            actor_output["perf/mfu/actor"] = actor_output.pop("actor/mfu")
            actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})
        else:
            actor_output = self.actor_rollout_wg.update_actor(batch)

        return actor_output

    def _update_critic(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to no-padding
            batch_td = left_right_2_no_padding(batch_td)
            ppo_mini_batch_size = self.config.critic.ppo_mini_batch_size
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            ppo_epochs = self.config.critic.ppo_epochs
            seed = self.config.critic.data_loader_seed
            shuffle = self.config.critic.shuffle
            tu.assign_non_tensor(
                batch_td,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
            )

            output = self.critic_wg.train_mini_batch(batch_td)
            output = output.get()
            output = tu.get(output, "metrics")
            output = rename_dict(output, "critic/")
            # modify key name
            output["perf/mfu/critic"] = output.pop("critic/mfu")
            critic_output = DataProto.from_single_dict(data={}, meta_info={"metrics": output})
        else:
            critic_output = self.critic_wg.update_critic(batch)
        return critic_output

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

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.skip.get("enable", False):
            rollout_skip = RolloutSkip(self.config, self.async_rollout_manager)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(
            total=self.total_training_steps,
            initial=self.global_steps,
            desc="Training Progress",
            dynamic_ncols=True,
            position=_PROGRESS_POSITIONS["training"],
            leave=True,
            mininterval=1.0,
        )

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
        hinted_transform_ratio_sum = 0.0
        hinted_transform_ratio_count = 0

        def update_step_hinted_transform_ratio(metrics_dict: dict[str, Any]) -> None:
            nonlocal hinted_transform_ratio_sum, hinted_transform_ratio_count
            if "hinted_rollout/transform_ratio" not in metrics_dict:
                return
            try:
                value = float(metrics_dict["hinted_rollout/transform_ratio"])
            except (TypeError, ValueError):
                return
            hinted_transform_ratio_sum += value
            hinted_transform_ratio_count += 1
            metrics_dict["hinted_rollout/transform_ratio"] = (
                hinted_transform_ratio_sum / hinted_transform_ratio_count
            )

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch = self._maybe_resize_beacon_additional_rollout_batch(batch, metrics)
                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )
                selected_train_runtime_uids = self._select_runtime_trace_uids(batch, seed_offset=0)

                gen_batch = self._get_gen_batch(batch)
                source_base_batch = batch
                source_gen_batch = gen_batch

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )
                gen_batch_output.meta_info["rollout_show_progress"] = True
                gen_batch_output.meta_info["rollout_progress_total"] = len(gen_batch_output)
                gen_batch_output.meta_info["rollout_progress_label"] = "Train Rollout"
                gen_batch_output.meta_info["rollout_progress_position"] = _PROGRESS_POSITIONS["train_rollout"]
                gen_batch_output.meta_info["rollout_verbose"] = False
                self._set_runtime_trace_uids(gen_batch_output, selected_train_runtime_uids)

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if curr_step_profile:
                            self.async_rollout_manager.start_profile()
                        gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
                        self.checkpoint_manager.sleep_replicas()
                        if curr_step_profile:
                            self.async_rollout_manager.stop_profile()

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)
                        self._maybe_print_train_rollout_samples(gen_batch_output)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_batch.meta_info["rollout_show_progress"] = True
                            gen_baseline_batch.meta_info["rollout_progress_total"] = len(gen_baseline_batch)
                            gen_baseline_batch.meta_info["rollout_progress_label"] = "Train Baseline Rollout"
                            gen_baseline_batch.meta_info["rollout_progress_position"] = _PROGRESS_POSITIONS[
                                "train_baseline_rollout"
                            ]
                            gen_baseline_batch.meta_info["rollout_verbose"] = False
                            if curr_step_profile:
                                self.async_rollout_manager.start_profile()
                            gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                            self.checkpoint_manager.sleep_replicas()
                            if curr_step_profile:
                                self.async_rollout_manager.stop_profile()
                            batch = batch.union(gen_baseline_output)
                            # compute reward model score on batch
                            rm_scores = None
                            if self.use_rm and "rm_scores" not in batch.batch.keys():
                                batch_reward = self._compute_reward_colocate(batch)
                                batch = batch.union(batch_reward)

                            # Compute or extract reward for REMAX baseline
                            reward_baseline_tensor = batch.batch["rm_scores"].sum(dim=-1)

                            keys_to_pop = set(gen_baseline_output.batch.keys())
                            if rm_scores is not None:
                                keys_to_pop.update(rm_scores.batch.keys())
                            batch.pop(batch_keys=list(keys_to_pop))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del rm_scores, gen_baseline_batch, gen_baseline_output
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            batch_reward = self._compute_reward_colocate(batch)
                            batch = batch.union(batch_reward)

                        # extract reward_tensor and reward_extra_infos_dict for training
                        reward_tensor, reward_extra_infos_dict = extract_reward(batch)
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
                        self._record_beacon_prefilter_acc(batch)
                        self._maybe_save_runtime_rollout_artifacts(
                            batch,
                            split="train_rollout",
                            selected_uids=selected_train_runtime_uids,
                        )

                    policy_context_overrides = {}
                    hinted_batch = None
                    skip_hinted_rollout = False
                    if self._uses_beacon_flow(self.config.algorithm.adv_estimator):
                        (
                            skip_hinted_rollout,
                            buffered_groups,
                            original_mixed_groups,
                            target_prompt_bsz,
                        ) = self._should_skip_hinted_rollout_original_fills_buffer(
                            batch
                        )
                        metrics["beacon/pre_hint_buffer_groups"] = float(buffered_groups)
                        metrics["beacon/pre_hint_original_mixed_groups"] = float(original_mixed_groups)
                        metrics["beacon/hinted_rollout_skipped_original_fills_buffer"] = float(
                            skip_hinted_rollout
                        )
                        if skip_hinted_rollout:
                            self._print_beacon_debug(
                                "skip_hinted_rollout_original_fills_buffer",
                                batch,
                                extra={
                                    "buffer_groups": buffered_groups,
                                    "new_original_mixed_groups": original_mixed_groups,
                                    "target_prompt_bsz": target_prompt_bsz,
                                },
                            )

                    if (
                        self._uses_beacon_hinted_rollout(self.config.algorithm.adv_estimator)
                        and not skip_hinted_rollout
                    ):
                        (
                            batch,
                            hinted_batch,
                            hinted_metrics,
                            policy_context_overrides,
                        ) = self._maybe_apply_beacon_hinted_rollout(
                            batch=batch,
                            source_base_batch=source_base_batch,
                            source_gen_batch=source_gen_batch,
                            timing_raw=timing_raw,
                            curr_step_profile=curr_step_profile,
                        )
                        metrics.update(hinted_metrics)
                        reward_tensor, reward_extra_infos_dict = extract_reward(batch)

                    if self._is_beacon(self.config.algorithm.adv_estimator):
                        self._assign_beacon_labels(batch, hinted=False)
                        self._assign_beacon_labels(hinted_batch, hinted=True)

                    if self._uses_beacon_flow(self.config.algorithm.adv_estimator):
                        (
                            accumulated_batch,
                            policy_context_overrides,
                            beacon_metrics,
                        ) = self._beacon_accumulate_batch(
                            batch,
                            hinted_batch,
                        )
                        metrics.update(beacon_metrics)
                        if accumulated_batch is None:
                            metrics.update(self._beacon_prefilter_acc_metrics())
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
                            update_step_hinted_transform_ratio(metrics)
                            logger.log(data=metrics, step=self.global_steps)
                            continue
                        metrics.update(self._beacon_prefilter_acc_metrics(clear=True))
                        batch = accumulated_batch
                        if self.config.trainer.balance_batch:
                            self._print_beacon_debug(
                                "before_balance_batch",
                                batch,
                                policy_context_overrides=policy_context_overrides,
                            )
                            reorder_idx = self._balance_batch(batch, metrics=metrics)
                            policy_context_overrides = self._remap_policy_context_overrides_after_reorder(
                                policy_context_overrides,
                                reorder_idx,
                            )
                            self._print_beacon_debug(
                                "after_balance_batch",
                                batch,
                                policy_context_overrides=policy_context_overrides,
                            )
                        reward_tensor, reward_extra_infos_dict = extract_reward(batch)

                    self._refresh_batch_token_meta(batch)
                    self._print_beacon_debug(
                        "before_rollout_correction_or_old_log_prob",
                        batch,
                        policy_context_overrides=policy_context_overrides,
                    )
                    self._print_beacon_debug(
                        "before_policy_context_overrides",
                        batch,
                        policy_context_overrides=policy_context_overrides,
                    )
                    self._write_policy_context_debug(
                        "before_policy_context_overrides",
                        batch,
                        policy_context_overrides,
                    )
                    apply_policy_context_before_old_log_prob = self._apply_policy_context_before_old_log_prob(
                        policy_context_overrides
                    )
                    self._write_policy_context_debug(
                        "policy_context_apply_decision",
                        batch,
                        policy_context_overrides,
                        extra={
                            "apply_policy_context_before_old_log_prob": apply_policy_context_before_old_log_prob,
                        },
                    )
                    if apply_policy_context_before_old_log_prob:
                        self._write_policy_context_debug(
                            "before_apply_policy_context_pre_old_log_prob",
                            batch,
                            policy_context_overrides,
                        )
                        self._apply_policy_context_overrides(batch, policy_context_overrides)
                        self._refresh_batch_token_meta(batch)
                        self._print_beacon_debug("after_policy_context_overrides", batch)
                        self._write_policy_context_debug(
                            "after_apply_policy_context_pre_old_log_prob",
                            batch,
                            policy_context_overrides,
                        )

                    # Operating Mode Selection:
                    # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                    # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                    #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if (
                        bypass_recomputing_logprobs
                        and apply_policy_context_before_old_log_prob
                        and policy_context_overrides
                    ):
                        raise ValueError(
                            "algorithm.hinted_old_log_prob_prompt=no_hint is incompatible with "
                            "algorithm.rollout_correction.bypass_mode=True for hinted rollouts, because bypass mode "
                            "uses rollout_log_probs as old_log_probs."
                        )
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

                        apply_bypass_mode(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:  # Recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            self._print_beacon_debug("before_old_log_prob", batch)
                            self._write_policy_context_debug(
                                "before_old_log_prob",
                                batch,
                                policy_context_overrides,
                                extra={
                                    "apply_policy_context_before_old_log_prob": apply_policy_context_before_old_log_prob,
                                },
                            )
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                            self._write_policy_context_debug(
                                "after_old_log_prob",
                                old_log_prob,
                                policy_context_overrides,
                                extra={
                                    "apply_policy_context_before_old_log_prob": apply_policy_context_before_old_log_prob,
                                    "old_log_prob_mfu": old_log_prob_mfu,
                                },
                            )
                            self._print_beacon_debug(
                                "after_old_log_prob",
                                batch,
                                extra={"old_log_prob_keys": sorted(old_log_prob.batch.keys())},
                            )
                            entropy_metric = None
                            if "entropys" in old_log_prob.batch:
                                entropys = old_log_prob.batch["entropys"]
                                response_masks = batch.batch["response_mask"]
                                actor_config = self.config.actor_rollout_ref.actor
                                entropy_agg = agg_loss(
                                    loss_mat=entropys,
                                    loss_mask=response_masks,
                                    loss_agg_mode=actor_config.loss_agg_mode,
                                    loss_scale_factor=actor_config.loss_scale_factor,
                                )
                                entropy_metric = entropy_agg.detach().item()
                                old_log_prob.batch.pop("entropys")
                            old_log_prob_metrics = {
                                "perf/mfu/actor_infer": old_log_prob_mfu,
                            }
                            if entropy_metric is not None:
                                old_log_prob_metrics["actor/entropy"] = entropy_metric
                            metrics.update(old_log_prob_metrics)
                            if "routed_experts" in batch.batch and "routed_experts" in old_log_prob.batch:
                                raise ValueError(
                                    "Detected conflicting router replay configuration: "
                                    "router_replay.mode='R2' and enable_rollout_routing_replay=True "
                                    "cannot be enabled simultaneously. "
                                    "The enable_rollout_routing_replay option is only used in R3 mode; "
                                    "it should not be set when using R2 mode."
                                )
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                metrics.update(calculate_debug_metrics(batch))

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'
                    if not apply_policy_context_before_old_log_prob:
                        self._write_policy_context_debug(
                            "before_apply_policy_context_post_old_log_prob",
                            batch,
                            policy_context_overrides,
                        )
                        self._apply_policy_context_overrides(batch, policy_context_overrides)
                        self._refresh_batch_token_meta(batch)
                        self._print_beacon_debug("after_policy_context_overrides", batch)
                        self._write_policy_context_debug(
                            "after_apply_policy_context_post_old_log_prob",
                            batch,
                            policy_context_overrides,
                        )

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            self._print_beacon_debug("before_ref_log_prob", batch)
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            self._print_beacon_debug(
                                "after_ref_log_prob",
                                batch,
                                extra={"ref_log_prob_keys": sorted(ref_log_prob.batch.keys())},
                            )
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with (
                            self._progress_stage("Compute Values", "values"),
                            marked_timer("values", timing_raw, color="cyan"),
                        ):
                            self._print_beacon_debug("before_compute_values", batch)
                            values = self._compute_values(batch)
                            self._print_beacon_debug(
                                "after_compute_values",
                                batch,
                                extra={"value_keys": sorted(values.batch.keys())},
                            )
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        self._print_beacon_debug("before_advantage", batch)
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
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

                        # Compute rollout correction: IS weights, rejection sampling, and metrics
                        # Only runs in decoupled mode (computes once per batch using stable π_old)
                        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                        if (
                            rollout_corr_config is not None
                            and "rollout_log_probs" in batch.batch
                            and not bypass_recomputing_logprobs  # Only in decoupled mode
                        ):
                            from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                            # Compute IS weights, apply rejection sampling, compute metrics
                            batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                            # IS and off-policy metrics already have rollout_corr/ prefix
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
                        self._print_beacon_debug("after_advantage", batch)

                    # update critic
                    if self.use_critic:
                        with (
                            self._progress_stage("Update Critic", "update_critic"),
                            marked_timer("update_critic", timing_raw, color="pink"),
                        ):
                            self._print_beacon_debug("before_update_critic", batch)
                            critic_output = self._update_critic(batch)
                            self._print_beacon_debug("after_update_critic", batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup > self.global_steps:
                        # Still in critic warmup, only update weights to wake up rollout replicas.
                        self.checkpoint_manager.update_weights(self.global_steps)
                    else:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            self._print_beacon_debug("before_update_actor", batch)
                            actor_output = self._update_actor(batch)
                            self._print_beacon_debug("after_update_actor", batch)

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
                            is_last_step
                            or self.global_steps % self.config.trainer.save_freq == 0
                            or esi_close_to_expiration
                        ):
                            if esi_close_to_expiration:
                                print("Force saving checkpoint: ESI instance expiration approaching.")
                            with (
                                self._progress_stage("Save Checkpoint", "save_checkpoint"),
                                marked_timer("save_checkpoint", timing_raw, color="green"),
                            ):
                                self._save_checkpoint()

                        # update weights from trainer to rollout
                        with (
                            self._progress_stage("Update Rollout Weights", "update_weights"),
                            marked_timer("update_weights", timing_raw, color="red"),
                        ):
                            self.checkpoint_manager.update_weights(self.global_steps)

                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with (
                        self._progress_stage("Validation", "validation"),
                        marked_timer("testing", timing_raw, color="green"),
                    ):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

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
                metrics.update(self._compute_train_reward_metrics(batch))
                self._maybe_log_aux_trajectories_to_wandb(
                    "train-aux/trajectories",
                    self._aux_trajectory_rows(
                        batch,
                        split="train",
                        sample_count=int(self.config.trainer.get("log_train_rollout_samples", 3) or 0),
                        max_chars=int(self.config.trainer.get("log_train_rollout_max_chars", 6000) or 6000),
                    ),
                )
                # GDPO per-component reward metrics
                gdpo_reward_keys = self.config.algorithm.get("gdpo_reward_keys", None)
                if gdpo_reward_keys and self.config.algorithm.adv_estimator in ("gdpo", AdvantageEstimator.GDPO):
                    for key in gdpo_reward_keys:
                        if key in batch.non_tensor_batch:
                            vals = np.asarray(batch.non_tensor_batch[key], dtype=np.float32)
                            metrics[f"gdpo/{key}/mean"] = float(np.mean(vals))
                            metrics[f"gdpo/{key}/std"] = float(np.std(vals))
                            metrics[f"gdpo/{key}/max"] = float(np.max(vals))
                            metrics[f"gdpo/{key}/min"] = float(np.min(vals))
                if self._is_beacon(self.config.algorithm.adv_estimator):
                    for key in ("beacon_format_reward", "adaptive_reward", "beacon_score"):
                        if key in batch.non_tensor_batch:
                            vals = np.asarray(batch.non_tensor_batch[key], dtype=np.float32)
                            metrics[f"beacon/{key}/mean"] = float(np.mean(vals))
                            metrics[f"beacon/{key}/std"] = float(np.std(vals))
                            metrics[f"beacon/{key}/max"] = float(np.max(vals))
                            metrics[f"beacon/{key}/min"] = float(np.min(vals))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # compute variance proxy metrics
                gradient_norm = metrics.get("actor/grad_norm", None)
                metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # TODO: make a canonical logger that supports various backend
                update_step_hinted_transform_ratio(metrics)
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                hinted_transform_ratio_sum = 0.0
                hinted_transform_ratio_count = 0

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
