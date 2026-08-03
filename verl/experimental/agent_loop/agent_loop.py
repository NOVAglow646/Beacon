# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import asyncio
import contextlib
import logging
import os
import random
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Optional
from uuid import uuid4

import hydra
import numpy as np
import ray
import torch
from cachetools import LRUCache
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from pydantic import BaseModel, ConfigDict
from tensordict import TensorDict
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer

from verl.experimental.agent_loop.prometheus_utils import update_prometheus_config
from verl.experimental.agent_loop.utils import resolve_config_path
from verl.experimental.teacher_loop import TeacherModelManager
from verl.protocol import DataProto
from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup
from verl.trainer.distillation import is_distillation_enabled
from verl.utils.chat_template import apply_chat_template, initialize_system_prompt
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.dataset.rl_dataset import RLHFDataset, get_dataset_class
from verl.utils.model import compute_position_id_with_mask
from verl.utils.profiler import simple_timer
from verl.utils.ray_utils import auto_await, get_event_loop
from verl.utils.rollout_trace import (
    RolloutTraceConfig,
    rollout_trace_attr,
    rollout_trace_op,
)
from verl.utils.tokenizer import normalize_token_ids
from verl.workers.config import (
    DistillationConfig,
    DistillationLossConfig,
    HFModelConfig,
    RolloutConfig,
)
from verl.workers.rollout.replica import DiffusionOutput, TokenOutput, get_rollout_replica_class

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_DEBUG_POSITION_IDS_ENABLED = os.getenv("VERL_DEBUG_POSITION_IDS", "0") != "0"
_DEBUG_POSITION_IDS_MAX_LOGS = int(os.getenv("VERL_DEBUG_POSITION_IDS_MAX_LOGS", "6"))
_DEBUG_POSITION_IDS_LOG_COUNT = 0
_DEBUG_AGENT_STAGE_ENABLED = os.getenv("VERL_DEBUG_AGENT_LOOP_STAGE", "0") != "0"
_DEBUG_AGENT_STAGE_MAX_LOGS = int(os.getenv("VERL_DEBUG_AGENT_LOOP_STAGE_MAX_LOGS", "512"))
_DEBUG_AGENT_STAGE_LOG_COUNT = 0
_AGENT_GENERATE_TIMEOUT_SECONDS = float(os.getenv("VERL_AGENT_GENERATE_TIMEOUT", "600"))
_AGENT_ABORT_TIMEOUT_SECONDS = float(os.getenv("VERL_AGENT_ABORT_TIMEOUT", "30"))
_AGENT_TRAJECTORY_TIMEOUT_SECONDS = float(os.getenv("VERL_AGENT_TRAJECTORY_TIMEOUT", "0"))
_AGENT_TRAJECTORY_LOG_INTERVAL_SECONDS = float(os.getenv("VERL_AGENT_TRAJECTORY_LOG_INTERVAL", "0"))
_AGENT_LOOP_MAX_CONCURRENT_TRAJECTORIES = int(os.getenv("VERL_AGENT_LOOP_MAX_CONCURRENT_TRAJECTORIES", "0"))


def _maybe_log_position_ids_debug(stage: str, **payload) -> None:
    global _DEBUG_POSITION_IDS_LOG_COUNT
    if not _DEBUG_POSITION_IDS_ENABLED or _DEBUG_POSITION_IDS_LOG_COUNT >= _DEBUG_POSITION_IDS_MAX_LOGS:
        return
    _DEBUG_POSITION_IDS_LOG_COUNT += 1
    parts = [f"{key}={value}" for key, value in payload.items()]
    print(f"[position_ids_debug][agent_loop][pid={os.getpid()}][{stage}] " + ", ".join(parts), flush=True)


def _maybe_log_agent_stage(stage: str, **payload) -> None:
    global _DEBUG_AGENT_STAGE_LOG_COUNT
    if not _DEBUG_AGENT_STAGE_ENABLED or _DEBUG_AGENT_STAGE_LOG_COUNT >= _DEBUG_AGENT_STAGE_MAX_LOGS:
        return
    _DEBUG_AGENT_STAGE_LOG_COUNT += 1
    parts = [f"{key}={value}" for key, value in payload.items()]
    print(f"[agent_stage_debug][agent_loop][pid={os.getpid()}][{stage}] " + ", ".join(parts), flush=True)


DEFAULT_ROUTING_CACHE_SIZE = 10000


def _apply_default_agent_loop(batch: DataProto, agent_config: Any) -> None:
    force_default = bool(agent_config.get("force_default_agent_loop", False))
    if force_default or "agent_name" not in batch.non_tensor_batch:
        default_agent_loop = agent_config.default_agent_loop
        batch.non_tensor_batch["agent_name"] = np.array([default_agent_loop] * len(batch), dtype=object)


def _format_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type == "text":
                    parts.append(str(item.get("text", "")))
                elif item_type == "image":
                    parts.append("[image]")
                elif item_type == "video":
                    parts.append("[video]")
                else:
                    parts.append(f"[{item_type or 'content'}]")
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(content)


def _format_messages_for_debug(messages: list[dict[str, Any]]) -> str:
    lines = []
    for message in messages:
        role = str(message.get("role", "unknown")).upper()
        content = _format_message_content(message.get("content", ""))
        lines.append(f"[{role}]\n{content}".rstrip())
    return "\n\n".join(lines).strip()


def _format_vlmeval_debug_output(extra_fields: dict[str, Any]) -> str:
    lines = []
    prompt_text = extra_fields.get("vlmeval_debug_prompt")
    if not prompt_text and extra_fields.get("raw_prompt") is not None:
        prompt_text = _format_messages_for_debug(list(extra_fields["raw_prompt"]))
    if prompt_text:
        lines.append("Prompt:")
        lines.append(prompt_text)

    for key, label in (
        ("vlmeval_generation_timeout", "Generation timeout"),
        ("agent_trajectory_timeout", "Trajectory timeout"),
        ("agent_loop_error", "Agent loop error"),
    ):
        value = extra_fields.get(key)
        if value:
            lines.append(f"{label}:")
            lines.append(str(value))

    trace = extra_fields.get("vlmeval_trace") or []
    if trace:
        lines.append("Trace:")
        for item in trace:
            item_type = item.get("type")
            if item_type == "assistant":
                turn = item.get("turn", "?")
                lines.append(f"[assistant turn {turn}]")
                lines.append(str(item.get("text", "")))
            elif item_type == "tool":
                turn = item.get("turn", "?")
                lines.append(f"[tool turn {turn}] code:")
                lines.append(str(item.get("code", "")))
                lines.append(f"[tool turn {turn}] result:")
                lines.append(str(item.get("response", "")))
                generated_refs = item.get("generated_refs") or []
                if generated_refs:
                    lines.append(f"[generated images] {' '.join(f'[{ref}]' for ref in generated_refs)}")
            else:
                lines.append(f"[{item_type}] {item}")

    fallback = extra_fields.get("vlmeval_fallback_answer")
    if fallback:
        lines.append("Fallback answer:")
        lines.append(str(fallback))

    return "\n".join(lines).strip()


@ray.remote
class GlobalRequestLoadBalancer:
    """Global sticky-session + in-flight load balancer shared by all AgentLoopWorkers."""

    def __init__(self, server_actor_ids: list[str], max_cache_size: int = DEFAULT_ROUTING_CACHE_SIZE):
        if not server_actor_ids:
            raise ValueError("server_actor_ids must be non-empty")

        self._inflight_requests: dict[str, int] = {sid: 0 for sid in server_actor_ids}
        self._request_id_to_server: LRUCache = LRUCache(maxsize=max_cache_size)

    def acquire_server(self, request_id: str) -> str:
        """Acquire a server for the given request, reusing the same server for multi-turn conversations."""
        # request-level sticky (multi-turn: same conversation -> same server)
        if request_id in self._request_id_to_server:
            server_id = self._request_id_to_server[request_id]
            self._inflight_requests[server_id] += 1
            return server_id

        # new request: route to least loaded server
        server_id = min(self._inflight_requests, key=self._inflight_requests.get)
        self._request_id_to_server[request_id] = server_id
        self._inflight_requests[server_id] += 1
        return server_id

    def release_server(self, server_id: str) -> None:
        """Release a server after a request completes, decrementing its inflight count."""
        if server_id not in self._inflight_requests:
            raise ValueError(f"Invalid server_id for release: {server_id}")
        if self._inflight_requests[server_id] <= 0:
            raise ValueError(f"Release called with no inflight requests on server {server_id}")
        self._inflight_requests[server_id] -= 1


@ray.remote
class RolloutProgressTracker:
    """Aggregate rollout progress and debug logs across agent loop workers."""

    def __init__(self):
        self._tasks: dict[str, dict[str, Any]] = {}

    def init_task(self, task_id: str, total: int, label: str) -> None:
        self._tasks[task_id] = {
            "total": int(total),
            "completed": 0,
            "label": label,
            "closed": False,
            "messages": [],
        }

    def advance(self, task_id: str, amount: int = 1) -> None:
        task = self._tasks.get(task_id)
        if task is None:
            return
        task["completed"] = min(task["total"], task["completed"] + int(amount))

    def emit(self, task_id: str, message: str) -> None:
        task = self._tasks.get(task_id)
        if task is None:
            return
        task["messages"].append(message)

    def close(self, task_id: str) -> None:
        task = self._tasks.get(task_id)
        if task is None:
            return
        task["closed"] = True

    def snapshot(self, task_id: str) -> Optional[dict[str, Any]]:
        task = self._tasks.get(task_id)
        if task is None:
            return None
        messages = list(task["messages"])
        task["messages"].clear()
        return {
            "total": task["total"],
            "completed": task["completed"],
            "label": task["label"],
            "closed": task["closed"],
            "messages": messages,
        }


def _get_rollout_and_model_config(config: DictConfig) -> tuple[DictConfig, DictConfig]:
    # TODO: backward compatibility, remove this once we switch to new trainer.
    if config.get("actor_rollout_ref"):
        return config.actor_rollout_ref.rollout, config.actor_rollout_ref.model
    else:
        return config.rollout, config.model


class AsyncLLMServerManager:
    """
    A class to manage multiple OpenAI compatible LLM servers. This class provides
    - Load balance: least in-flight requests load balancing via global coordination
    - Sticky session: send multi-turn chat completions to same server for automatic prefix caching
    """

    def __init__(
        self,
        config: DictConfig,
        servers: list[tuple[str, ray.actor.ActorHandle]],
        load_balancer_handle: ray.actor.ActorHandle,
    ):
        """Initialize the AsyncLLMServerManager.

        Args:
            config (DictConfig): whole config for main entrypoint.
            servers (list[tuple[str, ray.actor.ActorHandle]]): (address, handle) pairs for each LLM server.
            load_balancer_handle (ray.actor.ActorHandle): shared global load balancer actor.
        """
        self.config = config
        self._load_balancer = load_balancer_handle
        self._server_id_to_handle: dict[str, ray.actor.ActorHandle] = dict(servers)

    async def _acquire_server(self, request_id: str) -> tuple[str, ray.actor.ActorHandle]:
        server_id = await self._load_balancer.acquire_server.remote(request_id=request_id)
        handle = self._server_id_to_handle.get(server_id)
        if handle is None:
            raise RuntimeError(f"Unknown server_id returned by load balancer: {server_id}")
        return server_id, handle

    def _release_server(self, server_id: str) -> None:
        # Fire-and-forget: release is just a counter decrement, no need to await.
        # Awaiting here risks blocking the finally clause if the LB actor is unresponsive.
        self._load_balancer.release_server.remote(server_id=server_id)

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput | DiffusionOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.

        Returns:
            TokenOutput | DiffusionOutput: token or diffusion output
        """
        server_id, server = await self._acquire_server(request_id)
        generate_request_id = uuid4().hex

        async def _abort_generation_request(*, wait: bool = True) -> None:
            try:
                abort_ref = server.abort_request.remote(generate_request_id)
                if not wait:
                    return
                if _AGENT_ABORT_TIMEOUT_SECONDS > 0:
                    await asyncio.wait_for(abort_ref, timeout=_AGENT_ABORT_TIMEOUT_SECONDS)
                else:
                    await abort_ref
            except AttributeError:
                logger.warning(
                    "Rollout server does not support abort_request; timed out request %s may finish in the background.",
                    generate_request_id,
                )
            except Exception:
                logger.warning("Failed to abort timed out rollout request %s", generate_request_id, exc_info=True)

        try:
            generate_ref = server.generate.remote(
                request_id=generate_request_id,  # use new request_id for each turn
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                **kwargs,
            )
            if _AGENT_GENERATE_TIMEOUT_SECONDS > 0:
                output: TokenOutput | DiffusionOutput = await asyncio.wait_for(
                    generate_ref,
                    timeout=_AGENT_GENERATE_TIMEOUT_SECONDS,
                )
            else:
                output: TokenOutput | DiffusionOutput = await generate_ref
            return output
        except asyncio.TimeoutError as exc:
            await _abort_generation_request()
            raise TimeoutError(
                f"Rollout generation request {generate_request_id} timed out after "
                f"{_AGENT_GENERATE_TIMEOUT_SECONDS:g} seconds."
            ) from exc
        except asyncio.CancelledError:
            await _abort_generation_request(wait=True)
            raise
        finally:
            self._release_server(server_id)


class AgentLoopMetrics(BaseModel):
    """Agent loop performance metrics."""

    generate_sequences: float = 0.0
    tool_calls: float = 0.0
    compute_score: float = 0.0
    num_preempted: int = -1  # -1 means not available


class AgentLoopOutput(BaseModel):
    """Agent loop output."""

    prompt_ids: list[int]
    """Prompt token ids."""
    response_ids: list[int]
    """Response token ids including LLM generated token, tool response token."""
    response_mask: list[int]
    """Response mask, 1 for LLM generated token, 0 for tool response token."""
    response_logprobs: Optional[list[float]] = None
    """Log probabilities for the response tokens."""
    routed_experts: Optional[Any] = None
    """Routed experts for the total tokens."""
    multi_modal_data: Optional[dict[str, Any]] = None
    """Multi-modal data for multi-modal tools."""
    reward_score: Optional[float] = None
    """Reward score for the trajectory."""
    num_turns: int = 0
    """Number of chat turns, including user, assistant, tool."""
    num_tool_calls: int = 0
    """Number of tool calls made by the trajectory."""
    metrics: AgentLoopMetrics
    """Auxiliary performance metrics"""
    extra_fields: dict[str, Any] = {}
    """Extra fields for dynamic addition."""

    def as_dict(self) -> dict[str, Any]:
        """Convert agent loop output to a dictionary."""
        output = self.model_dump(exclude_unset=True)

        output["prompts"] = torch.tensor(output.pop("prompt_ids"), dtype=torch.int64)
        output["responses"] = torch.tensor(output.pop("response_ids"), dtype=torch.int64)
        output["response_mask"] = torch.tensor(output.pop("response_mask"), dtype=torch.int64)

        response_logprobs = output.pop("response_logprobs", None)
        if response_logprobs is not None:
            output["rollout_log_probs"] = torch.tensor(response_logprobs, dtype=torch.float32)

        routed_experts = output.pop("routed_experts", None)
        if routed_experts is not None:
            output["routed_experts"] = torch.tensor(routed_experts, dtype=torch.int64)

        # rm_scores: reward score for each token
        reward_score = output.pop("reward_score", None)
        if reward_score is not None:
            rm_scores = torch.zeros_like(output["response_mask"], dtype=torch.float32)
            rm_scores[-1] = reward_score
            output["rm_scores"] = rm_scores

        teacher_ids, teacher_logprobs = (
            output["extra_fields"].pop("teacher_ids", None),
            output["extra_fields"].pop("teacher_logprobs", None),
        )
        if teacher_ids is not None:
            output["teacher_ids"] = teacher_ids
        if teacher_logprobs is not None:
            output["teacher_logprobs"] = teacher_logprobs
        return output


class AgentLoopPartialOutput(Exception):
    """Raised by an agent loop to return a partial trajectory after interruption."""

    def __init__(self, output: AgentLoopOutput):
        super().__init__(output.extra_fields.get("agent_loop_error", "Agent loop interrupted with partial output."))
        self.output = output


class _InternalAgentLoopOutput(AgentLoopOutput):
    """Internal agent loop output with padded sequences."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt_ids: torch.Tensor
    """Padded prompt token ids."""
    response_ids: torch.Tensor
    """Padded response token ids."""
    input_ids: torch.Tensor
    """Padded input ids(prompt_ids + response_ids)."""
    position_ids: torch.Tensor
    """Padded position ids."""
    response_mask: torch.Tensor
    """Padded response mask."""
    attention_mask: torch.Tensor
    """Padded attention mask."""
    response_logprobs: Optional[torch.Tensor] = None
    """Padded log probabilities for the response tokens."""
    teacher_logprobs: Optional[torch.Tensor] = None
    """Padded log probabilities from teacher model for prompt/response tokens."""
    teacher_ids: Optional[torch.Tensor] = None
    """Padded token ids corresponding to the teacher log probabilities."""
    routed_experts: Optional[torch.Tensor] = None
    """Padded routed experts for the total tokens."""
    multi_modal_inputs: Optional[dict[str, torch.Tensor]] = None
    """Multi-modal inputs for processors (e.g. pixel_values, image_grid_thw, video_grid_thw)."""
    policy_prompt_ids: Optional[torch.Tensor] = None
    """Optional padded prompt token ids for current-policy updates."""
    policy_input_ids: Optional[torch.Tensor] = None
    """Optional padded input ids for current-policy updates."""
    policy_position_ids: Optional[torch.Tensor] = None
    """Optional padded position ids for current-policy updates."""
    policy_attention_mask: Optional[torch.Tensor] = None
    """Optional padded attention mask for current-policy updates."""
    policy_multi_modal_inputs: Optional[dict[str, torch.Tensor]] = None
    """Optional multi-modal inputs for current-policy updates."""
    extra_fields: dict[str, Any] = {}
    """Extra fields for dynamic addition."""


class DictConfigWrap:
    """Wrapper for DictConfig to avoid hydra.utils.instantiate recursive resolve."""

    def __init__(self, config: DictConfig):
        self.config = config


class AgentLoopBase(ABC):
    """An agent loop takes an input message, chat with OpenAI compatible LLM server and interact with various
    environments.

    Args:
        trainer_config (DictConfig): whole config for main entrypoint.
        server_manager (AsyncLLMServerManager): OpenAI compatible LLM server manager.
        tokenizer (AutoTokenizer): Tokenizer for tokenize messages.
        processor (AutoProcessor): Processor for process messages.
        dataset_cls (type[Dataset]): Dataset class for creating dataset, Defaults to RLHFDataset.
        data_config (DictConfigWrap): Dataset config.
    """

    def __init__(
        self,
        trainer_config: DictConfigWrap,
        server_manager: AsyncLLMServerManager,
        tokenizer: AutoTokenizer,
        processor: AutoProcessor,
        dataset_cls: type[RLHFDataset],
        data_config: DictConfigWrap,
        **kwargs,
    ):
        self.config = trainer_config.config
        self.rollout_config, _ = _get_rollout_and_model_config(self.config)
        self.server_manager = server_manager
        self.tokenizer = tokenizer
        self.processor = processor
        self.dataset_cls = dataset_cls
        self.data_config = data_config.config
        self.apply_chat_template_kwargs = self.data_config.get("apply_chat_template_kwargs", {})
        self.system_prompt = initialize_system_prompt(self.tokenizer, **self.apply_chat_template_kwargs)
        self.loop = get_event_loop()

    async def process_vision_info(self, messages: list[dict]) -> dict:
        """Extract images and videos from messages.

        Args:
            messages (list[dict]): Input messages.

        Returns:
            dict: Multi-modal data with keys "images" and "videos".
        """
        multi_modal_data = {}
        if self.processor is not None:
            images, videos = await self.dataset_cls.process_vision_info(
                messages, image_patch_size=self.processor.image_processor.patch_size, config=self.data_config
            )
            if images is not None:
                multi_modal_data["images"] = images
            if videos is not None:
                multi_modal_data["videos"] = videos

        return multi_modal_data

    async def apply_chat_template(
        self,
        messages: list[dict],
        tools: list[dict] = None,
        images: list[Image.Image] = None,
        videos: list[tuple[torch.Tensor, dict]] = None,
        remove_system_prompt: bool = False,
    ):
        """Apply chat template to messages with optional tools, images, and videos.

        Args:
            messages (list[dict]): Input messages.
            tools (list[dict], optional): Tools schemas. Defaults to None.
            images (list[Image.Image], optional): Input images. Defaults to None.
            videos (list[tuple[torch.Tensor, dict]], optional): Input videos. Defaults to None.
            remove_system_prompt (bool, optional): Whether to remove system prompt. Defaults to False.

        Returns:
            list[int]: Prompt token ids.
        """
        if self.processor is not None:
            raw_prompt = await self.loop.run_in_executor(
                None,
                lambda: apply_chat_template(
                    self.processor,
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.apply_chat_template_kwargs,
                ),
            )

            # split the videos and according metadatas
            if videos is not None:
                videos, video_metadatas = zip(*videos, strict=False)
                videos, video_metadatas = list(videos), list(video_metadatas)
            else:
                video_metadatas = None

            model_inputs = self.processor(
                text=[raw_prompt],
                images=images,
                videos=videos,
                video_metadata=video_metadatas,
                return_tensors="pt",
                do_sample_frames=False,
            )
            prompt_ids = normalize_token_ids(model_inputs.pop("input_ids"))
        else:
            tokenized_prompt = await self.loop.run_in_executor(
                None,
                lambda: apply_chat_template(
                    self.tokenizer,
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    tokenize=True,
                    **self.apply_chat_template_kwargs,
                ),
            )
            prompt_ids = normalize_token_ids(tokenized_prompt)

        if remove_system_prompt:
            prompt_ids = prompt_ids[len(self.system_prompt) :]

        return prompt_ids

    @abstractmethod
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        """Run agent loop to interact with LLM server and environment.

        Args:
            sampling_params (Dict[str, Any]): LLM sampling params.
            **kwargs: dataset fields from `verl.utils.dataset.RLHFDataset`.

        Returns:
            AgentLoopOutput: Agent loop output.
        """
        raise NotImplementedError


"""Agent loop registry: key is agent_name, value is a dict of agent loop config
used by hydra.utils.instantiate to initialize agent loop instance.

https://hydra.cc/docs/advanced/instantiate_objects/overview/
"""
_agent_loop_registry: dict[str, dict] = {}


def register(agent_name: str):
    """Register agent loop class."""

    def decorator(subclass: type[AgentLoopBase]) -> type[AgentLoopBase]:
        fqdn = f"{subclass.__module__}.{subclass.__qualname__}"
        _agent_loop_registry[agent_name] = {"_target_": fqdn}
        return subclass

    return decorator


class AgentLoopWorker:
    """Agent loop worker takes a batch of messages and run each message in an agent loop.

    Args:
        config (DictConfig): whole config for main entrypoint.
        servers (list[tuple[str, ray.actor.ActorHandle]]): (address, handle) pairs for each LLM server.
        load_balancer_handle (ray.actor.ActorHandle): shared global load balancer actor.
        teacher_servers (list[tuple[str, ray.actor.ActorHandle]]): (address, handle) pairs for each teacher LLM server.
        teacher_load_balancer_handle (ray.actor.ActorHandle): global load balancer actor for teacher servers.
        reward_loop_worker_handles (List[ray.actor.ActorHandle]): Actor handles for streaming reward computation.
    """

    def __init__(
        self,
        config: DictConfig,
        servers: list[tuple[str, ray.actor.ActorHandle]],
        load_balancer_handle: ray.actor.ActorHandle,
        teacher_servers: list[tuple[str, ray.actor.ActorHandle]] = None,
        teacher_load_balancer_handle: ray.actor.ActorHandle = None,
        reward_loop_worker_handles: list[ray.actor.ActorHandle] = None,
    ):
        """Initialize agent loop manager.
        Args:
            config (DictConfig): YAML config.
            servers (list[tuple[str, ray.actor.ActorHandle]]): (address, handle) pairs for each LLM server.
            load_balancer_handle (ray.actor.ActorHandle): shared global load balancer actor.
            reward_loop_worker_handles (list[ray.actor.ActorHandle]): Actor handles for streaming reward computation.
            teacher_servers (list[tuple[str, ray.actor.ActorHandle]]): (address, handle) pairs for each teacher server.
        """
        self.config = config
        rollout_config, model_config = _get_rollout_and_model_config(config)
        self.rollout_config: RolloutConfig = omega_conf_to_dataclass(rollout_config)
        self.model_config: HFModelConfig = omega_conf_to_dataclass(model_config)
        self.distillation_config = config.get("distillation", None)
        self.distillation_enabled = is_distillation_enabled(self.distillation_config)
        if self.distillation_enabled:
            self.distillation_config: DistillationConfig = omega_conf_to_dataclass(self.distillation_config)
            self.distillation_loss_config: DistillationLossConfig = self.distillation_config.distillation_loss

            if teacher_servers is None:
                raise ValueError("Distillation is enabled but no teacher servers were provided.")
            if teacher_load_balancer_handle is None:
                raise ValueError("Distillation is enabled but no teacher load balancer was provided.")
            if not hasattr(self, "teacher_server_manager"):
                from verl.experimental.teacher_loop.teacher_manager import AsyncTeacherLLMServerManager

                self.teacher_server_manager = AsyncTeacherLLMServerManager(
                    config,
                    teacher_servers,
                    load_balancer_handle=teacher_load_balancer_handle,
                    distillation_config=self.distillation_config,
                )

        # for recipe to change
        if not hasattr(self, "server_manager"):
            self.server_manager = AsyncLLMServerManager(
                config,
                servers,
                load_balancer_handle=load_balancer_handle,
            )

        self.dataset_cls = get_dataset_class(config.data)
        self.reward_loop_worker_handles = reward_loop_worker_handles

        self.tokenizer = self.model_config.tokenizer
        self.processor = self.model_config.processor

        agent_loop_config_path = self.rollout_config.agent.agent_loop_config_path
        if agent_loop_config_path:
            resolved_path = resolve_config_path(agent_loop_config_path)
            agent_loop_configs = OmegaConf.load(resolved_path)
            for agent_loop_config in agent_loop_configs:
                _agent_loop_registry[agent_loop_config.name] = agent_loop_config
        if self.model_config.get("custom_chat_template", None) is not None:
            if self.model_config.processor is not None:
                self.model_config.processor.chat_template = self.model_config.custom_chat_template
            self.model_config.tokenizer.chat_template = self.model_config.custom_chat_template

        trace_config = self.rollout_config.trace
        RolloutTraceConfig.init(
            self.rollout_config.trace.project_name,
            self.rollout_config.trace.experiment_name,
            trace_config.get("backend"),
            trace_config.get("token2text", False),
            trace_config.get("max_samples_per_step_per_worker", None),
        )

    async def generate_sequences(self, batch: DataProto) -> DataProto:
        """Generate sequences from agent loop.

        Args:
            batch (DataProto): Input batch.

        Returns:
            DataProto: Output batch.
            - prompts: [bsz, prompt_length], prompt token ids from dataset.
            - responses: [bsz, response_length], output token ids include response tokens
              from LLM generation and observation tokens from tool_calls.
            - response_mask: [bsz, response_length], 1 for LLM generated tokens, 0 for observation/padding tokens.
            - input_ids: [bsz, prompt_length + response_length], whole sequence token ids, including prompt tokens
              and response tokens.
            - attention_mask: [bsz, prompt_length + response_length], 0 for padding tokens, 1 for other tokens.
            - position_ids: [bsz, prompt_length + response_length], incremental position ids.

            For multi-turn conversations:
            responses:     |<- LLM generation ->|<- tool_calls ->|<- LLM generation ->|<- padding ->|
            response_mask: | 1, 1, 1, ..., 1, 1 | 0, 0, .., 0, 0 | 1, 1, 1, ..., 1, 1 | 0, 0, ..., 0|
        """
        config = self.rollout_config
        validate = bool(batch.meta_info.get("validate", False))
        response_length = config.response_length
        max_tool_calls = None
        if validate:
            response_length = int(batch.meta_info.get("validation_response_length", response_length))
            max_tool_calls = batch.meta_info.get("validation_max_tool_calls", None)
            if max_tool_calls is not None:
                max_tool_calls = int(max_tool_calls)
        sampling_params = dict(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            repetition_penalty=1.0,
            logprobs=config.calculate_log_probs,
        )

        # override sampling params for validation
        if validate:
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["top_k"] = config.val_kwargs.top_k
            sampling_params["temperature"] = config.val_kwargs.temperature
            sampling_params["max_new_tokens"] = response_length

        _apply_default_agent_loop(batch, config.agent)

        if "index" in batch.non_tensor_batch:
            index = batch.non_tensor_batch["index"]
        else:
            index = np.arange(len(batch))

        max_samples_per_worker = RolloutTraceConfig.get_instance().max_samples_per_step_per_worker

        # For n rollouts per sample, we trace all n rollouts for selected samples
        # Note: This sampling happens per-worker, so total traces = max_samples_per_worker * num_workers * n
        if max_samples_per_worker is not None:
            unique_sample_indices = np.unique(index)
            if max_samples_per_worker < len(unique_sample_indices):
                selected_samples = set(
                    np.random.choice(unique_sample_indices, max_samples_per_worker, replace=False).tolist()
                )
                traced_indices = set(i for i in range(len(batch)) if index[i] in selected_samples)
            else:
                traced_indices = set(range(len(batch)))
        else:
            traced_indices = set()

        runtime_trace_uids = set(str(uid) for uid in (batch.meta_info.get("runtime_trace_uids") or []))
        if runtime_trace_uids and "uid" in batch.non_tensor_batch:
            batch_uids = batch.non_tensor_batch["uid"]
            traced_indices.update(
                i for i, uid in enumerate(batch_uids) if str(uid) in runtime_trace_uids
            )

        trajectory_info = await get_trajectory_info(
            batch.meta_info.get("global_steps", -1), index.tolist(), batch.meta_info.get("validate", False)
        )

        show_progress = batch.meta_info.get("rollout_show_progress", True)
        progress_total = int(batch.meta_info.get("rollout_progress_total", len(batch)))
        progress_total = max(0, min(progress_total, len(batch)))
        progress_desc = batch.meta_info.get(
            "rollout_progress_label", "Validation Rollout" if batch.meta_info.get("validate", False) else "Train Rollout"
        )
        progress_position = int(batch.meta_info.get("rollout_progress_position", 1))
        verbose_rollout = bool(batch.meta_info.get("rollout_verbose", False))
        progress_actor = batch.meta_info.get("rollout_progress_actor")
        progress_task_id = batch.meta_info.get("rollout_progress_task_id")
        local_progress_total = int(batch.meta_info.get("rollout_progress_local_total", progress_total))
        local_progress_total = max(0, min(local_progress_total, len(batch)))
        global_progress_offset = int(batch.meta_info.get("rollout_progress_global_offset", 0))
        global_progress_total = int(batch.meta_info.get("rollout_progress_global_total", progress_total))
        global_progress_total = max(0, global_progress_total)

        def _emit_progress_message(message: str) -> None:
            if progress_actor is not None and progress_task_id is not None:
                progress_actor.emit.remote(progress_task_id, message)
            else:
                print(message, flush=True)

        def _build_error_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
            if self.processor is not None and self.processor.__class__.__name__ == "Qwen3VLProcessor":
                return compute_position_id_with_mask(attention_mask).unsqueeze(1).repeat(1, 3, 1)
            return compute_position_id_with_mask(attention_mask)

        def _build_error_output(sample_idx: int, error: BaseException) -> _InternalAgentLoopOutput:
            pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            if batch.batch is not None and "prompts" in batch.batch:
                prompt_ids = batch.batch["prompts"][sample_idx : sample_idx + 1].clone()
                prompt_attention_mask = batch.batch.get("attention_mask", torch.ones_like(prompt_ids))[
                    sample_idx : sample_idx + 1
                ].clone()
            else:
                prompt_ids = torch.full(
                    (1, self.rollout_config.prompt_length),
                    pad_token_id,
                    dtype=torch.long,
                )
                prompt_attention_mask = torch.zeros_like(prompt_ids)
                prompt_token_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else pad_token_id
                prompt_ids[:, -1] = prompt_token_id
                prompt_attention_mask[:, -1] = 1

            empty_prompt_rows = prompt_attention_mask.sum(dim=1) == 0
            if empty_prompt_rows.any():
                prompt_token_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else pad_token_id
                prompt_ids[empty_prompt_rows, -1] = prompt_token_id
                prompt_attention_mask[empty_prompt_rows, -1] = 1

            response_ids = torch.full(
                (1, response_length),
                self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0,
                dtype=prompt_ids.dtype,
                device=prompt_ids.device,
            )
            response_mask = torch.zeros_like(response_ids)
            response_attention_mask = torch.zeros_like(response_ids)
            input_ids = torch.cat([prompt_ids, response_ids], dim=1)
            attention_mask = torch.cat([prompt_attention_mask, response_attention_mask], dim=1)

            if batch.batch is not None and "position_ids" in batch.batch:
                prompt_position_ids = batch.batch["position_ids"][sample_idx : sample_idx + 1].clone()
                response_position_ids = torch.zeros(
                    *prompt_position_ids.shape[:-1],
                    response_length,
                    dtype=prompt_position_ids.dtype,
                    device=prompt_position_ids.device,
                )
                position_ids = torch.cat([prompt_position_ids, response_position_ids], dim=-1)
            else:
                position_ids = _build_error_position_ids(attention_mask)

            error_text = str(error) or f"Agent trajectory timed out after {_AGENT_TRAJECTORY_TIMEOUT_SECONDS:g} seconds."
            return _InternalAgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                input_ids=input_ids,
                position_ids=position_ids,
                response_mask=response_mask,
                attention_mask=attention_mask,
                multi_modal_inputs={},
                reward_score=None,
                num_turns=0,
                num_tool_calls=0,
                metrics=AgentLoopMetrics(
                    generate_sequences=_AGENT_TRAJECTORY_TIMEOUT_SECONDS,
                    tool_calls=0.0,
                    compute_score=0.0,
                    num_preempted=-1,
                ),
                extra_fields={
                    "agent_loop_error": error_text,
                    "reward_extra_info": {},
                },
            )

        def _mark_trajectory_timeout(output: _InternalAgentLoopOutput, timeout_text: str) -> _InternalAgentLoopOutput:
            output.extra_fields["agent_trajectory_timeout"] = timeout_text
            return output

        async def _run_indexed_agent_loop(sample_idx: int, kwargs: dict[str, Any], trace_this_sample: bool):
            def _consume_cancelled_task(task: asyncio.Task) -> None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    task.exception()

            async def _log_slow_trajectory() -> None:
                if _AGENT_TRAJECTORY_LOG_INTERVAL_SECONDS <= 0:
                    return
                start_time = time.monotonic()
                while True:
                    await asyncio.sleep(_AGENT_TRAJECTORY_LOG_INTERVAL_SECONDS)
                    elapsed = time.monotonic() - start_time
                    progress_idx = global_progress_offset + sample_idx + 1
                    progress_denominator = global_progress_total or local_progress_total or len(batch)
                    timeout_text = (
                        f", trajectory_timeout={_AGENT_TRAJECTORY_TIMEOUT_SECONDS:g}s"
                        if _AGENT_TRAJECTORY_TIMEOUT_SECONDS > 0
                        else ""
                    )
                    _emit_progress_message(
                        "[agent_trajectory_slow] "
                        f"{progress_desc} {progress_idx}/{progress_denominator}, "
                        f"local_idx={sample_idx}, sample_index={kwargs.get('index', '<unknown>')}, "
                        f"agent={kwargs.get('agent_name', '<unknown>')}, "
                        f"data_source={kwargs.get('data_source', '<unknown>')}, "
                        f"elapsed={elapsed:.0f}s, pid={os.getpid()}{timeout_text}"
                    )

            watchdog_task = asyncio.create_task(_log_slow_trajectory())
            output_task: Optional[asyncio.Task] = None
            try:
                output_coro = self._run_agent_loop(
                    sampling_params, trajectory_info[sample_idx], trace=trace_this_sample, **kwargs
                )
                if _AGENT_TRAJECTORY_TIMEOUT_SECONDS > 0:
                    output_task = asyncio.create_task(output_coro)
                    done, _ = await asyncio.wait({output_task}, timeout=_AGENT_TRAJECTORY_TIMEOUT_SECONDS)
                    if output_task in done:
                        try:
                            output = output_task.result()
                        except asyncio.CancelledError as exc:
                            output = _build_error_output(sample_idx, exc)
                    else:
                        output_task.cancel()
                        timeout_text = f"Agent trajectory timed out after {_AGENT_TRAJECTORY_TIMEOUT_SECONDS:g} seconds."
                        _emit_progress_message(
                            "[agent_trajectory_timeout] "
                            f"{progress_desc} {global_progress_offset + sample_idx + 1}/{global_progress_total or len(batch)}, "
                            f"local_idx={sample_idx}, sample_index={kwargs.get('index', '<unknown>')}, "
                            f"agent={kwargs.get('agent_name', '<unknown>')}, "
                            f"data_source={kwargs.get('data_source', '<unknown>')}, "
                            f"timeout={_AGENT_TRAJECTORY_TIMEOUT_SECONDS:g}s, pid={os.getpid()}"
                        )
                        cancel_done, _ = await asyncio.wait({output_task}, timeout=5.0)
                        if output_task in cancel_done:
                            try:
                                output = output_task.result()
                            except asyncio.CancelledError as exc:
                                output = _build_error_output(sample_idx, exc)
                            except Exception as exc:
                                output = _build_error_output(sample_idx, exc)
                        else:
                            output_task.add_done_callback(_consume_cancelled_task)
                            output = _build_error_output(sample_idx, TimeoutError(timeout_text))
                        output = _mark_trajectory_timeout(output, timeout_text)
                else:
                    output = await output_coro
            except asyncio.TimeoutError as exc:
                timeout_text = f"Agent trajectory timed out after {_AGENT_TRAJECTORY_TIMEOUT_SECONDS:g} seconds."
                _emit_progress_message(
                    "[agent_trajectory_timeout] "
                    f"{progress_desc} {global_progress_offset + sample_idx + 1}/{global_progress_total or len(batch)}, "
                    f"local_idx={sample_idx}, sample_index={kwargs.get('index', '<unknown>')}, "
                    f"agent={kwargs.get('agent_name', '<unknown>')}, "
                    f"data_source={kwargs.get('data_source', '<unknown>')}, "
                    f"timeout={_AGENT_TRAJECTORY_TIMEOUT_SECONDS:g}s, pid={os.getpid()}"
                )
                output = _mark_trajectory_timeout(_build_error_output(sample_idx, exc), timeout_text)
            except Exception as exc:
                _emit_progress_message(
                    "[agent_trajectory_error] "
                    f"{progress_desc} {global_progress_offset + sample_idx + 1}/{global_progress_total or len(batch)}, "
                    f"local_idx={sample_idx}, sample_index={kwargs.get('index', '<unknown>')}, "
                    f"agent={kwargs.get('agent_name', '<unknown>')}, "
                    f"data_source={kwargs.get('data_source', '<unknown>')}, "
                    f"error={type(exc).__name__}: {exc}, pid={os.getpid()}"
                )
                output = _build_error_output(sample_idx, exc)
            finally:
                watchdog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watchdog_task
            return sample_idx, output

        trajectory_semaphore = (
            asyncio.Semaphore(_AGENT_LOOP_MAX_CONCURRENT_TRAJECTORIES)
            if _AGENT_LOOP_MAX_CONCURRENT_TRAJECTORIES > 0
            else None
        )

        async def _run_indexed_agent_loop_limited(
            sample_idx: int, kwargs: dict[str, Any], trace_this_sample: bool
        ):
            if trajectory_semaphore is None:
                return await _run_indexed_agent_loop(sample_idx, kwargs, trace_this_sample)
            async with trajectory_semaphore:
                return await _run_indexed_agent_loop(sample_idx, kwargs, trace_this_sample)

        tasks = []
        for i in range(len(batch)):
            trace_this_sample = i in traced_indices
            kwargs = {k: v[i] for k, v in batch.non_tensor_batch.items()}
            kwargs["response_length"] = response_length
            if max_tool_calls is not None:
                kwargs["max_tool_calls"] = max_tool_calls
            tasks.append(asyncio.create_task(_run_indexed_agent_loop_limited(i, kwargs, trace_this_sample)))

        outputs: list[Optional[_InternalAgentLoopOutput]] = [None] * len(batch)
        progress_bar = (
            tqdm(
                total=local_progress_total,
                desc=progress_desc,
                position=progress_position,
                leave=False,
                dynamic_ncols=True,
                mininterval=1.0,
            )
            if show_progress and progress_actor is None
            else None
        )
        try:
            for completed in asyncio.as_completed(tasks):
                idx, output = await completed
                outputs[idx] = output

                if idx < local_progress_total:
                    if progress_actor is not None and progress_task_id is not None:
                        progress_actor.advance.remote(progress_task_id, 1)
                    elif progress_bar is not None:
                        progress_bar.update(1)

                if verbose_rollout and idx < local_progress_total:
                    debug_text = _format_vlmeval_debug_output(output.extra_fields)
                    if debug_text:
                        progress_idx = global_progress_offset + idx + 1
                        progress_denominator = global_progress_total or local_progress_total
                        message = f"\n=== Validation Rollout {progress_idx}/{progress_denominator} ===\n{debug_text}\n"
                        if progress_actor is not None and progress_task_id is not None:
                            progress_actor.emit.remote(progress_task_id, message)
                        elif progress_bar is not None:
                            tqdm.write(message)
        finally:
            if progress_bar is not None:
                progress_bar.close()

        outputs = [output for output in outputs if output is not None]

        output = self._postprocess(
            outputs, input_non_tensor_batch=batch.non_tensor_batch, validate=batch.meta_info.get("validate", False)
        )
        return output

    async def _run_agent_loop(
        self,
        sampling_params: dict[str, Any],
        trajectory: dict[str, Any],
        *,
        agent_name: str,
        trace: bool = True,
        **kwargs,
    ) -> _InternalAgentLoopOutput:
        with rollout_trace_attr(
            step=trajectory["step"],
            sample_index=trajectory["sample_index"],
            rollout_n=trajectory["rollout_n"],
            validate=trajectory["validate"],
            name="agent_loop",
            trace=trace,
        ):
            assert agent_name in _agent_loop_registry, (
                f"Agent loop {agent_name} not registered, registered agent loops: {_agent_loop_registry.keys()}"
            )

            agent_loop_config = _agent_loop_registry[agent_name]
            agent_loop = hydra.utils.instantiate(
                config=agent_loop_config,
                trainer_config=DictConfigWrap(config=self.config),
                server_manager=self.server_manager,
                tokenizer=self.tokenizer,
                processor=self.processor,
                dataset_cls=self.dataset_cls,
                data_config=DictConfigWrap(self.config.data),
            )
            try:
                output: AgentLoopOutput = await agent_loop.run(sampling_params, trace=trace, **kwargs)
            except AgentLoopPartialOutput as exc:
                output = exc.output
            return await self._agent_loop_postprocess(output, trajectory["validate"], trace=trace, **kwargs)

    async def _agent_loop_postprocess(self, output, validate, **kwargs) -> _InternalAgentLoopOutput:
        """Perform post-processing operations on the output of each individual agent loop."""
        sample_index = kwargs.get("index", "<unknown>")
        response_length = int(kwargs.get("response_length") or self.rollout_config.response_length)
        _maybe_log_agent_stage(
            "postprocess_start",
            sample_index=sample_index,
            validate=validate,
            prompt_tokens=len(output.prompt_ids),
            response_tokens=len(output.response_ids),
            num_turns=output.num_turns,
        )
        if (
            kwargs.get("trace", False)
            or output.extra_fields.get("agent_loop_error")
            or output.extra_fields.get("agent_trajectory_timeout")
            or output.extra_fields.get("vlmeval_generation_timeout")
        ):
            output.extra_fields["raw_prompt"] = kwargs["raw_prompt"]

        def _ensure_tensor_field(batch_encoding: dict[str, Any], key: str) -> None:
            value = batch_encoding.get(key)
            if value is not None and not isinstance(value, torch.Tensor):
                batch_encoding[key] = torch.as_tensor(value, dtype=torch.long)

        def _ensure_2d_width(
            tensor: torch.Tensor,
            width: int,
            *,
            pad_value: int,
            left_pad: bool,
        ) -> torch.Tensor:
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)
            if tensor.dim() != 2:
                tensor = tensor.reshape(1, -1)

            current_width = tensor.size(1)
            if current_width > width:
                return tensor[:, -width:] if left_pad else tensor[:, :width]
            if current_width == width:
                return tensor

            pad = torch.full(
                (tensor.size(0), width - current_width),
                pad_value,
                dtype=tensor.dtype,
                device=tensor.device,
            )
            return torch.cat([pad, tensor], dim=1) if left_pad else torch.cat([tensor, pad], dim=1)

        # Some AgentLoop may have already computed the reward score, e.g SWE-agent.

        # NOTE: consistent with the legacy batch version of generate_sequences that existed in the
        # deprecated vLLM SPMD rollout implementation.
        # prompt_ids: left padded with zeros (e.g., [0,0,0,0,1,2,3,4])
        # response_ids: right padded with zeros (e.g., [5,6,7,8,0,0,0,0])
        # input_ids: concatenation of prompt + response
        # Mask:
        # For example, if the prompt is [1,2,3,4] and the response is [5,6,7,(tool start)8,9(tool end),10,11,12]
        # - prompt_attention_mask: 0s for padding, 1s for tokens
        #   e.g., [0,0,0,0,1,1,1,1]
        # - response_attention_mask: 0s for padding, 1s for tokens
        #   e.g., [1,1,1,1,1,1,1,1,1,1,1,0,0,0,0]
        # attention_mask: concatenation of prompt_attention_mask and response_attention_mask
        #   e.g., [0,0,0,0,1,1,1,1(prompt),1,1,1,1,1,1,1,1,1,1,1,0,0,0,0(response)]
        # - response_mask: 1s for LLM generated tokens, 0 for tool response/padding tokens
        #   e.g., [1,1,1,1,1,1,1,(tool start),0,0(tool end),1,1,0,0,0,0]
        # - position_ids: sequential positions for tokens, starting at 0
        #   e.g., [0,0,0,0,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,0,0,0,0]

        # TODO(wuxibin): remove padding and use tensordict.
        self.tokenizer.padding_side = "left"
        prompt_output = self.tokenizer.pad(
            {"input_ids": output.prompt_ids},
            padding="max_length",
            max_length=self.rollout_config.prompt_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        _ensure_tensor_field(prompt_output, "input_ids")
        _ensure_tensor_field(prompt_output, "attention_mask")
        prompt_output["input_ids"] = _ensure_2d_width(
            prompt_output["input_ids"],
            self.rollout_config.prompt_length,
            pad_value=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0,
            left_pad=True,
        )
        prompt_output["attention_mask"] = _ensure_2d_width(
            prompt_output["attention_mask"],
            self.rollout_config.prompt_length,
            pad_value=0,
            left_pad=True,
        )

        self.tokenizer.padding_side = "right"
        response_output = self.tokenizer.pad(
            {"input_ids": output.response_ids},
            padding="max_length",
            max_length=response_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        _ensure_tensor_field(response_output, "input_ids")
        _ensure_tensor_field(response_output, "attention_mask")
        response_output["input_ids"] = _ensure_2d_width(
            response_output["input_ids"],
            response_length,
            pad_value=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0,
            left_pad=False,
        )
        response_output["attention_mask"] = _ensure_2d_width(
            response_output["attention_mask"],
            response_length,
            pad_value=0,
            left_pad=False,
        )

        response_mask_output = self.tokenizer.pad(
            {"input_ids": output.response_mask},
            padding="max_length",
            max_length=response_length,
            return_tensors="pt",
            return_attention_mask=False,
        )
        _ensure_tensor_field(response_mask_output, "input_ids")
        response_mask_output["input_ids"] = _ensure_2d_width(
            response_mask_output["input_ids"],
            response_length,
            pad_value=0,
            left_pad=False,
        )

        response_logprobs = None
        if output.response_logprobs is not None:
            response_logprobs_list = list(output.response_logprobs[:response_length])
            pad_size = response_length - len(response_logprobs_list)
            response_logprobs = torch.tensor(response_logprobs_list + [0.0] * pad_size).unsqueeze(0)
        policy_prompt_ids_raw = output.extra_fields.pop("policy_prompt_ids", None)

        response_mask = response_mask_output["input_ids"] * response_output["attention_mask"]
        attention_mask = torch.cat([prompt_output["attention_mask"], response_output["attention_mask"]], dim=1)
        input_ids = torch.cat([prompt_output["input_ids"], response_output["input_ids"]], dim=1)

        routed_experts = None
        if output.routed_experts is not None:
            total_length = input_ids.shape[1]
            length, layer_num, topk_num = output.routed_experts.shape
            if isinstance(output.routed_experts, np.ndarray):
                routed_experts_array = output.routed_experts
                if not routed_experts_array.flags.writeable:
                    routed_experts_array = routed_experts_array.copy()
                experts_tensor = torch.from_numpy(routed_experts_array)
            elif isinstance(output.routed_experts, torch.Tensor):
                experts_tensor = output.routed_experts
            else:
                raise TypeError(f"Unsupported type for routed_experts: {type(output.routed_experts)}")
            routed_experts = torch.zeros(1, total_length, layer_num, topk_num, dtype=experts_tensor.dtype)

            # Calculate start position: left padding means original prompt starts at the end
            start_pos = prompt_output["input_ids"].shape[1] - len(output.prompt_ids)
            end_pos = min(start_pos + length, total_length)

            # Add boundary checks for robustness
            if start_pos < 0 or end_pos > total_length:
                raise ValueError(
                    f"Invalid position range: start_pos={start_pos}, end_pos={end_pos}, total_length={total_length}"
                )

            routed_experts[:, start_pos:end_pos] = experts_tensor.unsqueeze(0)

        _maybe_log_agent_stage("multi_modal_inputs_start", sample_index=sample_index)
        multi_modal_inputs = self._compute_multi_modal_inputs(output, input_ids)
        _maybe_log_agent_stage(
            "multi_modal_inputs_end",
            sample_index=sample_index,
            keys=sorted(multi_modal_inputs.keys()),
        )
        _maybe_log_agent_stage("position_ids_start", sample_index=sample_index)
        position_ids = self._compute_position_ids(input_ids, attention_mask, multi_modal_inputs)
        _maybe_log_agent_stage(
            "position_ids_end",
            sample_index=sample_index,
            position_ids_shape=tuple(position_ids.shape),
        )
        policy_prompt_ids = None
        policy_input_ids = None
        policy_attention_mask = None
        policy_position_ids = None
        policy_multi_modal_inputs = None
        if policy_prompt_ids_raw is not None:
            self.tokenizer.padding_side = "left"
            policy_prompt_output = self.tokenizer.pad(
                {"input_ids": list(policy_prompt_ids_raw)},
                padding="max_length",
                max_length=self.rollout_config.prompt_length,
                return_tensors="pt",
                return_attention_mask=True,
            )
            _ensure_tensor_field(policy_prompt_output, "input_ids")
            _ensure_tensor_field(policy_prompt_output, "attention_mask")
            policy_prompt_output["input_ids"] = _ensure_2d_width(
                policy_prompt_output["input_ids"],
                self.rollout_config.prompt_length,
                pad_value=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0,
                left_pad=True,
            )
            policy_prompt_output["attention_mask"] = _ensure_2d_width(
                policy_prompt_output["attention_mask"],
                self.rollout_config.prompt_length,
                pad_value=0,
                left_pad=True,
            )
            policy_prompt_ids = policy_prompt_output["input_ids"]
            policy_attention_mask = torch.cat(
                [policy_prompt_output["attention_mask"], response_output["attention_mask"]],
                dim=1,
            )
            policy_input_ids = torch.cat([policy_prompt_ids, response_output["input_ids"]], dim=1)
            _maybe_log_agent_stage("policy_multi_modal_inputs_start", sample_index=sample_index)
            policy_multi_modal_inputs = self._compute_multi_modal_inputs(output, policy_input_ids)
            _maybe_log_agent_stage(
                "policy_multi_modal_inputs_end",
                sample_index=sample_index,
                keys=sorted(policy_multi_modal_inputs.keys()),
            )
            policy_position_ids = self._compute_position_ids(
                policy_input_ids, policy_attention_mask, policy_multi_modal_inputs
            )
        _maybe_log_agent_stage("compute_score_start", sample_index=sample_index)
        await self._compute_score(
            output,
            prompts=prompt_output["input_ids"],
            responses=response_output["input_ids"],
            attention_mask=attention_mask,
            input_ids=input_ids,
            position_ids=position_ids,
            kwargs=kwargs,
        )
        _maybe_log_agent_stage("compute_score_end", sample_index=sample_index, reward_score=output.reward_score)
        _maybe_log_agent_stage("teacher_logprobs_start", sample_index=sample_index)
        await self._compute_teacher_logprobs(
            output,
            prompt_ids=output.prompt_ids,
            response_ids=output.response_ids,
            validate=validate,
        )
        _maybe_log_agent_stage("teacher_logprobs_end", sample_index=sample_index)
        teacher_ids, teacher_logprobs = (
            output.extra_fields.pop("teacher_ids", None),
            output.extra_fields.pop("teacher_logprobs", None),
        )
        if teacher_ids is not None and teacher_logprobs is not None:
            # TODO(wuxibin): remove padding and use tensordict.
            from verl.experimental.teacher_loop.teacher_manager import _pad_teacher_outputs

            teacher_ids, teacher_logprobs = _pad_teacher_outputs(
                teacher_ids,
                teacher_logprobs,
                prompt_width=prompt_output["input_ids"].shape[1],
                response_width=response_output["input_ids"].shape[1],
                prompt_length=len(output.prompt_ids),
                response_length=len(output.response_ids),
                pad_token_id=self.tokenizer.pad_token_id,
            )

        _maybe_log_agent_stage("postprocess_end", sample_index=sample_index)
        return _InternalAgentLoopOutput(
            prompt_ids=prompt_output["input_ids"],
            response_ids=response_output["input_ids"],
            input_ids=input_ids,
            position_ids=position_ids,
            response_mask=response_mask,
            attention_mask=attention_mask,
            response_logprobs=response_logprobs,
            routed_experts=routed_experts,
            multi_modal_inputs=multi_modal_inputs,
            policy_prompt_ids=policy_prompt_ids,
            policy_input_ids=policy_input_ids,
            policy_position_ids=policy_position_ids,
            policy_attention_mask=policy_attention_mask,
            policy_multi_modal_inputs=policy_multi_modal_inputs,
            multi_modal_data=output.multi_modal_data,
            teacher_logprobs=teacher_logprobs,
            teacher_ids=teacher_ids,
            reward_score=output.reward_score,
            num_turns=output.num_turns,
            num_tool_calls=output.num_tool_calls,
            metrics=output.metrics,
            extra_fields=output.extra_fields,
        )

    def _compute_multi_modal_inputs(self, output, input_ids) -> dict[str, torch.Tensor]:
        """Compute multi-modal inputs with image and video."""
        multi_modal_inputs = {}
        if self.processor is None:
            return multi_modal_inputs

        images = output.multi_modal_data.get("images")
        videos = output.multi_modal_data.get("videos")
        # split the videos and according metadatas
        if videos is not None:
            videos, video_metadatas = zip(*videos, strict=False)
            videos, video_metadatas = list(videos), list(video_metadatas)
        else:
            video_metadatas = None
        current_text = self.tokenizer.decode(input_ids.squeeze(0), skip_special_tokens=True)
        multi_modal_inputs = self.processor(
            text=[current_text],
            images=images,
            videos=videos,
            video_metadata=video_metadatas,
            return_tensors="pt",
            do_sample_frames=False,
        )
        multi_modal_inputs.pop("input_ids", None)
        multi_modal_inputs.pop("attention_mask", None)

        # We must use dict(multi_modal_inputs) to convert BatchFeature values to a new dict
        # because np.array() only keeps the keys for BatchFeature.
        multi_modal_inputs = dict(multi_modal_inputs.convert_to_tensors("pt"))
        image_grid_thw = multi_modal_inputs.get("image_grid_thw")
        if image_grid_thw is not None:
            images_seqlens = torch.repeat_interleave(image_grid_thw[:, 1] * image_grid_thw[:, 2], image_grid_thw[:, 0])
            multi_modal_inputs["images_seqlens"] = images_seqlens
        return multi_modal_inputs

    def _compute_position_ids(self, input_ids, attention_mask, multi_modal_inputs) -> torch.Tensor:
        """Compute position ids for multi-modal inputs."""
        if self.processor is None:
            return compute_position_id_with_mask(attention_mask)  # (1, seq_len)

        processor_name = self.processor.__class__.__name__
        multi_modal_kwargs = {
            "image_grid_thw": multi_modal_inputs.get("image_grid_thw"),
            "video_grid_thw": multi_modal_inputs.get("video_grid_thw"),
        }
        # For transformers>=5.3.0, mm_token_type_ids is only used to calculate position ids.
        if multi_modal_inputs.pop("mm_token_type_ids", None) is not None:
            mm_token_type_ids = torch.zeros_like(input_ids)
            mm_token_type_ids[0][input_ids[0] == self.processor.image_token_id] = 1
            mm_token_type_ids[0][input_ids[0] == self.processor.video_token_id] = 2
            multi_modal_kwargs["mm_token_type_ids"] = mm_token_type_ids

        # Model's get_rope_index has been dynamically bind to the processor.
        vision_position_ids, _ = self.processor.get_rope_index(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **multi_modal_kwargs,
        )
        _maybe_log_position_ids_debug(
            "rope_index",
            processor=processor_name,
            input_ids_shape=tuple(input_ids.shape),
            attention_mask_shape=tuple(attention_mask.shape),
            vision_position_ids_shape=tuple(vision_position_ids.shape),
            image_grid_thw_shape=None
            if multi_modal_kwargs["image_grid_thw"] is None
            else tuple(multi_modal_kwargs["image_grid_thw"].shape),
            video_grid_thw_shape=None
            if multi_modal_kwargs["video_grid_thw"] is None
            else tuple(multi_modal_kwargs["video_grid_thw"].shape),
        )

        if processor_name == "Qwen3VLProcessor":
            if vision_position_ids.ndim == 2:
                output = vision_position_ids.unsqueeze(0).contiguous()  # (3, seq_len) => (1, 3, seq_len)
                _maybe_log_position_ids_debug("qwen3vl_output", output_shape=tuple(output.shape))
                return output
            if vision_position_ids.ndim == 3 and vision_position_ids.shape[0] == 3:
                output = vision_position_ids.transpose(0, 1).contiguous()  # (3, 1, seq_len) => (1, 3, seq_len)
                _maybe_log_position_ids_debug("qwen3vl_output", output_shape=tuple(output.shape))
                return output
            if vision_position_ids.ndim == 3 and vision_position_ids.shape[1] == 3:
                output = vision_position_ids.contiguous()
                _maybe_log_position_ids_debug("qwen3vl_output", output_shape=tuple(output.shape))
                return output
            raise ValueError(
                "Unexpected Qwen3-VL rope index shape: "
                f"{tuple(vision_position_ids.shape)}"
            )

        vision_position_ids = vision_position_ids.transpose(0, 1)  # (3, 1, seq_len) => (1, 3, seq_len)

        valid_mask = attention_mask[0].bool()
        text_position_ids = torch.ones((1, len(input_ids[0])), dtype=torch.long)
        text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
        text_position_ids = text_position_ids.unsqueeze(0)
        position_ids = torch.cat((text_position_ids, vision_position_ids), dim=1)  # (1, 4, seq_length)
        return position_ids

    async def _compute_score(self, output, prompts, responses, attention_mask, input_ids, position_ids, kwargs):
        """Compute reward score for single sample."""
        enable_async_reward = self.reward_loop_worker_handles is not None

        if output.reward_score is None and enable_async_reward:
            timing = {}
            with simple_timer("compute_score", timing):
                batch = TensorDict(
                    {
                        "prompts": prompts,  # [1, prompt_length]
                        "responses": responses,  # [1, response_length]
                        "attention_mask": attention_mask,  # [1, prompt_length + response_length]
                        "input_ids": input_ids,  # [1, prompt_length + response_length]
                        "position_ids": position_ids,
                    },
                    batch_size=1,
                )
                non_tensor_batch = {
                    **{k: np.array([v]) for k, v in kwargs.items()},
                    "__num_turns__": np.array([output.num_turns]),
                    "tool_extra_fields": np.array([output.extra_fields], dtype=object),
                }

                data = DataProto(
                    batch=batch,
                    non_tensor_batch=non_tensor_batch,
                )
                selected_reward_loop_worker_handle = random.choice(self.reward_loop_worker_handles)
                result = await selected_reward_loop_worker_handle.compute_score.remote(data)
                output.reward_score = result["reward_score"]
                output.extra_fields["reward_extra_info"] = result["reward_extra_info"]
            output.metrics.compute_score = timing["compute_score"]

    async def _compute_teacher_logprobs(self, output: AgentLoopOutput, prompt_ids, response_ids, validate):
        """Compute teacher logprobs for single sample."""
        if self.distillation_enabled and not validate:
            teacher_ids, teacher_logprobs = await self.teacher_server_manager.compute_teacher_logprobs_single(
                sequence_ids=prompt_ids + response_ids,
                multi_modal_data=output.multi_modal_data,
            )
            output.extra_fields["teacher_ids"] = teacher_ids
            output.extra_fields["teacher_logprobs"] = teacher_logprobs

    def _postprocess(
        self,
        inputs: list[_InternalAgentLoopOutput],
        input_non_tensor_batch: dict | None = None,
        validate: bool = False,
    ) -> DataProto:
        """Process the padded outputs from _run_agent_loop and combine them into a batch."""
        # Convert lists back to tensors and stack them to create a batch.
        prompt_ids = torch.cat([input.prompt_ids for input in inputs], dim=0)
        response_ids = torch.cat([input.response_ids for input in inputs], dim=0)
        response_mask = torch.cat([input.response_mask for input in inputs], dim=0)
        attention_mask = torch.cat([input.attention_mask for input in inputs], dim=0)
        input_ids = torch.cat([input.input_ids for input in inputs], dim=0)
        position_ids = torch.cat([input.position_ids for input in inputs], dim=0)
        optional_outputs = {}
        if inputs[0].response_logprobs is not None:
            optional_outputs["rollout_log_probs"] = torch.cat([input.response_logprobs for input in inputs], dim=0)
        if inputs[0].routed_experts is not None:
            optional_outputs["routed_experts"] = torch.cat([input.routed_experts for input in inputs], dim=0)
        if inputs[0].teacher_logprobs is not None and inputs[0].teacher_ids is not None:
            optional_outputs["teacher_logprobs"] = torch.cat([input.teacher_logprobs for input in inputs], dim=0)
            optional_outputs["teacher_ids"] = torch.cat([input.teacher_ids for input in inputs], dim=0)
        policy_context_fields = (
            "policy_prompt_ids",
            "policy_input_ids",
            "policy_attention_mask",
            "policy_position_ids",
        )
        has_policy_context = any(getattr(input, "policy_prompt_ids") is not None for input in inputs)
        has_complete_policy_context = has_policy_context and all(
            all(getattr(input, field_name) is not None for field_name in policy_context_fields) for input in inputs
        )
        if has_policy_context and not has_complete_policy_context:
            logger.warning(
                "Skipping partial policy-context outputs because at least one agent-loop output is missing it."
            )
        if has_complete_policy_context:
            optional_outputs["policy_prompts"] = torch.cat([input.policy_prompt_ids for input in inputs], dim=0)
            optional_outputs["policy_input_ids"] = torch.cat([input.policy_input_ids for input in inputs], dim=0)
            optional_outputs["policy_attention_mask"] = torch.cat(
                [input.policy_attention_mask for input in inputs], dim=0
            )
            optional_outputs["policy_position_ids"] = torch.cat([input.policy_position_ids for input in inputs], dim=0)
        batch = TensorDict(
            {
                "prompts": prompt_ids,  # [bsz, prompt_length]
                "responses": response_ids,  # [bsz, response_length]
                "response_mask": response_mask,  # [bsz, response_length]
                "input_ids": input_ids,  # [bsz, prompt_length + response_length]
                "attention_mask": attention_mask,  # [bsz, prompt_length + response_length]
                # position_ids: [bsz, 3, prompt_length + response_length] or [bsz, prompt_length + response_length]
                "position_ids": position_ids,
                **optional_outputs,
            },
            batch_size=len(inputs),
        )

        scores = [input.reward_score for input in inputs]
        include_rm_scores = self.reward_loop_worker_handles is not None or any(score is not None for score in scores)
        if include_rm_scores:
            prompt_length = prompt_ids.size(1)
            response_length = attention_mask[:, prompt_length:].sum(dim=1) - 1
            response_length = response_length.clamp(min=0, max=response_mask.size(1) - 1)
            filled_scores = [0.0 if score is None else float(score) for score in scores]
            rm_scores = torch.zeros_like(response_mask, dtype=torch.float32)
            rm_scores[torch.arange(response_mask.size(0)), response_length] = torch.tensor(
                filled_scores, dtype=torch.float32
            )
            batch["rm_scores"] = rm_scores

        non_tensor_batch = {
            "__num_turns__": np.array([input.num_turns for input in inputs], dtype=np.int32),
            "__num_tool_calls__": np.array([input.num_tool_calls for input in inputs], dtype=np.int32),
        }
        if input_non_tensor_batch and "uid" in input_non_tensor_batch:
            non_tensor_batch["uid"] = input_non_tensor_batch["uid"]
        if self.reward_loop_worker_handles is None and input_non_tensor_batch:
            non_tensor_batch.update(input_non_tensor_batch)

        # add reward_extra_info to non_tensor_batch
        reward_extra_infos = [input.extra_fields.get("reward_extra_info", {}) for input in inputs]
        default_reward_extra_values = {
            "accuracy_reward": 0.0,
            "acc": 0.0,
            "format_reward": 0.0,
            "beacon_format_reward": 0.0,
            "is_code_response": 0.0,
            "is_plain_text_response": 0.0,
            "code_correct": 0.0,
            "plain_text_correct": 0.0,
            "text_only_violation": 0.0,
        }
        reward_extra_keys = sorted(set().union(*(info.keys() for info in reward_extra_infos)) | default_reward_extra_values.keys())
        for key in reward_extra_keys:
            non_tensor_batch[key] = np.array(
                [info.get(key, default_reward_extra_values.get(key)) for info in reward_extra_infos], dtype=object
            )

        # Add multi_modal_inputs to non_tensor_batch if any samples have them
        multi_modal_inputs_list = [input.multi_modal_inputs or {} for input in inputs]
        if any(mmi is not None for mmi in multi_modal_inputs_list):
            non_tensor_batch["multi_modal_inputs"] = np.array(multi_modal_inputs_list, dtype=object)
        policy_multi_modal_inputs_list = [input.policy_multi_modal_inputs or {} for input in inputs]
        if has_complete_policy_context and any(input.policy_multi_modal_inputs is not None for input in inputs):
            non_tensor_batch["policy_multi_modal_inputs"] = np.array(policy_multi_modal_inputs_list, dtype=object)

        metrics = [input.metrics.model_dump() for input in inputs]
        # Collect extra fields from all inputs and convert them to np.ndarray
        # Keep a stable set of keys so downstream batch concat stays consistent across agent loops.
        extra_fields = {}
        default_extra_keys = {
            "turn_scores",
            "tool_rewards",
            "min_global_steps",
            "max_global_steps",
            "extras",
            "agent_loop_error",
            "agent_trajectory_timeout",
            "vlmeval_generation_timeout",
            "vlmeval_trace",
            "vlmeval_debug_prompt",
            "vlmeval_image_refs",
            "vlmeval_generated_images",
            "vlmeval_fallback_answer",
            "raw_prompt",
        }
        all_keys = set(key for input_item in inputs for key in input_item.extra_fields) | default_extra_keys
        for key in all_keys:
            temp_arr = np.empty(len(inputs), dtype=object)
            temp_arr[:] = [input.extra_fields.get(key) for input in inputs]
            extra_fields[key] = temp_arr

        non_tensor_batch.update(extra_fields)

        # Only include reward_extra_keys in meta_info if rm_scores is in batch
        # This avoids conflicts when reward_tensor is merged later in ray_trainer.py
        if "rm_scores" in batch.keys():
            meta_info = {"metrics": metrics, "reward_extra_keys": reward_extra_keys}
        else:
            meta_info = {"metrics": metrics}

        return DataProto(
            batch=batch,
            non_tensor_batch=non_tensor_batch,
            meta_info=meta_info,
        )


async def get_trajectory_info(step, index, validate):
    """Get trajectory info.

    Args:
        step (int): global steps in the trainer.
        index (list): form datastore extra_info.index column.
        validate (bool): whether is a validate step.

    Returns:
        list: trajectory.
    """
    trajectory_info = []
    rollout_n = 0
    for i in range(len(index)):
        if i > 0 and index[i - 1] == index[i]:
            rollout_n += 1
        else:
            rollout_n = 0
        trajectory_info.append({"step": step, "sample_index": index[i], "rollout_n": rollout_n, "validate": validate})
    return trajectory_info


class AgentLoopManager:
    """Agent loop manager that manages a group of agent loop workers.

    - if worker_group is not None, rollout server is in hybrid mode, share GPUs with training engine.
    - otherwise, rollout server is in standalone mode, use separate GPUs, e.g., one-step-off/fully async training.

    Args:
        config (DictConfig): whole config for main entrypoint.
        worker_group (RayWorkerGroup): ActorRolloutRef worker group for hybrid mode; None for standalone mode.
        rollout_resource_pool (RayResourcePool): Resource pool for hybrid mode, only used by TensorRT-LLM.
        teacher_model_manager (TeacherModelManager): Manager for streaming teacher computation, used for distillation.
        reward_loop_worker_handles (List[ray.actor.ActorHandle]): Actor handles for streaming reward computation.
    """

    def __init__(
        self,
        config: DictConfig,
        worker_group: RayWorkerGroup = None,
        rollout_resource_pool: RayResourcePool = None,
        teacher_model_manager: TeacherModelManager = None,
        reward_loop_worker_handles: list[ray.actor.ActorHandle] = None,
        tokenizer: AutoTokenizer = None,
    ):
        self.config = config
        self.rollout_config, self.model_config = _get_rollout_and_model_config(config)
        self.worker_group = worker_group
        self.rollout_resource_pool = rollout_resource_pool
        self.reward_loop_worker_handles = reward_loop_worker_handles
        self.progress_tracker = None
        self.tokenizer = tokenizer

        self.teacher_model_manager = teacher_model_manager
        self.distillation_enabled = is_distillation_enabled(self.config.get("distillation", None))

        assert worker_group is not None or self.rollout_config.nnodes > 0, "nnodes must be > 0 in standalone mode"

        # for recipe to change
        if not hasattr(self, "rollout_replica_class"):
            self.rollout_replica_class = get_rollout_replica_class(self.rollout_config.name)
        if not hasattr(self, "agent_loop_workers_class"):
            if OmegaConf.select(self.config, "actor_rollout_ref.model.model_type", default=None) == "diffusion_model":
                from verl.experimental.agent_loop.diffusion_agent_loop import DiffusionAgentLoopWorker

                self.agent_loop_workers_class = ray.remote(DiffusionAgentLoopWorker)
            else:
                self.agent_loop_workers_class = ray.remote(AgentLoopWorker)

    @classmethod
    @auto_await
    async def create(
        cls,
        config: DictConfig,
        worker_group: RayWorkerGroup = None,
        rollout_resource_pool: RayResourcePool = None,
        reward_loop_worker_handles: list[ray.actor.ActorHandle] = None,
        teacher_model_manager: TeacherModelManager = None,
        tokenizer: AutoTokenizer = None,
    ):
        """Create agent loop manager."""
        instance = cls(
            config,
            worker_group,
            rollout_resource_pool,
            teacher_model_manager,
            reward_loop_worker_handles,
            tokenizer,
        )
        await instance._initialize_llm_servers()
        await instance._init_global_load_balancer()
        instance.progress_tracker = RolloutProgressTracker.remote()
        await instance._init_agent_loop_workers()
        return instance

    async def _initialize_llm_servers(self):
        rollout_world_size = (
            self.rollout_config.tensor_model_parallel_size
            * self.rollout_config.data_parallel_size
            * self.rollout_config.pipeline_model_parallel_size
        )
        world_size = (
            self.worker_group.world_size
            if self.worker_group
            else self.rollout_config.n_gpus_per_node * self.rollout_config.nnodes
        )
        num_replicas = world_size // rollout_world_size

        self.rollout_replicas = [
            self.rollout_replica_class(
                replica_rank=replica_rank,
                config=self.rollout_config,
                model_config=self.model_config,
                gpus_per_node=self.rollout_config.n_gpus_per_node,
            )
            for replica_rank in range(num_replicas)
        ]

        if self.worker_group and self.rollout_config.name != "trtllm":
            await asyncio.gather(*[server.init_hybrid(self.worker_group) for server in self.rollout_replicas])
        # TODO: unify trtllm to init_hybrid
        elif self.worker_group and self.rollout_config.name == "trtllm":
            await asyncio.gather(
                *[
                    server.init_hybrid_colocated(self.worker_group, self.rollout_resource_pool)
                    for server in self.rollout_replicas
                ]
            )
        else:
            await asyncio.gather(*[server.init_standalone() for server in self.rollout_replicas])

        self.server_handles = [server._server_handle for server in self.rollout_replicas]
        self.server_addresses = [server._server_address for server in self.rollout_replicas]

        print(f"AgentLoopManager: {self.server_addresses}")

        # Update Prometheus configuration with server addresses
        if self.rollout_config.prometheus.enable:
            if self.rollout_config.disable_log_stats:
                raise ValueError("PROMETHEUS needs disable_log_stats==False, but it is currently True.")
            update_prometheus_config(self.rollout_config.prometheus, self.server_addresses, self.rollout_config.name)

    async def _init_agent_loop_workers(self):
        self.agent_loop_workers = []
        num_workers = self.rollout_config.agent.num_workers
        load_balancer_handle = self.global_load_balancer
        servers = list(zip(self.server_addresses, self.server_handles, strict=True))

        if self.distillation_enabled:
            teacher_server_handles = self.teacher_model_manager.server_handles
            teacher_server_addresses = self.teacher_model_manager.server_addresses
            teacher_servers = list(zip(teacher_server_addresses, teacher_server_handles, strict=True))
            teacher_load_balancer_handle = self.teacher_model_manager.load_balancer_handle
        else:
            teacher_servers = None
            teacher_load_balancer_handle = None

        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        for i in range(num_workers):
            # Round-robin scheduling over the all nodes
            node_id = node_ids[i % len(node_ids)]
            self.agent_loop_workers.append(
                self.agent_loop_workers_class.options(
                    name=f"agent_loop_worker_{i}" + f"_{uuid4().hex[:8]}",
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=True
                    ),
                ).remote(
                    self.config,
                    servers,
                    load_balancer_handle,
                    teacher_servers,
                    teacher_load_balancer_handle,
                    self.reward_loop_worker_handles,
                )
            )

    async def _init_global_load_balancer(self) -> None:
        self.global_load_balancer = GlobalRequestLoadBalancer.remote(
            server_actor_ids=self.server_addresses,
            max_cache_size=DEFAULT_ROUTING_CACHE_SIZE,
        )

    @auto_await
    async def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Split input batch and dispatch to agent loop workers.

        Args:
            prompts (DataProto): Input batch.

        Returns:
            DataProto: Output batch.
        """
        chunkes = prompts.chunk(len(self.agent_loop_workers))
        for chunk in chunkes:
            # DataProto.chunk shares the original meta_info dict across chunks.
            # Detach it before assigning per-chunk progress offsets.
            chunk.meta_info = dict(chunk.meta_info)

        show_progress = bool(prompts.meta_info.get("rollout_show_progress", False))
        progress_total = int(prompts.meta_info.get("rollout_progress_total", len(prompts)))
        progress_total = max(0, min(progress_total, len(prompts)))
        progress_desc = prompts.meta_info.get(
            "rollout_progress_label",
            "Validation Rollout" if prompts.meta_info.get("validate", False) else "Train Rollout",
        )
        progress_position = int(prompts.meta_info.get("rollout_progress_position", 1))

        render_task = None
        progress_task_id = None
        if show_progress and self.progress_tracker is not None:
            progress_task_id = uuid4().hex
            await self.progress_tracker.init_task.remote(progress_task_id, progress_total, progress_desc)
            completed_prefix = 0
            for chunk in chunkes:
                local_total = max(0, min(len(chunk), progress_total - completed_prefix))
                chunk.meta_info["rollout_progress_actor"] = self.progress_tracker
                chunk.meta_info["rollout_progress_task_id"] = progress_task_id
                chunk.meta_info["rollout_progress_local_total"] = local_total
                chunk.meta_info["rollout_progress_global_offset"] = completed_prefix
                chunk.meta_info["rollout_progress_global_total"] = progress_total
                completed_prefix += len(chunk)
            render_task = asyncio.create_task(
                self._render_progress(progress_task_id, progress_total, progress_desc, progress_position)
            )

        try:
            outputs = await asyncio.gather(
                *[
                    worker.generate_sequences.remote(chunk)
                    for worker, chunk in zip(self.agent_loop_workers, chunkes, strict=True)
                ]
            )
        finally:
            if progress_task_id is not None and self.progress_tracker is not None:
                self.progress_tracker.close.remote(progress_task_id)
            if render_task is not None:
                await render_task
        self._align_policy_context_outputs_for_concat(outputs)
        self._align_reward_extra_outputs_for_concat(outputs)
        self._align_non_tensor_outputs_for_concat(outputs)
        output = DataProto.concat(outputs)

        # calculate performance metrics
        metrics = [output.meta_info.pop("metrics") for output in outputs]  # List[List[Dict[str, str]]]
        timing = self._performance_metrics(metrics, output)

        output.meta_info = {"timing": timing, **outputs[0].meta_info}
        self._print_rollout_completion_summary(
            output,
            progress_desc,
            progress_total,
            validate=bool(prompts.meta_info.get("validate", False)),
        )
        return output

    @staticmethod
    def _align_policy_context_outputs_for_concat(outputs: list[DataProto]) -> None:
        """Make optional policy-context fields consistent before worker output concat."""
        policy_key_fallbacks = {
            "policy_prompts": "prompts",
            "policy_input_ids": "input_ids",
            "policy_attention_mask": "attention_mask",
            "policy_position_ids": "position_ids",
        }
        has_policy_context = any(
            output.batch is not None and any(key in output.batch.keys() for key in policy_key_fallbacks)
            for output in outputs
        )
        if not has_policy_context:
            return

        for output in outputs:
            if output.batch is None:
                continue
            for policy_key, fallback_key in policy_key_fallbacks.items():
                if policy_key not in output.batch.keys() and fallback_key in output.batch.keys():
                    output.batch[policy_key] = output.batch[fallback_key]

        has_policy_mmi = any("policy_multi_modal_inputs" in output.non_tensor_batch for output in outputs)
        if has_policy_mmi:
            for output in outputs:
                if "policy_multi_modal_inputs" in output.non_tensor_batch:
                    continue
                if "multi_modal_inputs" in output.non_tensor_batch:
                    output.non_tensor_batch["policy_multi_modal_inputs"] = output.non_tensor_batch[
                        "multi_modal_inputs"
                    ]
                else:
                    values = np.empty(len(output), dtype=object)
                    values[:] = [{} for _ in range(len(output))]
                    output.non_tensor_batch["policy_multi_modal_inputs"] = values

    @staticmethod
    def _align_reward_extra_outputs_for_concat(outputs: list[DataProto]) -> None:
        """Make reward extra metadata consistent before worker output concat."""
        reward_extra_keys = sorted(
            {
                str(key)
                for output in outputs
                for key in output.meta_info.get("reward_extra_keys", [])
            }
        )
        if not reward_extra_keys:
            return

        default_values = {
            "accuracy_reward": 0.0,
            "acc": 0.0,
            "format_reward": 0.0,
            "beacon_format_reward": 0.0,
            "is_code_response": 0.0,
            "is_plain_text_response": 0.0,
            "code_correct": 0.0,
            "plain_text_correct": 0.0,
            "text_only_violation": 0.0,
        }
        for output in outputs:
            output.meta_info["reward_extra_keys"] = reward_extra_keys
            for key in reward_extra_keys:
                if key in output.non_tensor_batch:
                    continue
                values = np.empty(len(output), dtype=object)
                values[:] = [default_values.get(key) for _ in range(len(output))]
                output.non_tensor_batch[key] = values

    @staticmethod
    def _align_non_tensor_outputs_for_concat(outputs: list[DataProto]) -> None:
        """Fill missing optional non-tensor columns before worker output concat."""
        non_tensor_keys = sorted({key for output in outputs for key in output.non_tensor_batch})
        for output in outputs:
            for key in non_tensor_keys:
                if key in output.non_tensor_batch:
                    continue
                values = np.empty(len(output), dtype=object)
                values[:] = [
                    AgentLoopManager._default_non_tensor_value_for_concat(key) for _ in range(len(output))
                ]
                output.non_tensor_batch[key] = values

    @staticmethod
    def _default_non_tensor_value_for_concat(key: str) -> object:
        if key in {
            "__num_turns__",
            "__num_tool_calls__",
            "__tool_call_clipped_without_answer__",
            "__response_len_clipped_without_answer__",
        }:
            return 0
        if key in {"multi_modal_inputs", "policy_multi_modal_inputs"}:
            return {}
        return None

    async def _render_progress(self, task_id: str, total: int, desc: str, position: int) -> None:
        progress_bar = tqdm(
            total=total,
            desc=desc,
            position=position,
            leave=False,
            dynamic_ncols=True,
            mininterval=1.0,
        )
        displayed = 0
        try:
            while True:
                snapshot = await self.progress_tracker.snapshot.remote(task_id)
                if snapshot is None:
                    break

                for message in snapshot["messages"]:
                    tqdm.write(message)

                completed = int(snapshot["completed"])
                if completed > displayed:
                    progress_bar.update(completed - displayed)
                    displayed = completed

                if snapshot["closed"] and completed >= total:
                    break
                await asyncio.sleep(0.1)
        finally:
            progress_bar.close()

    def _performance_metrics(self, metrics: list[list[dict[str, str]]], output: DataProto) -> dict[str, float]:
        timing = {}
        t_generate_sequences = np.array([metric["generate_sequences"] for chunk in metrics for metric in chunk])
        t_tool_calls = np.array([metric["tool_calls"] for chunk in metrics for metric in chunk])
        t_compute_score = np.array([metric["compute_score"] for chunk in metrics for metric in chunk])
        num_preempted = np.array([metric["num_preempted"] for chunk in metrics for metric in chunk])
        timing["agent_loop/num_preempted/min"] = num_preempted.min()
        timing["agent_loop/num_preempted/max"] = num_preempted.max()
        timing["agent_loop/num_preempted/mean"] = num_preempted.mean()
        timing["agent_loop/generate_sequences/min"] = t_generate_sequences.min()
        timing["agent_loop/generate_sequences/max"] = t_generate_sequences.max()
        timing["agent_loop/generate_sequences/mean"] = t_generate_sequences.mean()
        timing["agent_loop/tool_calls/min"] = t_tool_calls.min()
        timing["agent_loop/tool_calls/max"] = t_tool_calls.max()
        timing["agent_loop/tool_calls/mean"] = t_tool_calls.mean()
        timing["agent_loop/compute_score/min"] = t_compute_score.min()
        timing["agent_loop/compute_score/max"] = t_compute_score.max()
        timing["agent_loop/compute_score/mean"] = t_compute_score.mean()

        # batch sequence generation is bounded by the slowest sample
        slowest = np.argmax(t_generate_sequences + t_tool_calls + t_compute_score)
        prompt_length = output.batch["prompts"].shape[1]
        timing["agent_loop/slowest/generate_sequences"] = t_generate_sequences[slowest]
        timing["agent_loop/slowest/tool_calls"] = t_tool_calls[slowest]
        timing["agent_loop/slowest/compute_score"] = t_compute_score[slowest]
        timing["agent_loop/slowest/num_preempted"] = num_preempted[slowest]

        if "attention_mask" in output.batch:
            attention_mask = output.batch["attention_mask"][slowest]
            timing["agent_loop/slowest/prompt_length"] = attention_mask[:prompt_length].sum().item()
            timing["agent_loop/slowest/response_length"] = attention_mask[prompt_length:].sum().item()

        return timing

    @staticmethod
    def _extra_field_present(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value)
        return True

    @staticmethod
    def _truncate_rollout_debug_text(text: str, max_chars: int = 6000) -> str:
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"

    @staticmethod
    def _non_tensor_value(non_tensor_batch: dict[str, Any], key: str, idx: int) -> Any:
        values = non_tensor_batch.get(key)
        if values is None:
            return None
        try:
            return values[idx]
        except Exception:
            return None

    @staticmethod
    def _collapse_vision_tokens(text: str) -> str:
        def replace_vision_block(match: re.Match) -> str:
            block = match.group(0)
            image_pads = block.count("<|image_pad|>")
            video_pads = block.count("<|video_pad|>")
            parts = []
            if image_pads:
                parts.append(f"image_pad x {image_pads}")
            if video_pads:
                parts.append(f"video_pad x {video_pads}")
            summary = ", ".join(parts) if parts else "vision tokens"
            return f"<|vision_start|><{summary}><|vision_end|>"

        text = re.sub(r"<\|vision_start\|>.*?<\|vision_end\|>", replace_vision_block, text, flags=re.DOTALL)
        text = re.sub(r"(?:<\|image_pad\|>){4,}", lambda m: f"<image_pad x {m.group(0).count('<|image_pad|>')}>", text)
        text = re.sub(r"(?:<\|video_pad\|>){4,}", lambda m: f"<video_pad x {m.group(0).count('<|video_pad|>')}>", text)
        return text

    def _decode_rollout_tokens(self, token_ids: torch.Tensor, mask: torch.Tensor) -> str:
        if token_ids is None or mask is None:
            return ""
        selected = token_ids[mask.to(dtype=torch.bool)]
        if selected.numel() == 0:
            return ""
        ids = selected.detach().cpu().tolist()
        if self.tokenizer is None:
            return f"token_ids={ids[:256]}" + (" ..." if len(ids) > 256 else "")
        return self._collapse_vision_tokens(self.tokenizer.decode(ids, skip_special_tokens=False))

    def _format_timeout_trajectory_sample(self, output: DataProto, idx: int, timeout_kind: str) -> str:
        non_tensor_batch = output.non_tensor_batch if output.non_tensor_batch is not None else {}
        extra_fields = {
            key: self._non_tensor_value(non_tensor_batch, key, idx)
            for key in (
                "raw_prompt",
                "vlmeval_debug_prompt",
                "vlmeval_trace",
                "vlmeval_fallback_answer",
                "vlmeval_image_refs",
            )
        }

        lines = [
            f"local_idx={idx}, sample_index={self._non_tensor_value(non_tensor_batch, 'index', idx)}, "
            f"data_source={self._non_tensor_value(non_tensor_batch, 'data_source', idx)}, timeout_kind={timeout_kind}",
        ]

        for key in ("agent_trajectory_timeout", "vlmeval_generation_timeout", "agent_loop_error"):
            value = self._non_tensor_value(non_tensor_batch, key, idx)
            if self._extra_field_present(value):
                lines.append(f"{key}: {value}")

        debug_text = _format_vlmeval_debug_output(extra_fields)
        if debug_text:
            lines.append(debug_text)
        elif output.batch is not None and "prompts" in output.batch and "attention_mask" in output.batch:
            prompt_length = output.batch["prompts"].shape[1]
            prompt_text = self._decode_rollout_tokens(
                output.batch["prompts"][idx],
                output.batch["attention_mask"][idx, :prompt_length],
            )
            if prompt_text:
                lines.append("Prompt:")
                lines.append(prompt_text)

        if (
            output.batch is not None
            and "prompts" in output.batch
            and "responses" in output.batch
            and "attention_mask" in output.batch
        ):
            prompt_length = output.batch["prompts"].shape[1]
            response_attention_mask = output.batch["attention_mask"][idx, prompt_length:]
            response_text = self._decode_rollout_tokens(output.batch["responses"][idx], response_attention_mask)
            generated_tokens = int(output.batch["response_mask"][idx].sum().item()) if "response_mask" in output.batch else 0
            context_tokens = int(response_attention_mask.sum().item())
            lines.append(f"Saved partial response/context: generated_tokens={generated_tokens}, context_tokens={context_tokens}")
            lines.append(response_text or "<empty>")

        return self._truncate_rollout_debug_text("\n".join(lines).strip())

    def _print_timeout_trajectory_samples(self, output: DataProto, timeout_mask: np.ndarray, limit: int = 3) -> None:
        if not timeout_mask.any():
            return
        non_tensor_batch = output.non_tensor_batch if output.non_tensor_batch is not None else {}
        trajectory_timeout_values = non_tensor_batch.get("agent_trajectory_timeout")
        generation_timeout_values = non_tensor_batch.get("vlmeval_generation_timeout")
        printed = 0
        for idx in np.flatnonzero(timeout_mask):
            if printed >= limit:
                break
            has_trajectory_timeout = trajectory_timeout_values is not None and self._extra_field_present(
                trajectory_timeout_values[idx]
            )
            has_generation_timeout = generation_timeout_values is not None and self._extra_field_present(
                generation_timeout_values[idx]
            )
            timeout_kind = "trajectory_timeout" if has_trajectory_timeout else "generation_timeout"
            if has_trajectory_timeout and has_generation_timeout:
                timeout_kind = "trajectory_timeout,generation_timeout"
            print(
                f"\n=== Train Rollout Timeout Trajectory {printed + 1}/{min(limit, int(timeout_mask.sum()))} ===\n"
                f"{self._format_timeout_trajectory_sample(output, int(idx), timeout_kind)}\n",
                flush=True,
            )
            printed += 1

    def _print_rollout_completion_summary(
        self, output: DataProto, desc: str, expected_total: int, *, validate: bool = False
    ) -> None:
        returned = len(output)
        non_tensor_batch = output.non_tensor_batch if output.non_tensor_batch is not None else {}

        def field_mask(key: str) -> np.ndarray:
            values = non_tensor_batch.get(key)
            if values is None:
                return np.zeros(returned, dtype=bool)
            return np.array([self._extra_field_present(value) for value in values], dtype=bool)

        agent_error_mask = field_mask("agent_loop_error")
        trajectory_timeout_mask = field_mask("agent_trajectory_timeout")
        generation_timeout_mask = field_mask("vlmeval_generation_timeout")
        failure_mask = agent_error_mask | trajectory_timeout_mask | generation_timeout_mask
        timeout_mask = trajectory_timeout_mask | generation_timeout_mask
        success = int(returned - failure_mask.sum())
        summary_fields = [
            f"{desc} returned={returned}/{expected_total}",
            f"success={success}",
            f"failed={int(failure_mask.sum())}",
            f"agent_loop_error={int(agent_error_mask.sum())}",
            f"trajectory_timeout={int(trajectory_timeout_mask.sum())}",
            f"generation_timeout={int(generation_timeout_mask.sum())}",
        ]
        if desc == "Hinted Rollout":
            pad_size = int(output.meta_info.get("rollout_pad_size", max(0, returned - expected_total)))
            real_total = int(output.meta_info.get("rollout_real_total", max(0, returned - pad_size)))
            real_total = max(0, min(real_total, returned))
            summary_fields.append(f"pad={pad_size}")
            if "uid" in non_tensor_batch and "acc" in non_tensor_batch:
                uids = np.asarray(non_tensor_batch["uid"], dtype=object).reshape(-1)[:real_total]
                acc = np.asarray(non_tensor_batch["acc"], dtype=np.float32).reshape(-1)[:real_total]
                if uids.size == acc.size:
                    group_correct = {}
                    for uid, acc_value in zip(uids, acc, strict=True):
                        uid = str(uid)
                        group_correct[uid] = group_correct.get(uid, False) or bool(acc_value > 0.0)
                    summary_fields.append(
                        f"groups_with_correct={sum(group_correct.values())}/{len(group_correct)}"
                    )
        print(
            "[agent_rollout_summary] " + ", ".join(summary_fields),
            flush=True,
        )
        if not validate:
            self._print_timeout_trajectory_samples(output, timeout_mask)

    @auto_await
    async def clear_kv_cache(self):
        """Clear all rollout kv cache, but don`t sleep."""
        await asyncio.gather(*[replica.clear_kv_cache() for replica in self.rollout_replicas])

    @auto_await
    async def start_profile(self, **kwargs):
        """Start profiling on all rollout replicas."""
        await asyncio.gather(*[replica.start_profile(**kwargs) for replica in self.rollout_replicas])

    @auto_await
    async def stop_profile(self):
        """Stop profiling on all rollout replicas."""
        await asyncio.gather(*[replica.stop_profile() for replica in self.rollout_replicas])
