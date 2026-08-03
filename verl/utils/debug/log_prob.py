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

import json
import os
import time
from typing import Any, Optional, Union

import numpy as np
import torch


def _env_flag(name: str, default: str = "0") -> bool:
    value = os.getenv(name, default)
    return value.strip().lower() not in ("", "0", "false", "no", "off")


def log_prob_debug_enabled() -> bool:
    return _env_flag("VERL_DEBUG_LOG_PROB")


def _rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))


def log_prob_debug_should_print() -> bool:
    if not log_prob_debug_enabled():
        return False
    rank, _ = _rank_world()
    ranks = os.getenv("VERL_DEBUG_LOG_PROB_RANKS", "0").strip().lower()
    if ranks in ("", "all", "*"):
        return True
    allowed = set()
    for item in ranks.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            allowed.add(int(item))
        except ValueError:
            continue
    return rank in allowed


def log_prob_debug_max_micro_batches() -> int:
    try:
        return max(int(os.getenv("VERL_DEBUG_LOG_PROB_MAX_MICRO_BATCH_LOGS", "8")), 0)
    except ValueError:
        return 8


def _tensor_shape(value: torch.Tensor) -> Union[list[int], str]:
    if value.is_nested:
        return "nested"
    return [int(dim) for dim in value.shape]


def _stats_from_tensor(values: torch.Tensor) -> dict[str, float]:
    flat = values.detach().float().reshape(-1)
    if flat.numel() == 0:
        return {"min": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    flat_cpu = flat.cpu()
    return {
        "min": float(torch.min(flat_cpu).item()),
        "mean": float(torch.mean(flat_cpu).item()),
        "p95": float(torch.quantile(flat_cpu, 0.95).item()),
        "max": float(torch.max(flat_cpu).item()),
    }


def _token_lens(mask: torch.Tensor) -> Optional[torch.Tensor]:
    if not isinstance(mask, torch.Tensor):
        return None
    if mask.is_nested:
        return mask.offsets().diff()
    if mask.ndim == 0:
        return mask.reshape(1)
    return mask.reshape(mask.shape[0], -1).sum(dim=-1)


def _get_tensor(data: Any, key: str) -> Optional[torch.Tensor]:
    batch = getattr(data, "batch", None)
    if batch is not None and key in batch:
        value = batch[key]
        return value if isinstance(value, torch.Tensor) else None
    try:
        value = data.get(key, None)
    except (AttributeError, KeyError, TypeError):
        return None
    return value if isinstance(value, torch.Tensor) else None


def _data_len(data: Any) -> Optional[int]:
    try:
        return int(len(data))
    except TypeError:
        batch_size = getattr(data, "batch_size", None)
        if batch_size:
            return int(batch_size[0])
    return None


def batch_debug_summary(data: Optional[Any]) -> dict[str, Any]:
    if data is None:
        return {}

    summary: dict[str, Any] = {}
    batch_size = _data_len(data)
    if batch_size is not None:
        summary["batch_size"] = batch_size

    for key in ("input_ids", "attention_mask", "position_ids", "prompts", "responses", "response_mask"):
        tensor = _get_tensor(data, key)
        if tensor is not None:
            summary[f"{key}_shape"] = _tensor_shape(tensor)

    attention_mask = _get_tensor(data, "attention_mask")
    token_lens = _token_lens(attention_mask) if attention_mask is not None else None
    if token_lens is not None:
        summary["total_tokens"] = _stats_from_tensor(token_lens)
        summary["total_tokens_sum"] = float(token_lens.detach().float().sum().cpu().item())

    response_mask = _get_tensor(data, "response_mask")
    response_lens = _token_lens(response_mask) if response_mask is not None else None
    if response_lens is not None:
        summary["response_tokens"] = _stats_from_tensor(response_lens)
        summary["response_tokens_sum"] = float(response_lens.detach().float().sum().cpu().item())

    return summary


def _sanitize(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.detach().cpu().item())
        return {"shape": _tensor_shape(value), "stats": _stats_from_tensor(value)}
    if isinstance(value, np.ndarray):
        if value.size <= 16:
            return [_sanitize(item) for item in value.reshape(-1).tolist()]
        return {
            "shape": list(value.shape),
            "sample": [_sanitize(item) for item in value.reshape(-1)[:16].tolist()],
        }
    if isinstance(value, np.generic):
        return _sanitize(value.item())
    if isinstance(value, dict):
        return {str(key): _sanitize(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def write_debug_jsonl(event: str, payload: dict[str, Any], *, env_flag: str = "VERL_DEBUG_LOG_TO_FILE") -> None:
    if not _env_flag(env_flag):
        return
    rank, world_size = _rank_world()
    log_dir = os.getenv("VERL_DEBUG_LOG_DIR", "custom_examples/debug_log")
    try:
        os.makedirs(log_dir, exist_ok=True)
        enriched = {
            "event": event,
            "rank": rank,
            "world_size": world_size,
            "pid": os.getpid(),
            "time": round(time.time(), 6),
        }
        enriched.update(_sanitize(payload))
        path = os.path.join(log_dir, f"{event}_rank{rank}_pid{os.getpid()}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(enriched, ensure_ascii=False, sort_keys=True) + "\n")
    except Exception as exc:
        print(f"[debug_jsonl_write_failed] event={event} error={exc!r}", flush=True)


def micro_batch_plan_summary(micro_batches: list[Any], max_items: Optional[int] = None) -> list[dict[str, Any]]:
    if max_items is None:
        max_items = log_prob_debug_max_micro_batches()
    summaries = []
    for idx, micro_batch in enumerate(micro_batches[:max_items]):
        item = batch_debug_summary(micro_batch)
        item["micro_batch_idx"] = idx
        summaries.append(item)
    return summaries


def print_log_prob_debug(stage: str, data: Optional[Any] = None, extra: Optional[dict[str, Any]] = None) -> None:
    if not log_prob_debug_should_print():
        return
    rank, world_size = _rank_world()
    payload: dict[str, Any] = {
        "stage": stage,
        "rank": rank,
        "world_size": world_size,
        "pid": os.getpid(),
        "time": round(time.time(), 3),
    }
    payload.update(batch_debug_summary(data))
    if extra:
        payload.update(_sanitize(extra))
    print(f"[log_prob_debug] {payload}", flush=True)
