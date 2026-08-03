# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Qwen-agent dataset adapter for verl RLHF training.

The qwen_agent data loader owns source-specific parsing. This module only maps
its normalized ``image/question/answer/id`` samples to verl's RLHF schema.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
from typing import Any

import datasets
import numpy as np
from omegaconf import DictConfig, ListConfig
from tqdm import tqdm

from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.dataset.sandbox_dataset_processors import _normalize_image_for_verl

try:
    from qwen_agent.utils.data_loader import load_samples
except ImportError:
    from custom_examples.dataset_examples.all_dataloader import load_samples

logger = logging.getLogger(__name__)

# Local dataset and cache roots. Set these environment variables to real paths.
_BEACON_DATA_ROOT = Path(os.environ.get("BEACON_DATA_ROOT", "/path/to/datasets"))
_VLMEVAL_LMU_DATA_ROOT = Path(os.environ.get("LMUData", "/path/to/LMUData"))
_VLMEVAL_HF_HUB_CACHE = Path(
    os.environ.get(
        "HF_HUB_CACHE",
        os.environ.get("HUGGINGFACE_HUB_CACHE", "/path/to/huggingface/hub"),
    )
)
_SUPP_ID_ROOT = Path(os.environ.get("BEACON_SUPP_ID_ROOT", "/path/to/Beacon/RL/supp"))
VLMEVAL_SUPP_DATASETS = (
    "HRBench8K",
    "MME-RealWorld",
    "Dynamath",
)

DATASET_PATHS = {
    "MUIRBENCH": str(_BEACON_DATA_ROOT / "MUIRBENCH/data"),
    "HRScene": str(_BEACON_DATA_ROOT / "HRScene"),
    "MMMU": str(_BEACON_DATA_ROOT / "MMMU"),
    "Geometry3K": str(_BEACON_DATA_ROOT / "geometry3k/data/train-00000-of-00001.parquet"),
    "AgentVista": str(_BEACON_DATA_ROOT / "AgentVista/data"),
    "CVBench": str(_BEACON_DATA_ROOT / "CV-Bench"),
    "OlympiadBench": str(_BEACON_DATA_ROOT / "OlympiadBench/OlympiadBench"),
    "GameQA-5K": str(_BEACON_DATA_ROOT / "GameQA-5K/GameQA_RL_5k.json"),
    "Vero_chart_ocr": str(_BEACON_DATA_ROOT / "Vero-600k"),
    "Vero_counting_grounding": str(_BEACON_DATA_ROOT / "Vero-600k"),
    "Vero_knowledge_recognition": str(_BEACON_DATA_ROOT / "Vero-600k"),
    "Vero_spatial_action": str(_BEACON_DATA_ROOT / "Vero-600k"),
    "Vero_stem": str(_BEACON_DATA_ROOT / "Vero-600k"),
    "HRBench8K": str(_VLMEVAL_LMU_DATA_ROOT / "HRBench8K.tsv"),
    "MME-RealWorld": "hf-dataset://yifanzhang114/MME-RealWorld-Base64",
    "Dynamath": str(_VLMEVAL_LMU_DATA_ROOT / "DynaMath.tsv"),
}

_DEFAULT_RAW_DATA_SOURCE = "DigitalLearningGmbH/MATH-lighteval"
_CACHE_LAYOUT_VERSION = "two_level_v1"
_PER_DATASET_RAW_INDEX_COLUMN = "__qwen_agent_raw_index"
_RAW_NUM_ROWS_FILENAME = "_raw_num_rows.txt"


class QwenAgentDataset(RLHFDataset):
    """Load qwen-agent samples and expose them through verl's RLHF Dataset API.

    In trainer configs, set this class as ``data.custom_cls`` and use dataset
    names in ``data.train_files`` / ``data.val_files``:

    ``data.train_files='["Vero_stem"]'``
    """

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer,
        config: DictConfig,
        processor=None,
        max_samples: int = -1,
        is_train: bool = True,
    ):
        self.qwen_agent_input_files = _as_list(data_files)
        self.qwen_agent_dataset_names = _resolve_dataset_names(self.qwen_agent_input_files, config)
        self.qwen_agent_is_train = bool(is_train)
        super().__init__(
            data_files=data_files,
            tokenizer=tokenizer,
            processor=processor,
            config=config,
            max_samples=max_samples,
        )

    def _download(self, use_origin_parquet=False):
        del use_origin_parquet
        self.data_files = copy.deepcopy(self.qwen_agent_input_files)

    def _read_files_and_tokenize(self):
        dataset_specs = list(_iter_dataset_specs(self.qwen_agent_input_files, self.qwen_agent_dataset_names))
        cache_path = _dataset_cache_path(
            config=self.config,
            dataset_specs=dataset_specs,
            tokenizer=self.tokenizer,
            processor=self.processor,
            max_samples=self.max_samples,
            shuffle=self.shuffle,
            seed=self.seed,
            max_prompt_length=self.max_prompt_length,
            image_patch_size=self.image_patch_size,
            filter_overlong_prompts=self.filter_overlong_prompts,
            is_train=self.qwen_agent_is_train,
        )
        if cache_path is not None:
            print(f"[QwenAgentDataset] filtered dataset cache path: {cache_path}")
        if cache_path is not None and cache_path.exists():
            print(f"[QwenAgentDataset] loading filtered dataset cache from {cache_path}")
            self.dataframe = datasets.load_from_disk(str(cache_path))
            print(f"[QwenAgentDataset] loaded filtered dataset cache len={len(self.dataframe)}")
            if _config_bool(self.config, "qwen_agent_select_max_samples_after_cache", False):
                self.dataframe = _select_max_samples(
                    self.dataframe,
                    max_samples=self.max_samples,
                    shuffle=self.shuffle,
                    seed=self.seed,
                )
            _export_dataset_if_requested(self.dataframe, self.config, is_train=self.qwen_agent_is_train)
            return
        if cache_path is not None:
            print(f"[QwenAgentDataset] filtered dataset cache miss: {cache_path}")

        print(
            f"[QwenAgentDataset] resolving per-dataset filtered caches for {len(dataset_specs)} dataset(s): "
            f"{[name for name, _ in dataset_specs]}"
        )
        dataset_states = []
        for dataset_name, file_path in tqdm(
            dataset_specs,
            desc="[QwenAgentDataset] per-dataset caches",
            dynamic_ncols=True,
        ):
            dataframe, raw_num_rows = self._load_or_build_per_dataset_cache(dataset_name, file_path)
            raw_indices = (
                np.asarray(dataframe[_PER_DATASET_RAW_INDEX_COLUMN], dtype=np.int64).reshape(-1)
                if len(dataframe) > 0
                else np.asarray([], dtype=np.int64)
            )
            dataset_states.append(
                {
                    "dataset_name": dataset_name,
                    "dataframe": dataframe,
                    "raw_num_rows": raw_num_rows,
                    "position_by_raw_index": {
                        int(raw_index): position for position, raw_index in enumerate(raw_indices.tolist())
                    },
                }
            )

        raw_refs = _preselect_raw_refs(dataset_specs, dataset_states, self.config)

        holdout_enabled = _config_bool(self.config, "qwen_agent_validation_holdout", False)
        if not holdout_enabled:
            raw_refs = _select_max_refs(
                raw_refs,
                max_samples=self.max_samples,
                shuffle=self.shuffle,
                seed=self.seed,
            )

        filtered_refs = [
            ref
            for ref in raw_refs
            if ref[1] in dataset_states[ref[0]]["position_by_raw_index"]
        ]
        print(
            "[QwenAgentDataset] combined per-dataset filtered caches "
            f"raw_candidates={len(raw_refs)} filtered={len(filtered_refs)}"
        )
        if holdout_enabled:
            filtered_refs = _apply_validation_holdout_refs(
                filtered_refs,
                config=self.config,
                is_train=self.qwen_agent_is_train,
            )
            filtered_refs = _select_max_refs(
                filtered_refs,
                max_samples=self.max_samples,
                shuffle=self.shuffle,
                seed=self.seed,
            )

        records: list[dict[str, Any]] = []
        for dataset_index, raw_index, combined_index in filtered_refs:
            state = dataset_states[dataset_index]
            position = state["position_by_raw_index"][raw_index]
            record = dict(state["dataframe"][position])
            record.pop(_PER_DATASET_RAW_INDEX_COLUMN, None)
            extra_info = dict(record.get("extra_info") or {})
            extra_info["index"] = combined_index
            record["extra_info"] = extra_info
            records.append(record)

        print(f"[QwenAgentDataset] Dataset.from_list combined start records={len(records)}")
        self.dataframe = datasets.Dataset.from_list(records)
        print(f"dataset len: {len(self.dataframe)}")
        min_filtered_count = int(_config_get(self.config, "qwen_agent_min_filtered_count", 0) or 0)
        if min_filtered_count > 0 and len(self.dataframe) < min_filtered_count:
            raise ValueError(
                "QwenAgentDataset filtered sample count is smaller than required: "
                f"filtered={len(self.dataframe)} required={min_filtered_count}. "
                "Increase data.qwen_agent_raw_preselect_count."
            )
        if cache_path is not None and not _config_bool(self.config, "qwen_agent_cache_read_only", False):
            _save_dataset_cache(
                self.dataframe,
                cache_path,
                rows_per_shard=int(_config_get(self.config, "qwen_agent_cache_rows_per_shard", 32) or 32),
                writer_batch_size=int(_config_get(self.config, "qwen_agent_cache_writer_batch_size", 32) or 32),
            )
        elif cache_path is not None:
            print(f"[QwenAgentDataset] cache read-only enabled; skip saving filtered dataset to {cache_path}")
        _export_dataset_if_requested(self.dataframe, self.config, is_train=self.qwen_agent_is_train)

    def _load_or_build_per_dataset_cache(self, dataset_name: str, file_path: str):
        cache_path = _per_dataset_cache_path(
            config=self.config,
            dataset_name=dataset_name,
            file_path=file_path,
            tokenizer=self.tokenizer,
            processor=self.processor,
            max_prompt_length=self.max_prompt_length,
            image_patch_size=self.image_patch_size,
            filter_overlong_prompts=self.filter_overlong_prompts,
        )
        if cache_path is not None:
            print(f"[QwenAgentDataset] per-dataset cache path dataset={dataset_name}: {cache_path}")
        if cache_path is not None and cache_path.exists():
            raw_count_path = cache_path / _RAW_NUM_ROWS_FILENAME
            if raw_count_path.is_file():
                try:
                    raw_num_rows = int(raw_count_path.read_text(encoding="utf-8").strip())
                    dataframe = datasets.load_from_disk(str(cache_path))
                except (OSError, TypeError, ValueError):
                    logger.warning("Failed to load per-dataset cache metadata for dataset=%s", dataset_name)
                else:
                    if _PER_DATASET_RAW_INDEX_COLUMN in dataframe.column_names:
                        print(
                            "[QwenAgentDataset] per-dataset cache hit "
                            f"dataset={dataset_name} raw={raw_num_rows} filtered={len(dataframe)}"
                        )
                        return dataframe, raw_num_rows
            print(
                "[QwenAgentDataset] per-dataset cache incomplete; rebuilding "
                f"dataset={dataset_name} path={cache_path}"
            )

        spec_ids = _resolve_spec_ids(self.config, dataset_name)
        spec_ids = _combine_spec_ids(spec_ids, _resolve_additional_spec_ids(self.config, dataset_name))
        print(f"[QwenAgentDataset] load_samples start dataset={dataset_name} file={file_path} spec_ids={spec_ids}")
        samples = load_samples(file_path=file_path, dataset_name=dataset_name, spec_ids=spec_ids)
        raw_num_rows = len(samples)
        print(f"[QwenAgentDataset] load_samples done dataset={dataset_name} samples={raw_num_rows}")

        records = []
        source_dir = _source_dir_for(file_path)
        for raw_index, sample in enumerate(
            tqdm(samples, desc=f"[QwenAgentDataset] build {dataset_name}", dynamic_ncols=True)
        ):
            record = _build_verl_rlhf_example(
                sample=sample,
                idx=raw_index,
                dataset_name=dataset_name,
                source_dir=source_dir,
                config=self.config,
            )
            record[_PER_DATASET_RAW_INDEX_COLUMN] = raw_index
            records.append(record)

        dataframe = datasets.Dataset.from_list(records)
        if len(dataframe) > 0:
            print(f"[QwenAgentDataset] per-dataset prompt filter start dataset={dataset_name} rows={len(dataframe)}")
            dataframe = self.maybe_filter_out_long_prompts(
                dataframe,
                writer_batch_size=int(
                    _config_get(self.config, "qwen_agent_filter_writer_batch_size", 32) or 32
                ),
            )
        print(
            "[QwenAgentDataset] per-dataset prompt filter done "
            f"dataset={dataset_name} raw={raw_num_rows} filtered={len(dataframe)}"
        )

        if cache_path is not None and not _config_bool(self.config, "qwen_agent_cache_read_only", False):
            _save_dataset_cache(
                dataframe,
                cache_path,
                rows_per_shard=int(_config_get(self.config, "qwen_agent_cache_rows_per_shard", 32) or 32),
                writer_batch_size=int(_config_get(self.config, "qwen_agent_cache_writer_batch_size", 32) or 32),
                metadata={_RAW_NUM_ROWS_FILENAME: raw_num_rows},
            )
        elif cache_path is not None:
            print(
                "[QwenAgentDataset] cache read-only enabled; skip saving per-dataset cache "
                f"dataset={dataset_name} path={cache_path}"
            )
        return dataframe, raw_num_rows

    def _build_messages(self, example: dict, key: str):
        return RLHFDataset._build_messages(self, example, key)

    def split(self, num_splits: int):
        if not isinstance(num_splits, int) or num_splits <= 0:
            raise ValueError(f"num_splits must be a positive integer, got {num_splits}")
        if not hasattr(self, "dataframe") or self.dataframe is None:
            raise ValueError("dataframe not found in QwenAgentDataset")

        total_samples = len(self.dataframe)
        print(f"total_samples: {total_samples}")
        if total_samples == 0:
            raise ValueError("Cannot split an empty dataset")
        if total_samples % num_splits != 0:
            dropped = total_samples % num_splits
            total_samples -= dropped
            logging.warning("Dropping %s samples, effective samples: %s", dropped, total_samples)

        split_size = total_samples // num_splits
        splits = []
        for split_idx in range(num_splits):
            start_idx = split_idx * split_size
            end_idx = (split_idx + 1) * split_size if split_idx < num_splits - 1 else total_samples
            split_dataset = copy.copy(self)
            split_dataset.dataframe = self.dataframe.select(range(start_idx, end_idx))
            split_dataset.serialize_dataset = self.serialize_dataset
            splits.append(split_dataset)
        return splits


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, ListConfig):
        return list(value)
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _config_get(config: DictConfig, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    return config.get(key, default)


def _config_bool(config: DictConfig, key: str, default: bool = False) -> bool:
    value = _config_get(config, key, default)
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _preselect_raw_samples(raw_groups: list[dict[str, Any]], config: DictConfig) -> list[dict[str, Any]]:
    target_count = int(_config_get(config, "qwen_agent_raw_preselect_count", 0) or 0)
    seed = int(_config_get(config, "qwen_agent_raw_preselect_seed", _config_get(config, "seed", 42)) or 0)
    total = sum(len(group["samples"]) for group in raw_groups)
    if target_count <= 0 or target_count >= total:
        print(f"[QwenAgentDataset] raw preselect disabled or covers all samples: selected={total} total={total}")
        return [
            {
                "dataset_name": group["dataset_name"],
                "file_path": group["file_path"],
                "source_dir": group["source_dir"],
                "sample_index": sample_index,
                "sample": sample,
            }
            for group in raw_groups
            for sample_index, sample in enumerate(group["samples"])
        ]

    nonempty_groups = [group for group in raw_groups if len(group["samples"]) > 0]
    rng = np.random.default_rng(seed)
    selected_counts = {group["dataset_name"]: 0 for group in nonempty_groups}

    base_quota = target_count // max(1, len(nonempty_groups))
    for group in nonempty_groups:
        selected_counts[group["dataset_name"]] = min(base_quota, len(group["samples"]))

    remaining = target_count - sum(selected_counts.values())
    while remaining > 0:
        available = [
            group
            for group in nonempty_groups
            if selected_counts[group["dataset_name"]] < len(group["samples"])
        ]
        if not available:
            break
        for idx in rng.permutation(len(available)):
            if remaining <= 0:
                break
            group = available[int(idx)]
            selected_counts[group["dataset_name"]] += 1
            remaining -= 1

    selected: list[dict[str, Any]] = []
    for group in nonempty_groups:
        dataset_name = group["dataset_name"]
        count = selected_counts[dataset_name]
        if count <= 0:
            continue
        indices = rng.choice(len(group["samples"]), size=count, replace=False)
        for sample_index in sorted(int(index) for index in indices):
            selected.append(
                {
                    "dataset_name": dataset_name,
                    "file_path": group["file_path"],
                    "source_dir": group["source_dir"],
                    "sample_index": sample_index,
                    "sample": group["samples"][sample_index],
                }
            )

    print(
        "[QwenAgentDataset] raw preselect "
        f"selected={len(selected)} total={total} target={target_count} seed={seed} "
        f"by_dataset={selected_counts}"
    )
    return selected


def _preselect_raw_refs(
    dataset_specs: list[tuple[str, str]],
    dataset_states: list[dict[str, Any]],
    config: DictConfig,
) -> list[tuple[int, int, int]]:
    target_count = int(_config_get(config, "qwen_agent_raw_preselect_count", 0) or 0)
    seed = int(_config_get(config, "qwen_agent_raw_preselect_seed", _config_get(config, "seed", 42)) or 0)
    raw_counts = [int(state["raw_num_rows"]) for state in dataset_states]
    total = sum(raw_counts)

    if target_count <= 0 or target_count >= total:
        selected_by_dataset = [list(range(raw_count)) for raw_count in raw_counts]
        print(f"[QwenAgentDataset] raw preselect disabled or covers all samples: selected={total} total={total}")
    else:
        nonempty_indices = [index for index, raw_count in enumerate(raw_counts) if raw_count > 0]
        rng = np.random.default_rng(seed)
        selected_counts = [0] * len(dataset_states)
        base_quota = target_count // max(1, len(nonempty_indices))
        for dataset_index in nonempty_indices:
            selected_counts[dataset_index] = min(base_quota, raw_counts[dataset_index])

        remaining = target_count - sum(selected_counts)
        while remaining > 0:
            available = [
                dataset_index
                for dataset_index in nonempty_indices
                if selected_counts[dataset_index] < raw_counts[dataset_index]
            ]
            if not available:
                break
            for available_index in rng.permutation(len(available)):
                if remaining <= 0:
                    break
                dataset_index = available[int(available_index)]
                selected_counts[dataset_index] += 1
                remaining -= 1

        selected_by_dataset = []
        for dataset_index, raw_count in enumerate(raw_counts):
            count = selected_counts[dataset_index]
            if count <= 0:
                selected_by_dataset.append([])
                continue
            indices = rng.choice(raw_count, size=count, replace=False)
            selected_by_dataset.append(sorted(int(index) for index in indices))

        counts_by_name = {
            dataset_specs[index][0]: selected_counts[index] for index in range(len(dataset_specs))
        }
        print(
            "[QwenAgentDataset] raw preselect "
            f"selected={sum(selected_counts)} total={total} target={target_count} seed={seed} "
            f"by_dataset={counts_by_name}"
        )

    refs = []
    for dataset_index, raw_indices in enumerate(selected_by_dataset):
        for raw_index in raw_indices:
            refs.append((dataset_index, raw_index, len(refs)))
    return refs


def _select_max_refs(
    refs: list[tuple[int, int, int]],
    *,
    max_samples: int,
    shuffle: bool,
    seed: int | None,
) -> list[tuple[int, int, int]]:
    total = len(refs)
    if max_samples <= 0 or max_samples >= total:
        return refs
    if shuffle:
        rngs_args = (seed,) if seed is not None else ()
        rng = np.random.default_rng(*rngs_args)
        indices = rng.choice(total, size=max_samples, replace=False)
    else:
        indices = np.arange(max_samples)
    print(f"selected {max_samples} samples out of {total}")
    return [refs[int(index)] for index in indices]


def _apply_validation_holdout_refs(
    refs: list[tuple[int, int, int]],
    *,
    config: DictConfig,
    is_train: bool,
) -> list[tuple[int, int, int]]:
    if not _config_bool(config, "qwen_agent_validation_holdout", False) or not refs:
        return refs

    holdout_size = int(
        _config_get(config, "qwen_agent_validation_holdout_size", _config_get(config, "val_max_samples", 0)) or 0
    )
    if holdout_size <= 0:
        raise ValueError("data.qwen_agent_validation_holdout_size must be positive when holdout split is enabled.")
    holdout_size = min(holdout_size, len(refs))

    seed = _config_get(config, "qwen_agent_validation_holdout_seed", _config_get(config, "seed", 42))
    rng = np.random.default_rng(int(seed) if seed is not None else None)
    holdout_indices = np.sort(rng.choice(len(refs), size=holdout_size, replace=False).astype(np.int64))
    if is_train:
        mask = np.ones(len(refs), dtype=bool)
        mask[holdout_indices] = False
        selected_indices = np.nonzero(mask)[0]
        split_name = "train"
    else:
        selected_indices = holdout_indices
        split_name = "val"

    print(
        "[QwenAgentDataset] validation holdout split "
        f"role={split_name} selected={len(selected_indices)} holdout_size={holdout_size} total={len(refs)}"
    )
    return [refs[int(index)] for index in selected_indices]


def _dataset_spec_cache_identity(config: DictConfig, dataset_name: str, file_path: str) -> dict[str, Any]:
    return {
        "dataset_name": dataset_name,
        "file_path": str(file_path),
        "spec_ids": _spec_ids_fingerprint(_resolve_spec_ids(config, dataset_name)),
        "additional_spec_ids": [
            _spec_ids_fingerprint(spec_ids)
            for spec_ids in _resolve_additional_spec_ids(config, dataset_name)
        ],
    }


def _filter_cache_identity(
    *,
    config: DictConfig,
    tokenizer: Any,
    processor: Any,
    max_prompt_length: int,
    image_patch_size: int,
    filter_overlong_prompts: bool,
) -> dict[str, Any]:
    return {
        "filter_overlong_prompts": bool(filter_overlong_prompts),
        "max_prompt_length": max_prompt_length,
        "image_patch_size": image_patch_size,
        "raw_dataset_max_pixels": _config_get(config, "raw_dataset_max_pixels", None),
        "prompt_key": _config_get(config, "prompt_key", "prompt"),
        "image_key": _config_get(config, "image_key", "images"),
        "video_key": _config_get(config, "video_key", "videos"),
        "tokenizer": _config_get(config, "qwen_agent_cache_key_tokenizer", _component_fingerprint(tokenizer)),
        "processor": _config_get(config, "qwen_agent_cache_key_processor", _component_fingerprint(processor)),
        "apply_chat_template_kwargs": _to_plain(_config_get(config, "apply_chat_template_kwargs", {})),
        "tool_config": _spec_ids_fingerprint(_config_get(config, "tool_config_path", None)),
        "qwen_agent_agent_name": _config_get(
            config,
            "qwen_agent_agent_name",
            _config_get(config, "raw_dataset_agent_name", "vlmeval_code_sandbox"),
        ),
        "qwen_agent_data_source": _config_get(config, "qwen_agent_data_source", None),
        "raw_dataset_data_source": _config_get(config, "raw_dataset_data_source", None),
        "qwen_agent_ability": _config_get(config, "qwen_agent_ability", "math"),
    }


def _cache_root(config: DictConfig) -> Path | None:
    if not _config_bool(config, "qwen_agent_cache_filtered", False):
        return None
    return Path(
        str(
            _config_get(
                config,
                "qwen_agent_cache_dir",
                Path(_config_get(config, "cache_dir", "~/.cache/verl/rlhf")) / "qwen_agent_filtered",
            )
        )
    ).expanduser()


def _per_dataset_cache_path(
    *,
    config: DictConfig,
    dataset_name: str,
    file_path: str,
    tokenizer: Any,
    processor: Any,
    max_prompt_length: int,
    image_patch_size: int,
    filter_overlong_prompts: bool,
) -> Path | None:
    cache_root = _cache_root(config)
    if cache_root is None:
        return None
    payload = {
        "layout": _CACHE_LAYOUT_VERSION,
        "version": str(_config_get(config, "qwen_agent_cache_version", "v1")),
        "per_dataset_version": str(_config_get(config, "qwen_agent_per_dataset_cache_version", "v1")),
        "dataset_spec": _dataset_spec_cache_identity(config, dataset_name, file_path),
        **_filter_cache_identity(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            max_prompt_length=max_prompt_length,
            image_patch_size=image_patch_size,
            filter_overlong_prompts=filter_overlong_prompts,
        ),
    }
    cache_key = hashlib.sha256(json.dumps(_to_plain(payload), sort_keys=True).encode("utf-8")).hexdigest()
    safe_dataset_name = "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "_"
        for character in dataset_name
    )
    return cache_root / "per_dataset" / safe_dataset_name / cache_key


def _dataset_cache_path(
    *,
    config: DictConfig,
    dataset_specs: list[tuple[str, str]],
    tokenizer: Any,
    processor: Any,
    max_samples: int,
    shuffle: bool,
    seed: int | None,
    max_prompt_length: int,
    image_patch_size: int,
    filter_overlong_prompts: bool,
    is_train: bool,
) -> Path | None:
    cache_root = _cache_root(config)
    if cache_root is None:
        return None

    payload = {
        "layout": _CACHE_LAYOUT_VERSION,
        "version": str(_config_get(config, "qwen_agent_cache_version", "v1")),
        "dataset_specs": [
            _dataset_spec_cache_identity(config, dataset_name, file_path)
            for dataset_name, file_path in dataset_specs
        ],
        "max_samples": _config_get(config, "qwen_agent_cache_key_max_samples", max_samples),
        "shuffle": bool(shuffle),
        "seed": _config_get(config, "qwen_agent_cache_key_seed", seed),
        "raw_preselect_count": _config_get(config, "qwen_agent_raw_preselect_count", None),
        "raw_preselect_seed": _config_get(config, "qwen_agent_raw_preselect_seed", None),
        **_filter_cache_identity(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            max_prompt_length=max_prompt_length,
            image_patch_size=image_patch_size,
            filter_overlong_prompts=filter_overlong_prompts,
        ),
        "split_role": str(
            _config_get(config, "qwen_agent_cache_key_split_role", "train" if is_train else "val")
        ),
        "qwen_agent_validation_holdout": _config_get(
            config,
            "qwen_agent_cache_key_validation_holdout",
            _config_get(config, "qwen_agent_validation_holdout", False),
        ),
        "qwen_agent_validation_holdout_size": _config_get(
            config,
            "qwen_agent_cache_key_validation_holdout_size",
            _config_get(config, "qwen_agent_validation_holdout_size", None),
        ),
        "qwen_agent_validation_holdout_seed": _config_get(
            config,
            "qwen_agent_cache_key_validation_holdout_seed",
            _config_get(config, "qwen_agent_validation_holdout_seed", None),
        ),
    }
    cache_key = hashlib.sha256(json.dumps(_to_plain(payload), sort_keys=True).encode("utf-8")).hexdigest()
    return cache_root / "combined" / cache_key


def _select_max_samples(dataframe, *, max_samples: int, shuffle: bool, seed: int | None):
    total = len(dataframe)
    if max_samples <= 0 or max_samples >= total:
        return dataframe
    if shuffle:
        rngs_args = (seed,) if seed is not None else ()
        rng = np.random.default_rng(*rngs_args)
        indices = rng.choice(total, size=max_samples, replace=False)
    else:
        indices = np.arange(max_samples)
    print(f"selected {max_samples} samples out of {total}")
    return dataframe.select(indices.tolist())


def _apply_validation_holdout_split(dataframe, *, config: DictConfig, is_train: bool):
    if not _config_bool(config, "qwen_agent_validation_holdout", False):
        return dataframe

    total = len(dataframe)
    if total == 0:
        return dataframe

    holdout_size = int(
        _config_get(config, "qwen_agent_validation_holdout_size", _config_get(config, "val_max_samples", 0)) or 0
    )
    if holdout_size <= 0:
        raise ValueError("data.qwen_agent_validation_holdout_size must be positive when holdout split is enabled.")
    holdout_size = min(holdout_size, total)

    seed = _config_get(config, "qwen_agent_validation_holdout_seed", _config_get(config, "seed", 42))
    rng = np.random.default_rng(int(seed) if seed is not None else None)
    holdout_indices = np.sort(rng.choice(total, size=holdout_size, replace=False).astype(np.int64))
    if is_train:
        mask = np.ones(total, dtype=bool)
        mask[holdout_indices] = False
        selected = np.nonzero(mask)[0]
        split_name = "train"
    else:
        selected = holdout_indices
        split_name = "val"

    print(
        "[QwenAgentDataset] validation holdout split "
        f"role={split_name} selected={len(selected)} holdout_size={holdout_size} total={total}"
    )
    return dataframe.select(selected.tolist())


def _save_dataset_cache(
    dataframe: datasets.Dataset,
    cache_path: Path,
    *,
    rows_per_shard: int = 32,
    writer_batch_size: int = 32,
    metadata: dict[str, Any] | None = None,
) -> None:
    if rows_per_shard <= 0:
        raise ValueError(f"rows_per_shard must be positive, got {rows_per_shard}.")
    if writer_batch_size <= 0:
        raise ValueError(f"writer_batch_size must be positive, got {writer_batch_size}.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    print(f"[QwenAgentDataset] saving filtered dataset cache to {cache_path}")
    dataframe_to_save = dataframe
    effective_rows_per_shard = rows_per_shard
    if getattr(dataframe, "_indices", None) is not None:
        print(
            "[QwenAgentDataset] flattening filtered dataset indices before cache save "
            f"writer_batch_size={writer_batch_size}"
        )
        try:
            dataframe_to_save = dataframe.flatten_indices(writer_batch_size=writer_batch_size)
        except Exception as exc:
            if not _is_arrow_offset_overflow(exc) or writer_batch_size == 1:
                raise
            effective_rows_per_shard = 1
            print(
                "[QwenAgentDataset] Arrow offset overflow while flattening cache; "
                "retrying with writer_batch_size=1 and rows_per_shard=1"
            )
            dataframe_to_save = dataframe.flatten_indices(writer_batch_size=1)

    save_kwargs: dict[str, Any] = {}
    if len(dataframe_to_save) > 0:
        num_shards = math.ceil(len(dataframe_to_save) / effective_rows_per_shard)
        save_kwargs["num_shards"] = num_shards
        print(
            "[QwenAgentDataset] cache save sharding "
            f"rows={len(dataframe_to_save)} rows_per_shard={effective_rows_per_shard} num_shards={num_shards}"
        )
    dataframe_to_save.save_to_disk(str(tmp_path), **save_kwargs)
    (tmp_path / "_num_rows.txt").write_text(f"{len(dataframe_to_save)}\n", encoding="utf-8")
    for filename, value in (metadata or {}).items():
        if Path(filename).name != filename:
            raise ValueError(f"Cache metadata filename must be a basename, got {filename!r}.")
        (tmp_path / filename).write_text(f"{value}\n", encoding="utf-8")
    if cache_path.exists():
        shutil.rmtree(cache_path)
    tmp_path.rename(cache_path)
    print(f"[QwenAgentDataset] saved filtered dataset cache to {cache_path}")


def _is_arrow_offset_overflow(exc: Exception) -> bool:
    return exc.__class__.__name__ == "ArrowInvalid" and "offset overflow" in str(exc).lower()


def _export_dataset_if_requested(dataframe: datasets.Dataset, config: DictConfig, *, is_train: bool) -> None:
    export_path = _config_get(config, "qwen_agent_export_filtered_path", None)
    if not export_path:
        return
    split_role = str(_config_get(config, "qwen_agent_export_filtered_split_role", "val")).lower()
    current_role = "train" if is_train else "val"
    if split_role not in {"all", current_role}:
        return

    export_path = Path(str(export_path)).expanduser()
    if export_path.exists():
        count_path = export_path / "_num_rows.txt"
        if count_path.exists():
            try:
                existing_len = int(count_path.read_text(encoding="utf-8").strip())
                if existing_len == len(dataframe):
                    print(
                        f"[QwenAgentDataset] exported filtered dataset already exists at {export_path} "
                        f"len={existing_len}"
                    )
                    return
            except ValueError:
                pass

    print(f"[QwenAgentDataset] exporting filtered dataset role={current_role} len={len(dataframe)} to {export_path}")
    _save_dataset_cache(
        dataframe,
        export_path,
        rows_per_shard=int(_config_get(config, "qwen_agent_cache_rows_per_shard", 32) or 32),
        writer_batch_size=int(_config_get(config, "qwen_agent_cache_writer_batch_size", 32) or 32),
    )


def _spec_ids_fingerprint(spec_ids: Any) -> Any:
    if spec_ids is None:
        return None
    if isinstance(spec_ids, str):
        path = Path(spec_ids).expanduser()
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            stat = path.stat()
            return {
                "path": str(path),
                "sha256": digest.hexdigest(),
                "size": stat.st_size,
            }
        return {"value": spec_ids}
    if isinstance(spec_ids, (list, tuple)) and spec_ids and all(isinstance(item, str) for item in spec_ids):
        return [_spec_ids_fingerprint(item) for item in spec_ids]
    return _to_plain(spec_ids)


def _component_fingerprint(component: Any) -> Any:
    if component is None:
        return None
    return {
        "class": f"{component.__class__.__module__}.{component.__class__.__name__}",
        "name_or_path": getattr(component, "name_or_path", None),
    }


def _to_plain(value: Any) -> Any:
    if isinstance(value, DictConfig):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, ListConfig):
        return [_to_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _resolve_dataset_names(data_files: list[Any], config: DictConfig) -> list[str]:
    configured_names = _as_list(
        _config_get(config, "qwen_agent_dataset_names", _config_get(config, "qwen_agent_dataset_name", None))
    )
    if configured_names:
        return [str(name) for name in configured_names]

    names = []
    for data_file in data_files:
        data_file_str = str(data_file)
        if data_file_str in DATASET_PATHS:
            names.append(data_file_str)
            continue
        matching_names = [
            name for name, path in DATASET_PATHS.items() if str(Path(path).expanduser()) == data_file_str
        ]
        if len(matching_names) == 1:
            names.append(matching_names[0])
            continue
        if len(matching_names) > 1:
            raise ValueError(
                f"Path {data_file_str!r} maps to multiple qwen-agent datasets: {matching_names}. "
                "Set data.qwen_agent_dataset_names explicitly."
            )
        raise ValueError(
            f"Cannot infer qwen-agent dataset name from {data_file_str!r}. "
            "Use a DATASET_PATHS key in data.train_files/data.val_files or set data.qwen_agent_dataset_names."
        )
    return names


def _iter_dataset_specs(data_files: list[Any], dataset_names: list[str]):
    if len(dataset_names) != len(data_files) and not all(str(item) in DATASET_PATHS for item in data_files):
        if len(dataset_names) != 1:
            raise ValueError(
                f"Expected qwen-agent dataset names to match data files, got {len(dataset_names)} names "
                f"for {len(data_files)} files."
            )

    for idx, dataset_name in enumerate(dataset_names):
        data_file = str(data_files[idx]) if idx < len(data_files) else dataset_name
        if dataset_name not in DATASET_PATHS and data_file in DATASET_PATHS:
            dataset_name = data_file
        if dataset_name not in DATASET_PATHS:
            available = ", ".join(sorted(DATASET_PATHS))
            raise KeyError(f"Unknown qwen-agent dataset {dataset_name!r}. Available: {available}")

        if data_file and data_file not in DATASET_PATHS and data_file != dataset_name:
            file_path = data_file
        else:
            file_path = DATASET_PATHS[dataset_name]
        yield dataset_name, _resolve_registered_data_path(dataset_name, file_path)


def _resolve_registered_data_path(dataset_name: str, file_path: str) -> str:
    if not str(file_path).startswith("hf-dataset://"):
        return str(file_path)

    if dataset_name != "MME-RealWorld":
        raise ValueError(f"Unsupported qwen-agent dataset URI: {file_path}")

    override = os.environ.get("MME_REALWORLD_DATA_PATH")
    if override:
        return str(Path(override).expanduser())

    repo_id = str(file_path).removeprefix("hf-dataset://")
    try:
        from huggingface_hub import snapshot_download

        snapshot = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                cache_dir=str(_VLMEVAL_HF_HUB_CACHE),
                local_files_only=True,
            )
        )
    except Exception as exc:
        raise FileNotFoundError(
            "MME-RealWorld is not present in the local Hugging Face cache. "
            "Build MME-RealWorld once in VLMEvalKit, or set MME_REALWORLD_DATA_PATH to "
            "MME-RealWorld.tsv/MME-RealWorld_local.tsv."
        ) from exc

    candidates = [snapshot / "MME-RealWorld_local.tsv", snapshot / "MME-RealWorld.tsv"]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"MME-RealWorld snapshot exists at {snapshot}, but neither expected TSV exists: {candidates}"
    )


def _resolve_spec_ids(config: DictConfig, dataset_name: str):
    by_dataset = _config_get(config, "qwen_agent_spec_ids_by_dataset", None)
    if by_dataset and dataset_name in by_dataset:
        return _normalize_spec_ids(by_dataset[dataset_name])
    excluded_datasets = {
        str(name) for name in _as_list(_config_get(config, "qwen_agent_spec_ids_excluded_datasets", None))
    }
    if dataset_name in excluded_datasets:
        return None
    if dataset_name in VLMEVAL_SUPP_DATASETS:
        # Supplemental VLMEvalKit datasets use their dedicated ID directory when
        # an ID file exists. A missing file means "use the full dataset" and
        # must not fall through to the generic SFT ID template below.
        if _config_bool(config, "qwen_agent_supp_spec_ids_enabled", True):
            return _resolve_supp_spec_ids(config, dataset_name)
        return None
    template = _config_get(config, "qwen_agent_spec_ids_template", None)
    if template:
        return _format_dataset_template(template, dataset_name)
    return _normalize_spec_ids(_config_get(config, "qwen_agent_spec_ids", None))


def _resolve_supp_spec_ids(config: DictConfig, dataset_name: str) -> str | None:
    if dataset_name not in VLMEVAL_SUPP_DATASETS:
        return None
    if not _config_bool(config, "qwen_agent_supp_spec_ids_enabled", True):
        return None

    root = Path(str(_config_get(config, "qwen_agent_supp_spec_ids_dir", _SUPP_ID_ROOT))).expanduser()
    template = str(_config_get(config, "qwen_agent_supp_spec_ids_template", "{dataset_name}.txt"))
    primary = root / _format_dataset_template(template, dataset_name)
    candidates = [primary, root / f"{dataset_name}_ids.txt"]
    if dataset_name == "Dynamath":
        candidates.extend([root / "DynaMath.txt", root / "DynaMath_ids.txt"])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    logger.warning("No supplemental ID file found for dataset=%s; loading the full dataset.", dataset_name)
    return None


def _resolve_additional_spec_ids(config: DictConfig, dataset_name: str) -> list[str]:
    by_dataset = _config_get(config, "qwen_agent_additional_spec_ids_by_dataset", None)
    if not by_dataset or dataset_name not in by_dataset:
        return []

    value = by_dataset[dataset_name]
    if isinstance(value, (ListConfig, list, tuple)):
        return [str(item) for item in value if str(item).strip()]
    value_str = str(value).strip()
    return [value_str] if value_str else []


def _combine_spec_ids(primary_spec_ids: Any, additional_spec_ids: list[str]):
    if not additional_spec_ids:
        return primary_spec_ids
    if primary_spec_ids is None:
        return additional_spec_ids
    if isinstance(primary_spec_ids, str):
        return [primary_spec_ids, *additional_spec_ids]
    raise TypeError("Additional spec-id files can only be combined with a primary spec-id file path.")


def _format_dataset_template(template: Any, dataset_name: str) -> str:
    template_str = str(template)
    return (
        template_str.replace("__DATASET_NAME__", dataset_name)
        .replace("{dataset_name}", dataset_name)
        .replace("{dataset}", dataset_name)
    )


def _normalize_spec_ids(value: Any):
    if value is None:
        return None
    if isinstance(value, ListConfig):
        return [int(item) for item in value]
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return str(value)


def _source_dir_for(file_path: str) -> Path:
    path = Path(file_path).expanduser()
    return path if path.suffix == "" else path.parent


def _build_verl_rlhf_example(
    *,
    sample: dict[str, Any],
    idx: int,
    dataset_name: str,
    source_dir: Path,
    config: DictConfig,
) -> dict[str, Any]:
    images = _normalize_images(
        sample.get("image"),
        source_dir,
        max_pixels=_optional_int(_config_get(config, "raw_dataset_max_pixels")),
    )
    question = str(sample.get("question", "") or "").strip()
    image_placeholder_count = question.count("<image>")
    if images and image_placeholder_count < len(images):
        question = "\n".join(
            ["<image>"] * (len(images) - image_placeholder_count) + ([question] if question else [])
        )

    answer = "" if sample.get("answer") is None else str(sample.get("answer"))
    source_id = sample.get("id", idx)
    extra_info = {
        "split": "train",
        "index": idx,
        "answer": answer,
        "question": question,
        "source_id": str(source_id),
        "dataset_name": dataset_name,
        "vlmeval_debug_prompt": question,
    }
    extra_info.update({k: v for k, v in sample.items() if k not in {"image", "question", "answer", "id"}})

    return {
        "data_source": _data_source_for(config, dataset_name),
        "agent_name": _config_get(
            config,
            "qwen_agent_agent_name",
            _config_get(config, "raw_dataset_agent_name", "vlmeval_code_sandbox"),
        ),
        "prompt": [{"role": "user", "content": question}],
        "images": images,
        "ability": _config_get(config, "qwen_agent_ability", "math"),
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": extra_info,
    }


def _normalize_images(images_raw: Any, source_dir: Path, max_pixels: int | None = None) -> list[dict[str, Any]]:
    images = []
    for image in _as_list(images_raw):
        if image is None or (isinstance(image, str) and not image.strip()):
            continue
        normalized = _normalize_image_for_verl(image, source_dir, max_pixels=max_pixels)
        if normalized:
            images.append(normalized)
    return images


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _data_source_for(config: DictConfig, dataset_name: str) -> str:
    value = _config_get(config, "qwen_agent_data_source", None)
    if value:
        return str(value)
    raw_value = _config_get(config, "raw_dataset_data_source", None)
    if raw_value and raw_value != _DEFAULT_RAW_DATA_SOURCE:
        return str(raw_value)
    return dataset_name
