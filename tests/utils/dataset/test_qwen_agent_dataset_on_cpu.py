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

from pathlib import Path

from omegaconf import OmegaConf

from verl.utils.dataset.qwen_agent_dataset import (
    _per_dataset_cache_path,
    _preselect_raw_samples,
    _preselect_raw_refs,
    _save_dataset_cache,
)
from verl.utils.dataset.rl_dataset import RLHFDataset


class _FakeDataset:
    def __init__(self, num_rows: int, *, has_indices: bool = False, overflow_above_batch_size: int | None = None):
        self.num_rows = num_rows
        self._indices = object() if has_indices else None
        self.flatten_writer_batch_size = None
        self.flatten_writer_batch_sizes = []
        self.overflow_above_batch_size = overflow_above_batch_size
        self.save_kwargs = None

    def __len__(self):
        return self.num_rows

    def flatten_indices(self, *, writer_batch_size: int):
        self.flatten_writer_batch_size = writer_batch_size
        self.flatten_writer_batch_sizes.append(writer_batch_size)
        if self.overflow_above_batch_size is not None and writer_batch_size > self.overflow_above_batch_size:
            raise ArrowInvalid("offset overflow while concatenating arrays")
        self._indices = None
        return self

    def save_to_disk(self, path: str, **kwargs):
        Path(path).mkdir(parents=True)
        self.save_kwargs = kwargs


class _FakeFilterDataset:
    def __init__(self):
        self.filter_kwargs = None

    def filter(self, function, **kwargs):
        del function
        self.filter_kwargs = kwargs
        return self


class _FakeTokenizer:
    def apply_chat_template(self, *args, **kwargs):
        del args, kwargs
        return [1]


class ArrowInvalid(Exception):
    pass


def test_save_dataset_cache_uses_bounded_row_shards_and_flattens_indices(tmp_path):
    dataframe = _FakeDataset(65, has_indices=True)
    cache_path = tmp_path / "cache"

    _save_dataset_cache(dataframe, cache_path, rows_per_shard=32, writer_batch_size=8)

    assert dataframe.flatten_writer_batch_size == 8
    assert dataframe.save_kwargs == {"num_shards": 3}
    assert (cache_path / "_num_rows.txt").read_text(encoding="utf-8") == "65\n"


def test_prompt_filter_forwards_bounded_writer_batch_size():
    dataset = object.__new__(RLHFDataset)
    dataset.filter_overlong_prompts = True
    dataset.tokenizer = _FakeTokenizer()
    dataset.processor = None
    dataset.prompt_key = "prompt"
    dataset.image_key = "images"
    dataset.video_key = "videos"
    dataset.apply_chat_template_kwargs = {}
    dataset.tool_schemas = None
    dataset.max_prompt_length = 2048
    dataset.num_workers = 1
    dataframe = _FakeFilterDataset()

    result = dataset.maybe_filter_out_long_prompts(dataframe, writer_batch_size=16)

    assert result is dataframe
    assert dataframe.filter_kwargs["writer_batch_size"] == 16


def test_save_dataset_cache_retries_offset_overflow_with_single_row_batches(tmp_path):
    dataframe = _FakeDataset(3, has_indices=True, overflow_above_batch_size=1)
    cache_path = tmp_path / "cache"

    _save_dataset_cache(dataframe, cache_path, rows_per_shard=32, writer_batch_size=32)

    assert dataframe.flatten_writer_batch_sizes == [32, 1]
    assert dataframe.save_kwargs == {"num_shards": 3}
    assert (cache_path / "_num_rows.txt").read_text(encoding="utf-8") == "3\n"


def test_save_empty_dataset_cache_does_not_force_a_shard(tmp_path):
    dataframe = _FakeDataset(0)
    cache_path = tmp_path / "cache"

    _save_dataset_cache(dataframe, cache_path)

    assert dataframe.save_kwargs == {}
    assert (cache_path / "_num_rows.txt").read_text(encoding="utf-8") == "0\n"


def test_save_dataset_cache_writes_atomic_metadata(tmp_path):
    dataframe = _FakeDataset(2)
    cache_path = tmp_path / "cache"

    _save_dataset_cache(dataframe, cache_path, metadata={"_raw_num_rows.txt": 5})

    assert (cache_path / "_raw_num_rows.txt").read_text(encoding="utf-8") == "5\n"


def test_per_dataset_cache_key_ignores_combination_selection_but_tracks_filter_and_ids(tmp_path):
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("1\n2\n", encoding="utf-8")
    config = OmegaConf.create(
        {
            "qwen_agent_cache_filtered": True,
            "qwen_agent_cache_dir": str(tmp_path / "cache"),
            "qwen_agent_spec_ids_by_dataset": {"Demo": str(ids_path)},
            "train_max_samples": -1,
            "seed": 42,
            "qwen_agent_validation_holdout": False,
            "raw_dataset_max_pixels": 1024,
        }
    )
    kwargs = {
        "config": config,
        "dataset_name": "Demo",
        "file_path": "/datasets/demo.parquet",
        "tokenizer": None,
        "processor": None,
        "max_prompt_length": 2048,
        "image_patch_size": 14,
        "filter_overlong_prompts": True,
    }

    original = _per_dataset_cache_path(**kwargs)
    config.train_max_samples = 10
    config.seed = 7
    config.qwen_agent_validation_holdout = True
    assert _per_dataset_cache_path(**kwargs) == original

    kwargs["max_prompt_length"] = 4096
    assert _per_dataset_cache_path(**kwargs) != original
    kwargs["max_prompt_length"] = 2048
    ids_path.write_text("1\n2\n3\n", encoding="utf-8")
    assert _per_dataset_cache_path(**kwargs) != original


def test_raw_preselect_refs_preserve_dataset_order_and_combined_indices():
    config = OmegaConf.create({"qwen_agent_raw_preselect_count": 0, "seed": 42})
    dataset_specs = [("first", "/first"), ("second", "/second")]
    dataset_states = [{"raw_num_rows": 2}, {"raw_num_rows": 3}]

    refs = _preselect_raw_refs(dataset_specs, dataset_states, config)

    assert refs == [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 2),
        (1, 1, 3),
        (1, 2, 4),
    ]


def test_raw_preselect_refs_match_legacy_sample_selection():
    config = OmegaConf.create({"qwen_agent_raw_preselect_count": 5, "qwen_agent_raw_preselect_seed": 17})
    raw_groups = [
        {
            "dataset_name": "first",
            "file_path": "/first",
            "source_dir": Path("/"),
            "samples": list(range(4)),
        },
        {
            "dataset_name": "second",
            "file_path": "/second",
            "source_dir": Path("/"),
            "samples": list(range(5)),
        },
    ]
    dataset_specs = [(group["dataset_name"], group["file_path"]) for group in raw_groups]
    dataset_states = [{"raw_num_rows": len(group["samples"])} for group in raw_groups]

    legacy = _preselect_raw_samples(raw_groups, config)
    refs = _preselect_raw_refs(dataset_specs, dataset_states, config)
    expected = [
        (dataset_specs.index((item["dataset_name"], item["file_path"])), item["sample_index"])
        for item in legacy
    ]

    assert [(dataset_index, raw_index) for dataset_index, raw_index, _ in refs] == expected
