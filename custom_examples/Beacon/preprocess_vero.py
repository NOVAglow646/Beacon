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
"""Prepare raw parquet shards for VLMEval-style code sandbox GRPO."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from datasets import load_dataset

from verl.utils.dataset.sandbox_dataset_processors import build_sandbox_rlhf_example, list_sandbox_dataset_processors

DEFAULT_PROCESSOR = "vero_stem"
DEFAULT_DATA_SOURCE = "DigitalLearningGmbH/MATH-lighteval"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", help="Directory containing raw parquet shards and relative image paths.")
    parser.add_argument("--output_dir", required=True, help="Directory for converted train/val parquet files.")
    parser.add_argument(
        "--train_files",
        nargs="*",
        default=None,
        help="Explicit raw parquet files for the training split. Overrides train-*.parquet globbing.",
    )
    parser.add_argument(
        "--val_files",
        nargs="*",
        default=None,
        help="Explicit raw parquet files for the validation split. When omitted, validation is split from train.",
    )
    parser.add_argument(
        "--processor_name",
        default=DEFAULT_PROCESSOR,
        choices=list_sandbox_dataset_processors(),
        help="Registered dataset processor name.",
    )
    parser.add_argument(
        "--data_source",
        default=DEFAULT_DATA_SOURCE,
        help="verl default reward data_source name to write into the converted dataset.",
    )
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=None,
        help="Optional max_pixels to attach to every image dict for Qwen-VL style processors.",
    )
    parser.add_argument("--agent_name", default="vlmeval_code_sandbox", help="Agent loop name written to the dataset.")
    parser.add_argument("--val_size", type=int, default=1024, help="Number of samples reserved for validation.")
    parser.add_argument("--max_train_samples", type=int, default=-1, help="Optional cap for quick smoke runs.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve() if args.input_dir else None
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_paths = _resolve_input_files(args.train_files, input_dir, pattern="train-*.parquet")
    val_paths = _resolve_input_files(args.val_files, input_dir, pattern="val-*.parquet", required=False)
    source_dir = input_dir or _infer_source_dir(train_paths, val_paths)

    train_dataset = _load_and_convert(
        file_paths=train_paths,
        processor_name=args.processor_name,
        source_dir=source_dir,
        agent_name=args.agent_name,
        data_source=args.data_source,
        max_pixels=args.max_pixels,
    )
    if args.max_train_samples > 0:
        train_dataset = train_dataset.select(range(min(args.max_train_samples, len(train_dataset))))

    if val_paths:
        val_dataset = _load_and_convert(
            file_paths=val_paths,
            processor_name=args.processor_name,
            source_dir=source_dir,
            agent_name=args.agent_name,
            data_source=args.data_source,
            max_pixels=args.max_pixels,
        )
    else:
        shuffled = train_dataset.shuffle(seed=args.seed)
        val_size = min(args.val_size, max(0, len(shuffled) - 1))
        if val_size > 0:
            split = shuffled.train_test_split(test_size=val_size, seed=args.seed, shuffle=False)
            train_dataset, val_dataset = split["train"], split["test"]
        else:
            train_dataset, val_dataset = shuffled, shuffled.select(range(min(1, len(shuffled))))

    train_dataset = train_dataset.map(lambda example: _set_split(example, "train"))
    val_dataset = val_dataset.map(lambda example: _set_split(example, "val"))

    train_path = output_dir / "train.parquet"
    val_path = output_dir / "val.parquet"
    train_dataset.to_parquet(str(train_path))
    val_dataset.to_parquet(str(val_path))

    example_path = output_dir / "example.json"
    with open(example_path, "w", encoding="utf-8") as f:
        json.dump(train_dataset[0], f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(train_dataset)} train samples to {train_path}")
    print(f"Wrote {len(val_dataset)} val samples to {val_path}")
    print(f"Wrote one converted example to {example_path}")


def _resolve_input_files(
    explicit_files: list[str] | None,
    input_dir: Path | None,
    *,
    pattern: str,
    required: bool = True,
) -> list[str]:
    if explicit_files:
        paths = [str(Path(file_path).expanduser().resolve()) for file_path in explicit_files]
    else:
        if input_dir is None:
            if required:
                raise ValueError("Either --input_dir or explicit --train_files/--val_files must be provided.")
            return []
        paths = sorted(str(path.resolve()) for path in input_dir.glob(pattern))

    if required and not paths:
        location = input_dir if input_dir is not None else "explicit file list"
        raise FileNotFoundError(f"No files matched {pattern} from {location}")
    return paths


def _infer_source_dir(train_paths: list[str], val_paths: list[str]) -> Path:
    reference = (train_paths or val_paths)[0]
    return Path(reference).expanduser().resolve().parent


def _load_and_convert(
    *,
    file_paths: list[str],
    processor_name: str,
    source_dir: Path,
    agent_name: str,
    data_source: str,
    max_pixels: int | None,
):
    dataset = load_dataset("parquet", data_files={"train": file_paths})["train"]
    return dataset.map(
        lambda example, idx: build_sandbox_rlhf_example(
            processor_name=processor_name,
            example=example,
            idx=idx,
            source_dir=source_dir,
            agent_name=agent_name,
            data_source=data_source,
            max_pixels=max_pixels,
        ),
        with_indices=True,
        remove_columns=dataset.column_names,
        desc=f"Converting rows with processor={processor_name}",
    )


def _set_split(example: dict[str, Any], split: str) -> dict[str, Any]:
    extra_info = dict(example.get("extra_info") or {})
    extra_info["split"] = split
    example["extra_info"] = extra_info
    return example


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
