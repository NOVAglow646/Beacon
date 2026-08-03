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

import copy
import logging
import os
import re
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Optional

import datasets
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from PIL import Image
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.utils.import_utils import load_extern_object
from verl.utils.tokenizer import normalize_token_ids
from verl.utils.dataset.sandbox_dataset_processors import build_sandbox_rlhf_example

logger = logging.getLogger(__name__)
_DEBUG_VISION_DATASET_ENABLED = os.getenv("VERL_DEBUG_VISION_DATASET", "0") != "0"
_DEBUG_VISION_DATASET_MAX_LOGS = int(os.getenv("VERL_DEBUG_VISION_DATASET_MAX_LOGS", "8"))
_DEBUG_VISION_DATASET_LOG_COUNT = 0


def _maybe_log_dataset_vision(stage: str, **payload) -> None:
    global _DEBUG_VISION_DATASET_LOG_COUNT
    if not _DEBUG_VISION_DATASET_ENABLED or _DEBUG_VISION_DATASET_LOG_COUNT >= _DEBUG_VISION_DATASET_MAX_LOGS:
        return
    _DEBUG_VISION_DATASET_LOG_COUNT += 1
    print(
        f"[vision_data_debug][rl_dataset][pid={os.getpid()}][{stage}] "
        + ", ".join(f"{key}={value}" for key, value in payload.items()),
        flush=True,
    )


def _preview_text(value, limit: int = 160) -> str:
    preview = str(value).replace("\n", "\\n")
    if len(preview) > limit:
        return preview[:limit] + "...(truncated)"
    return preview


def _summarize_runtime_media(items) -> str:
    if not items:
        return "[]"
    summary = []
    for idx, item in enumerate(items[:4]):
        if isinstance(item, Image.Image):
            summary.append(f"{idx}:PIL{item.size}")
        elif isinstance(item, dict):
            if item.get("image") is not None:
                summary.append(f"{idx}:dict(image={type(item['image']).__name__})")
            elif item.get("bytes") is not None:
                try:
                    length = len(item["bytes"])
                except TypeError:
                    length = "?"
                summary.append(f"{idx}:dict(bytes,len={length})")
            else:
                summary.append(f"{idx}:dict(keys={sorted(item.keys())})")
        else:
            summary.append(f"{idx}:{type(item).__name__}")
    if len(items) > 4:
        summary.append(f"... total={len(items)}")
    return "[" + "; ".join(summary) + "]"


def _count_prompt_placeholders(messages: list[dict]) -> tuple[int, int]:
    image_count = 0
    video_count = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            image_count += content.count("<image>")
            video_count += content.count("<video>")
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type == "image":
                    image_count += 1
                elif item_type == "video":
                    video_count += 1
    return image_count, video_count


def _count_text_media_placeholders(value) -> tuple[int, int]:
    image_count = 0
    video_count = 0
    if value is None:
        return image_count, video_count
    if isinstance(value, str):
        return value.count("<image>"), value.count("<video>")
    if isinstance(value, dict):
        if "text" in value and isinstance(value["text"], str):
            return _count_text_media_placeholders(value["text"])
        if "content" in value:
            return _count_text_media_placeholders(value["content"])
        return image_count, video_count
    if isinstance(value, (list, tuple)) or hasattr(value, "tolist"):
        converted = value
        if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
            converted = value.tolist()
        if not isinstance(converted, list | tuple):
            converted = [converted]
        for item in converted:
            item_images, item_videos = _count_text_media_placeholders(item)
            image_count += item_images
            video_count += item_videos
    return image_count, video_count


def _has_nonempty_media(items) -> bool:
    if items is None:
        return False
    if isinstance(items, str):
        return bool(items.strip())
    if isinstance(items, dict):
        return any(value is not None and (not isinstance(value, str) or value.strip()) for value in items.values())
    if isinstance(items, (list, tuple)):
        return any(_has_nonempty_media(item) for item in items)
    if hasattr(items, "tolist"):
        converted = items.tolist()
        if isinstance(converted, list):
            return any(_has_nonempty_media(item) for item in converted)
        return converted is not None
    return items is not None


def _example_has_unbound_media_placeholders(example: dict, prompt_key: str, image_key: str, video_key: str) -> bool:
    prompt = example.get(prompt_key)
    image_placeholders, video_placeholders = _count_text_media_placeholders(prompt)
    has_images = _has_nonempty_media(example.get(image_key))
    has_videos = _has_nonempty_media(example.get(video_key))
    return (image_placeholders > 0 and not has_images) or (video_placeholders > 0 and not has_videos)


def collate_fn(data_list: list[dict]) -> dict:
    """
    Collate a batch of sample dicts into batched tensors and arrays.

    Args:
        data_list: List of dicts mapping feature names to torch.Tensor or other values.

    Returns:
        Dict where tensor entries are stacked into a torch.Tensor of shape
        (batch_size, \\*dims) and non-tensor entries are converted to
        np.ndarray of dtype object with shape (batch_size,).
    """
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.fromiter(val, dtype=object, count=len(val))

    return {**tensors, **non_tensors}


class RLHFDataset(Dataset):
    """
    Load and preprocess RLHF data from Parquet files.

    - Caches files locally.
    - Reads into a HuggingFace Dataset and tokenizes prompts.
    - Optionally handles images/videos via a ProcessorMixin.
    - Filters prompts over a max length.
    - Supports resuming from checkpoints.

    Args:
        data_files (str or list): Path(s) to Parquet file(s).
        tokenizer (PreTrainedTokenizer): For the tokenization of text to token IDs.
        config (DictConfig): Options like cache_dir, prompt_key, max_prompt_length, truncation, etc.
        processor (ProcessorMixin, optional): Multimodal preprocessor for images/videos.
    """

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
        max_samples: int = -1,
    ):
        if not isinstance(data_files, list | ListConfig):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_samples = max_samples
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.image_patch_size = config.get("image_patch_size", 14)
        self.max_prompt_length = config.get("max_prompt_length", 1024)
        self.return_raw_chat = config.get("return_raw_chat", False)
        self.return_full_prompt = config.get("return_full_prompt", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)
        self.apply_chat_template_kwargs = config.get("apply_chat_template_kwargs", {})

        self.tool_config_path = config.get("tool_config_path", None)
        self.tool_schemas = None
        if self.tool_config_path:
            from verl.tools.utils.tool_registry import initialize_tools_from_config

            tool_list = initialize_tools_from_config(self.tool_config_path)
            # match ToolAgentLoop behaviour: model_dump to plain dicts
            self.tool_schemas = [tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list]

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count()) if self.num_workers is not None else None
        self.use_shm = config.get("use_shm", False)
        self.chat_template_func = config.get("chat_template_func", None)
        self.need_tools_kwargs = config.get("need_tools_kwargs", False)
        self.filter_prompts = config.get("filter_prompts", True)
        self.serialize_dataset = False
        self.return_multi_modal_inputs = config.get("return_multi_modal_inputs", True)
        self.shuffle = config.get("shuffle", False)
        self.seed = config.get("seed")
        self.raw_dataset_processor_name = config.get("raw_dataset_processor_name", None)
        self.raw_dataset_data_source = config.get("raw_dataset_data_source", "DigitalLearningGmbH/MATH-lighteval")
        self.raw_dataset_agent_name = config.get("raw_dataset_agent_name", "vlmeval_code_sandbox")
        self.raw_dataset_max_pixels = config.get("raw_dataset_max_pixels", None)

        # For diffusion model training only
        self.negative_prompt_key = config.get("negative_prompt_key", "negative_prompt")

        self._download()
        self._read_files_and_tokenize()

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir, use_shm=self.use_shm)

    def _read_files_and_tokenize(self):
        dataframes = []
        global_idx_offset = 0
        for parquet_file in self.data_files:
            # read files and cache
            if os.path.isdir(parquet_file) and os.path.exists(os.path.join(parquet_file, "dataset_info.json")):
                dataframe = datasets.load_from_disk(parquet_file)
            elif parquet_file.endswith(".parquet"):
                dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif parquet_file.endswith(".json") or parquet_file.endswith(".jsonl"):
                dataframe = datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise ValueError(f"Unsupported file format: {parquet_file}")
            raw_row_count = len(dataframe)

            if self.raw_dataset_processor_name is not None:
                source_dir = Path(parquet_file).expanduser().resolve().parent
                current_offset = global_idx_offset
                raw_columns = dataframe.column_names
                dataframe = dataframe.map(
                    lambda example, idx, current_offset=current_offset, source_dir=source_dir: build_sandbox_rlhf_example(
                        processor_name=self.raw_dataset_processor_name,
                        example=example,
                        idx=current_offset + idx,
                        source_dir=source_dir,
                        agent_name=self.raw_dataset_agent_name,
                        data_source=self.raw_dataset_data_source,
                        max_pixels=self.raw_dataset_max_pixels,
                    ),
                    with_indices=True,
                    remove_columns=raw_columns,
                    desc=f"Converting raw rows with processor={self.raw_dataset_processor_name}",
                )
                before_filter = len(dataframe)
                dataframe = dataframe.filter(
                    lambda example: not _example_has_unbound_media_placeholders(
                        example, self.prompt_key, self.image_key, self.video_key
                    ),
                    desc="Dropping samples with unbound <image>/<video> placeholders",
                )
                dropped = before_filter - len(dataframe)
                if dropped > 0:
                    logger.warning(
                        "Dropped %s malformed samples from %s after processor=%s because prompt placeholders had no bound media",
                        dropped,
                        parquet_file,
                        self.raw_dataset_processor_name,
                    )

            global_idx_offset += raw_row_count
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        total = len(self.dataframe)
        print(f"dataset len: {len(self.dataframe)}")

        if self.max_samples > 0 and self.max_samples < total:
            if self.shuffle:
                rngs_args = (self.seed,) if self.seed is not None else ()
                rng = np.random.default_rng(*rngs_args)
                indices = rng.choice(total, size=self.max_samples, replace=False)
            else:
                indices = np.arange(self.max_samples)
            self.dataframe = self.dataframe.select(indices.tolist())
            print(f"selected {self.max_samples} random samples out of {total}")

        self.dataframe = self.maybe_filter_out_long_prompts(self.dataframe)

    def maybe_filter_out_long_prompts(
        self,
        dataframe: datasets.Dataset = None,
        *,
        writer_batch_size: int | None = None,
    ):
        # filter out too long prompts
        if self.filter_overlong_prompts:
            tokenizer = self.tokenizer
            processor = self.processor
            prompt_key = self.prompt_key
            image_key = self.image_key
            video_key = self.video_key

            if processor is not None:
                from verl.utils.dataset.vision_utils import process_image, process_video

                def doc2len(doc) -> int:
                    messages = self._build_messages(doc, key=self.prompt_key)
                    # pass tool schemas if available so the processor can format prompts
                    apply_kwargs = dict(**self.apply_chat_template_kwargs)
                    if self.tool_schemas is not None:
                        apply_kwargs["tools"] = self.tool_schemas

                    raw_prompt = self.processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False, **apply_kwargs
                    )
                    if image_key in doc and doc[image_key]:
                        images = [process_image(image, image_patch_size=self.image_patch_size) for image in doc[image_key]]
                    else:
                        images = None

                    if video_key in doc and doc[video_key]:
                        videos, video_metadata = zip(
                            *[
                                process_video(video, image_patch_size=self.image_patch_size, return_video_metadata=True)
                                for video in doc[video_key]
                            ],
                            strict=True,
                        )
                        videos = list(videos)
                        video_metadata = list(video_metadata)
                        videos_kwargs = {"video_metadata": video_metadata, "do_sample_frames": False}
                    else:
                        videos = None
                        videos_kwargs = {}

                    if images is None and videos is None:
                        # only text prompt
                        return len(
                            processor.tokenizer(
                                text=raw_prompt,
                                add_special_tokens=False,  # avoid adding special tokens
                                return_attention_mask=False,
                            )["input_ids"]
                        )
                    else:
                        # multi-modal prompt
                        return len(
                            processor(text=[raw_prompt], images=images, videos=videos, videos_kwargs=videos_kwargs)[
                                "input_ids"
                            ][0]
                        )

            else:

                def doc2len(doc) -> int:
                    apply_kwargs = dict(**self.apply_chat_template_kwargs)
                    if self.tool_schemas is not None:
                        apply_kwargs["tools"] = self.tool_schemas

                    # Keep explicit tokenization to avoid transformers version default changes.
                    apply_kwargs.pop("tokenize", None)
                    apply_kwargs.pop("return_dict", None)
                    apply_kwargs.pop("return_tensors", None)

                    tokenized_prompt = tokenizer.apply_chat_template(
                        doc[prompt_key], add_generation_prompt=True, tokenize=True, **apply_kwargs
                    )
                    return len(normalize_token_ids(tokenized_prompt))

            filter_kwargs = {}
            if writer_batch_size is not None:
                writer_batch_size = int(writer_batch_size)
                if writer_batch_size <= 0:
                    raise ValueError(f"writer_batch_size must be positive, got {writer_batch_size}.")
                filter_kwargs["writer_batch_size"] = writer_batch_size

            dataframe = dataframe.filter(
                lambda doc: doc2len(doc) <= self.max_prompt_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
                **filter_kwargs,
            )

            print(f"filter dataset len: {len(dataframe)}")
        return dataframe

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()

    def __len__(self):
        return len(self.dataframe)

    def _build_messages(self, example: dict, key: str):
        """Replace <image> and <video> placeholder in messages with corresponding image and video
        which is required by processor.apply_chat_template.
        - <image>: {"type": "image", **image}
        - <video>: {"type": "video", **video}

        Args:
            example: Row dictionary from dataframe.

        Returns:
            messages: List of messages with replaced placeholder.
        """
        messages: list = example[key]
        # When concatenating image and video datasets, get will return None for image or video sample
        images = example.get(self.image_key, None) or []
        videos = example.get(self.video_key, None) or []

        image_offset, video_offset = 0, 0
        for message in messages:
            if not images and not videos:
                continue
            assert self.processor is not None, "processor is needed to process image and video"

            content = message["content"]
            if not isinstance(content, str):
                continue

            content_list = []
            segments = re.split("(<image>|<video>)", content)
            segments = [item for item in segments if item != ""]
            for segment in segments:
                if segment == "<image>":
                    assert image_offset < len(images), f"image_offset {image_offset} >= len(images) {len(images)}"
                    image = images[image_offset]
                    if isinstance(image, Image.Image):
                        image = image.convert("RGB")
                        content_list.append({"type": "image", "image": image})
                    elif isinstance(image, dict):
                        image_payload = copy.deepcopy(image)
                        if "bytes" in image_payload and image_payload.get("bytes") is not None:
                            image_value = image_payload.get("image")
                            if image_value is not None:
                                raise ValueError("Cannot have both `bytes` and `image`")
                            image_payload.pop("image", None)
                            image_payload["image"] = Image.open(BytesIO(image_payload.pop("bytes")))
                        elif image_payload.get("image") is not None:
                            image_payload.pop("bytes", None)
                        else:
                            image_payload.pop("bytes", None)
                            image_payload.pop("image", None)
                        content_list.append({"type": "image", **image_payload})
                    else:
                        raise TypeError(f"image must be dict or PIL.Image, unsupported image type: {type(image)}")
                    image_offset += 1
                elif segment == "<video>":
                    assert video_offset < len(videos), f"video_offset {video_offset} >= len(videos) {len(videos)}"
                    content_list.append({"type": "video", **videos[video_offset]})
                    video_offset += 1
                else:
                    content_list.append({"type": "text", "text": segment})
            message["content"] = content_list

        assert image_offset == len(images), f"image_offset {image_offset} != len(images) {len(images)}"
        assert video_offset == len(videos), f"video_offset {video_offset} != len(videos) {len(videos)}"
        return messages

    def __getitem__(self, item):
        """For rollout, apply_chat_template has been moved to AgentLoop, so we only return raw_prompt here."""
        row_dict: dict = self.dataframe[item]
        row_dict["raw_prompt"] = self._build_messages(row_dict, key=self.prompt_key)
        if self.negative_prompt_key in row_dict:
            row_dict["raw_negative_prompt"] = self._build_messages(row_dict, key=self.negative_prompt_key)
        row_dict["_raw_images"] = copy.deepcopy(row_dict.get(self.image_key, None) or [])
        row_dict["_raw_videos"] = copy.deepcopy(row_dict.get(self.video_key, None) or [])
        image_placeholders, video_placeholders = _count_prompt_placeholders(row_dict["raw_prompt"])
        _maybe_log_dataset_vision(
            "getitem",
            item=item,
            data_source=row_dict.get("data_source", "<unknown>"),
            agent_name=row_dict.get("agent_name", "<unknown>"),
            image_placeholders=image_placeholders,
            video_placeholders=video_placeholders,
            raw_images=_summarize_runtime_media(row_dict["_raw_images"]),
            raw_videos=_summarize_runtime_media(row_dict["_raw_videos"]),
            prompt_preview=_preview_text(row_dict["raw_prompt"]),
        )

        row_dict.pop(self.image_key, None)
        row_dict.pop(self.video_key, None)

        # TODO(wuxibin): We still need a dummy tensor to make sure DataProto.batch is not empty.
        # Remove this after deprecate DataProto by TensorDict.
        row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

        # add index for each prompt
        if "extra_info" not in row_dict or row_dict["extra_info"] is None:
            row_dict["extra_info"] = dict()
        index = row_dict.get("extra_info", {}).get("index", 0)
        tools_kwargs = row_dict.get("extra_info", {}).get("tools_kwargs", {})
        interaction_kwargs = row_dict.get("extra_info", {}).get("interaction_kwargs", {})
        need_tools_kwargs = row_dict.get("extra_info", {}).get("need_tools_kwargs", self.need_tools_kwargs)
        if need_tools_kwargs and not tools_kwargs:
            logger.warning("tools_kwargs is empty for index %s, data source: %s", index, row_dict["data_source"])
        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs
        row_dict["interaction_kwargs"] = interaction_kwargs
        return row_dict

    @classmethod
    async def process_vision_info(
        cls,
        messages: list[dict],
        image_patch_size,
        config: DictConfig,
    ) -> tuple[list[Image.Image], list[tuple[torch.Tensor, dict]]]:
        """Extract images and videos from messages.

        This method is called by AgentLoop (e.g SingleTurnAgentLoop) before apply_chat_template to
        the `raw_prompt` from dataset. User may customize RLHFDataset and override this method to
        support custom vision extraction.

        >>> messages = kwargs["raw_prompt"]
        >>> images, videos = RLHFDataset.process_vision_info(messages, image_patch_size)
        >>> videos, video_metadatas = zip(*videos)
        >>> raw_prompt = processor.apply_chat_template(messages, tokenize=False)
        >>> inputs = processor(text=[raw_prompt], images=images, videos=videos,
        ...                    video_metadata=video_metadatas, do_sample_frames=False)

        Args:
            messages: List of messages from dataset `raw_prompt`.
            image_patch_size: Image patch size for processor.
            config: Config for dataset.

        Returns:
            images: List of images.
            videos: List of videos, each video is a tuple of (video_tensor, video_metadata).
        """
        from qwen_vl_utils import process_vision_info

        images, videos = process_vision_info(messages, image_patch_size=image_patch_size, return_video_metadata=True)
        return images, videos

    def split(self, num_splits: int):
        """
        split the dataset into num_splits sub-datasets
        Args:
            num_splits: specified number of splits
        Returns:
            List[RLHFDataset]: list of RLHFDataset splits
        Raises:
            ValueError: if num_splits is not a positive integer
        """
        if not isinstance(num_splits, int) or num_splits <= 0:
            raise ValueError(f"num_splits must be a positive integer, got {num_splits}")

        if not hasattr(self, "dataframe"):
            raise AttributeError(
                "dataframe not found in RLHFDataset\n"
                "reason: _read_files_and_tokenize() not called or Parquet file loading failed"
            )
        if self.dataframe is None:
            raise ValueError("RLHFDataset dataframe 为 None!")

        total_samples = len(self.dataframe)
        print(f"total_samples: {total_samples}")
        if total_samples == 0:
            raise ValueError("Cannot split an empty dataset")

        # Calculate effective sample count after dropping remainders if needed
        if total_samples % num_splits != 0:
            total_samples = total_samples - (total_samples % num_splits)
            logging.warning(f"Dropping {len(self.dataframe) % num_splits} samples, effective samples: {total_samples}")

        split_size = total_samples // num_splits
        splits = []

        for i in range(num_splits):
            start_idx = i * split_size
            end_idx = (i + 1) * split_size if i < num_splits - 1 else total_samples

            split_dataframe = self.dataframe.select(range(start_idx, end_idx))

            split_dataset = RLHFDataset(
                data_files=self.data_files,
                tokenizer=self.tokenizer,
                config=self.config,
                processor=self.processor,
                max_samples=self.max_samples,
            )
            split_dataset.dataframe = split_dataframe
            split_dataset.serialize_dataset = self.serialize_dataset
            split_dataset.original_data_files = self.original_data_files

            splits.append(split_dataset)

        return splits


def get_dataset_class(data_config: DictConfig):
    """Get RLHF dataset class.

    Args:
        data_config: The data config.

    Returns:
        dataset_cls: The dataset class.
    """

    # Check if a custom dataset class is specified in the data configuration
    # and if the path to the custom class is provided
    if "custom_cls" in data_config and data_config.custom_cls.get("path", None) is not None:
        # Dynamically load the custom dataset class
        dataset_cls = load_extern_object(data_config.custom_cls.path, data_config.custom_cls.name)
        # Verify that the custom dataset class inherits from torch.utils.data.Dataset
        if not issubclass(dataset_cls, Dataset):
            raise TypeError(
                f"The custom dataset class '{data_config.custom_cls.name}' from "
                f"'{data_config.custom_cls.path}' must inherit from torch.utils.data.Dataset"
            )
    else:
        # Use the default RLHFDataset class if no custom class is specified
        dataset_cls = RLHFDataset
    print(f"Using dataset class: {dataset_cls.__name__}")

    return dataset_cls
