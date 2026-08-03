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
"""Raw dataset processors for code-sandbox RLHF conversion.

These processors convert heterogeneous raw records into verl-compatible RLHF
examples with prompt / images / reward_model fields.
"""

from __future__ import annotations

import base64
import json
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from PIL import Image

Processor = Callable[..., dict[str, Any]]
_PROCESSOR_REGISTRY: dict[str, Processor] = {}
_IMAGE_CONTENT_TYPES = {"image", "image_url", "input_image"}
_TEXT_CONTENT_TYPES = {"text", "input_text"}
_DEBUG_VISION_DATASET_ENABLED = os.getenv("VERL_DEBUG_VISION_DATASET", "0") != "0"
_DEBUG_VISION_DATASET_MAX_LOGS = int(os.getenv("VERL_DEBUG_VISION_DATASET_MAX_LOGS", "8"))
_DEBUG_VISION_DATASET_LOG_COUNT = 0


def register_sandbox_dataset_processor(name: str):
    def decorator(fn: Processor) -> Processor:
        _PROCESSOR_REGISTRY[name] = fn
        return fn

    return decorator


def list_sandbox_dataset_processors() -> list[str]:
    return sorted(_PROCESSOR_REGISTRY.keys())


def _maybe_log_dataset_processor(stage: str, **payload) -> None:
    global _DEBUG_VISION_DATASET_LOG_COUNT
    if not _DEBUG_VISION_DATASET_ENABLED or _DEBUG_VISION_DATASET_LOG_COUNT >= _DEBUG_VISION_DATASET_MAX_LOGS:
        return
    _DEBUG_VISION_DATASET_LOG_COUNT += 1
    print(
        f"[vision_data_debug][dataset_processor][pid={os.getpid()}][{stage}] "
        + ", ".join(f"{key}={value}" for key, value in payload.items()),
        flush=True,
    )


def _preview_text(value: Any, limit: int = 160) -> str:
    preview = str(value).replace("\n", "\\n")
    if len(preview) > limit:
        return preview[:limit] + "...(truncated)"
    return preview


def _summarize_images(images: list[dict[str, Any]]) -> str:
    if not images:
        return "[]"
    summary = []
    for idx, image in enumerate(images[:4]):
        if image.get("image") is not None:
            summary.append(f"{idx}:image={type(image['image']).__name__}")
        elif image.get("bytes") is not None:
            try:
                length = len(image["bytes"])
            except TypeError:
                length = "?"
            summary.append(f"{idx}:bytes={length}")
        else:
            summary.append(f"{idx}:keys={sorted(image.keys())}")
    if len(images) > 4:
        summary.append(f"... total={len(images)}")
    return "[" + "; ".join(summary) + "]"


def build_sandbox_rlhf_example(
    *,
    processor_name: str,
    example: dict[str, Any],
    idx: int,
    source_dir: Path,
    agent_name: str = "vlmeval_code_sandbox",
    data_source: str = "DigitalLearningGmbH/MATH-lighteval",
    max_pixels: int | None = None,
) -> dict[str, Any]:
    if processor_name not in _PROCESSOR_REGISTRY:
        available = ", ".join(list_sandbox_dataset_processors())
        raise KeyError(f"Unknown sandbox dataset processor: {processor_name}. Available: {available}")
    return _PROCESSOR_REGISTRY[processor_name](
        example=example,
        idx=idx,
        source_dir=source_dir,
        agent_name=agent_name,
        data_source=data_source,
        max_pixels=max_pixels,
    )


@register_sandbox_dataset_processor("vero_stem")
def build_vero_stem_example(
    *,
    example: dict[str, Any],
    idx: int,
    source_dir: Path,
    agent_name: str = "vlmeval_code_sandbox",
    data_source: str = "DigitalLearningGmbH/MATH-lighteval",
    max_pixels: int | None = None,
) -> dict[str, Any]:
    images = _extract_images(example, source_dir, max_pixels=max_pixels)
    question = _extract_question(example)
    prompt = _build_prompt_messages(
        example=example,
        source_dir=source_dir,
        max_pixels=max_pixels,
        fallback_question=question,
        fallback_images=images,
    )
    if images and "<image>" not in question:
        question = "\n".join(["<image>"] * len(images) + [question])

    question = question.strip()
    answer = _extract_ground_truth(example)
    _maybe_log_dataset_processor(
        "vero_stem",
        idx=idx,
        source_id=example.get("id", idx),
        prompt_messages=len(prompt),
        extracted_images=_summarize_images(images),
        question_has_image_tag="<image>" in question,
        question_preview=_preview_text(question),
    )

    return {
        "data_source": data_source,
        "agent_name": agent_name,
        "prompt": prompt,
        "images": images,
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {
            "split": "train",
            "index": idx,
            "answer": answer,
            "question": question,
            "source_id": str(example.get("id", idx)),
            "processor_name": "vero_stem",
        },
    }


def _build_prompt_messages(
    *,
    example: dict[str, Any],
    source_dir: Path,
    max_pixels: int | None,
    fallback_question: str,
    fallback_images: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    prompt_raw = example.get("prompt")
    prompt_messages = _normalize_prompt_messages(prompt_raw, source_dir=source_dir, max_pixels=max_pixels)
    if prompt_messages:
        return prompt_messages

    question = fallback_question.strip()
    if fallback_images and "<image>" not in question:
        question = "\n".join(["<image>"] * len(fallback_images) + [question]).strip()
    return [{"role": "user", "content": question}]


def _normalize_prompt_messages(
    prompt_raw: Any,
    *,
    source_dir: Path,
    max_pixels: int | None,
) -> list[dict[str, Any]]:
    if prompt_raw is None:
        return []
    if isinstance(prompt_raw, str):
        text = prompt_raw.strip()
        return [{"role": "user", "content": text}] if text else []
    if isinstance(prompt_raw, dict):
        if "messages" in prompt_raw:
            return _normalize_prompt_messages(prompt_raw.get("messages"), source_dir=source_dir, max_pixels=max_pixels)
        message = _normalize_single_prompt_message(prompt_raw, source_dir=source_dir, max_pixels=max_pixels)
        return [message] if message is not None else []
    if isinstance(prompt_raw, (list, tuple)) or hasattr(prompt_raw, "tolist"):
        raw_items = _to_list(prompt_raw)
        if raw_items and all(isinstance(item, dict) and ("role" in item or "content" in item) for item in raw_items):
            messages = []
            for item in raw_items:
                message = _normalize_single_prompt_message(item, source_dir=source_dir, max_pixels=max_pixels)
                if message is not None:
                    messages.append(message)
            return messages

        if _contains_explicit_image_content(prompt_raw):
            content = _normalize_prompt_content_items(prompt_raw, source_dir=source_dir, max_pixels=max_pixels)
        else:
            content = _extract_prompt_content_text(prompt_raw)
        return [{"role": "user", "content": content}] if content else []

    text = str(prompt_raw).strip()
    return [{"role": "user", "content": text}] if text else []


def _normalize_single_prompt_message(
    message_raw: dict[str, Any],
    *,
    source_dir: Path,
    max_pixels: int | None,
) -> dict[str, Any] | None:
    role = _normalize_message_role(message_raw.get("role", "user"))
    content_raw = message_raw.get("content", message_raw)
    if _contains_explicit_image_content(content_raw):
        content = _normalize_prompt_content_items(content_raw, source_dir=source_dir, max_pixels=max_pixels)
    else:
        content = _extract_prompt_content_text(content_raw)
    if not content:
        return None
    return {"role": role, "content": content}


def _normalize_message_role(role_raw: Any) -> str:
    values = _to_list(role_raw)
    for value in values:
        if value is None:
            continue
        role = str(value).strip().lower()
        if role:
            return role
    return "user"


def _normalize_prompt_content_items(
    content_raw: Any,
    *,
    source_dir: Path,
    max_pixels: int | None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if content_raw is None:
        return items
    if isinstance(content_raw, str):
        text = content_raw.strip()
        if text:
            items.append({"type": "text", "text": text})
        return items
    if isinstance(content_raw, dict):
        if _looks_like_image_dict(content_raw):
            normalized = _normalize_image_for_verl(content_raw, source_dir, max_pixels=max_pixels)
            if normalized is not None:
                items.append({"type": "image", **normalized})
            return items

        item_type = str(content_raw.get("type", "")).lower()
        if item_type in _TEXT_CONTENT_TYPES:
            text = content_raw.get("text", content_raw.get("value", content_raw.get("content", "")))
            return _normalize_prompt_content_items(text, source_dir=source_dir, max_pixels=max_pixels)

        if "content" in content_raw:
            return _normalize_prompt_content_items(
                content_raw.get("content"), source_dir=source_dir, max_pixels=max_pixels
            )

        for key in ("text", "value"):
            value = content_raw.get(key)
            if isinstance(value, str) and value.strip():
                items.append({"type": "text", "text": value.strip()})
                return items
        return items

    if isinstance(content_raw, (list, tuple)) or hasattr(content_raw, "tolist"):
        for item in _to_list(content_raw):
            items.extend(_normalize_prompt_content_items(item, source_dir=source_dir, max_pixels=max_pixels))
        return items

    text = str(content_raw).strip()
    if text:
        items.append({"type": "text", "text": text})
    return items


def _extract_question(example: dict[str, Any]) -> str:
    prompt = example.get("prompt")
    if prompt is not None:
        return _extract_prompt_content_text(prompt)
    for key in ("question", "problem", "query", "text"):
        value = example.get(key)
        if value:
            return str(value)
    return ""


def _extract_ground_truth(example: dict[str, Any]) -> str:
    reward_model = example.get("reward_model")
    if isinstance(reward_model, dict) and reward_model.get("ground_truth") is not None:
        return _normalize_text(reward_model["ground_truth"])
    for key in ("answer", "solution", "target", "label"):
        value = example.get(key)
        if value is not None:
            return _normalize_text(value)
    return ""


def _extract_images(example: dict[str, Any], source_dir: Path, max_pixels: int | None = None) -> list[dict[str, Any]]:
    prompt_images = _extract_images_from_prompt(example.get("prompt"), source_dir, max_pixels=max_pixels)
    if prompt_images:
        return prompt_images

    raw_images = []
    for key in ("images", "image"):
        value = example.get(key)
        if value is not None:
            raw_images.extend(_to_list(value))

    images = []
    for image in raw_images:
        normalized = _normalize_image_for_verl(image, source_dir, max_pixels=max_pixels)
        if normalized:
            images.append(normalized)
    return images


def _extract_images_from_prompt(
    prompt_raw: Any, source_dir: Path, max_pixels: int | None = None
) -> list[dict[str, Any]]:
    images = []
    for item in _iter_prompt_content_items(prompt_raw):
        normalized = _normalize_image_for_verl(item, source_dir, max_pixels=max_pixels)
        if normalized:
            images.append(normalized)
    return images


def _normalize_image_for_verl(image: Any, source_dir: Path, max_pixels: int | None = None) -> dict[str, Any] | None:
    if image is None:
        return None
    if isinstance(image, Image.Image):
        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        normalized = {"bytes": buffer.getvalue()}
        if max_pixels is not None:
            normalized["max_pixels"] = max_pixels
        return normalized
    if isinstance(image, dict):
        for key in ("image", "image_url", "source", "data", "file", "file_path", "local_path", "uri", "content"):
            if image.get(key) is not None:
                normalized = _normalize_image_for_verl(image[key], source_dir, max_pixels=max_pixels)
                if normalized and max_pixels is not None and "max_pixels" not in normalized:
                    normalized["max_pixels"] = max_pixels
                return normalized
        if image.get("image") is not None:
            normalized = _normalize_image_for_verl(image["image"], source_dir, max_pixels=max_pixels)
            if normalized and max_pixels is not None and "max_pixels" not in normalized:
                normalized["max_pixels"] = max_pixels
            return normalized
        if image.get("bytes") is not None:
            image_bytes = image["bytes"]
            if isinstance(image_bytes, str):
                decoded = _decode_maybe_base64(image_bytes, allow_short=True)
                if decoded is None:
                    raise ValueError("Expected example['image']['bytes'] to be a valid base64 image string")
                image_bytes = decoded
            normalized = {"bytes": image_bytes}
            if max_pixels is not None:
                normalized["max_pixels"] = max_pixels
            return normalized
        for key in ("path", "src", "url"):
            if image.get(key):
                normalized = {"image": _resolve_image_path(str(image[key]), source_dir)}
                if max_pixels is not None:
                    normalized["max_pixels"] = max_pixels
                return normalized
        normalized = dict(image)
        if max_pixels is not None and "max_pixels" not in normalized:
            normalized["max_pixels"] = max_pixels
        return normalized
    if isinstance(image, (bytes, bytearray, memoryview)):
        normalized = {"bytes": bytes(image)}
        if max_pixels is not None:
            normalized["max_pixels"] = max_pixels
        return normalized
    if isinstance(image, str):
        image_bytes = _decode_maybe_base64(image)
        normalized = {"bytes": image_bytes} if image_bytes is not None else {"image": _resolve_image_path(image, source_dir)}
        if max_pixels is not None:
            normalized["max_pixels"] = max_pixels
        return normalized
    if isinstance(image, (list, tuple)) or hasattr(image, "tolist"):
        nested = [_normalize_image_for_verl(item, source_dir, max_pixels=max_pixels) for item in _to_list(image)]
        nested = [item for item in nested if item]
        return nested[0] if nested else None
    return None


def _extract_prompt_content_text(prompt_raw: Any) -> str:
    segments: list[str] = []
    _append_prompt_segments(prompt_raw, segments)
    return "\n".join(segment for segment in segments if segment).strip()


def _append_prompt_segments(content_raw: Any, segments: list[str]) -> None:
    if content_raw is None:
        return
    if isinstance(content_raw, str):
        text = content_raw.strip()
        if text:
            segments.append(text)
        return
    if isinstance(content_raw, dict):
        if _looks_like_image_dict(content_raw):
            segments.append("<image>")
            return
        for key in ("text", "value"):
            value = content_raw.get(key)
            if isinstance(value, str) and value.strip():
                segments.append(value.strip())
                return
        if "content" in content_raw:
            _append_prompt_segments(content_raw.get("content"), segments)
            return
        return
    if isinstance(content_raw, (list, tuple)) or hasattr(content_raw, "tolist"):
        for item in _to_list(content_raw):
            _append_prompt_segments(item, segments)
        return
    text = str(content_raw).strip()
    if text:
        segments.append(text)


def _iter_prompt_content_items(content_raw: Any):
    if content_raw is None:
        return
    if isinstance(content_raw, dict):
        if _looks_like_image_dict(content_raw):
            image_value = content_raw.get("image", content_raw)
            if image_value is content_raw:
                yield content_raw
            else:
                yield image_value
            return
        if "content" in content_raw:
            yield from _iter_prompt_content_items(content_raw.get("content"))
        return
    if isinstance(content_raw, (list, tuple)) or hasattr(content_raw, "tolist"):
        for item in _to_list(content_raw):
            yield from _iter_prompt_content_items(item)


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    return [value]


def _looks_like_image_dict(content_raw: Any) -> bool:
    if not isinstance(content_raw, dict):
        return False
    item_type = str(content_raw.get("type", "")).lower()
    if item_type in _IMAGE_CONTENT_TYPES:
        return True
    return any(
        content_raw.get(key) is not None
        for key in ("image", "image_url", "bytes", "path", "src", "url", "source", "data", "file", "file_path", "local_path", "uri")
    )


def _contains_explicit_image_content(content_raw: Any) -> bool:
    if content_raw is None:
        return False
    if isinstance(content_raw, dict):
        if _looks_like_image_dict(content_raw):
            return True
        return _contains_explicit_image_content(content_raw.get("content"))
    if isinstance(content_raw, (list, tuple)) or hasattr(content_raw, "tolist"):
        return any(_contains_explicit_image_content(item) for item in _to_list(content_raw))
    return False


def _resolve_image_path(value: str, source_dir: Path) -> str:
    value = value.strip()
    if not value:
        return value
    if value.startswith(("http://", "https://", "data:image/")):
        return value
    path = Path(value)
    if path.is_absolute():
        return str(path)
    resolved = (source_dir / path).resolve()
    return str(resolved) if resolved.exists() else value


def _decode_maybe_base64(value: str, allow_short: bool = False) -> bytes | None:
    value = value.strip()
    if value.startswith("data:image/"):
        _, _, value = value.partition(",")
    if ((not allow_short and len(value) < 128) or not re.fullmatch(r"[A-Za-z0-9+/=\s]+", value)):
        return None
    try:
        return base64.b64decode(value, validate=False)
    except Exception:
        return None


def _normalize_text(value: Any) -> str:
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = json.loads(value)
            except Exception:
                return value
            if isinstance(parsed, list) and parsed:
                return str(parsed[0]).strip()
        return value
    return str(value).strip()
