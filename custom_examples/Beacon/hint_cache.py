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

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any


_CACHE_VERSION = 1


class HintCache:
    def __init__(self, path: str | os.PathLike[str] | None, enabled: bool = True):
        self.path = Path(path).expanduser() if path else None
        self.enabled = bool(enabled and self.path)
        self._lock = threading.Lock()
        self._loaded = False
        self._records: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_env(cls) -> "HintCache":
        # Local JSONL cache; override this path for shared or persistent storage.
        return cls(
            path=os.getenv(
                "BEACON_HINTER_CACHE_PATH",
                ".cache/beacon/hint_cache.jsonl",
            ),
            enabled=_env_flag("BEACON_HINTER_CACHE_ENABLE", default=True),
        )

    def get(self, request: dict[str, Any], result_cls: type[Any]) -> Any | None:
        if not self.enabled:
            return None
        key = self.key_for_request(request)
        with self._lock:
            self._ensure_loaded()
            record = self._records.get(key)
        if not record:
            return None
        result_data = dict(record.get("result") or {})
        result_data["uid"] = str(request.get("uid", result_data.get("uid", "")))
        result_data["from_cache"] = True
        return _build_result(result_cls, result_data)

    def put(self, request: dict[str, Any], result: Any) -> bool:
        if not self.enabled or not _is_cacheable_result(result):
            return False
        key = self.key_for_request(request)
        record = {
            "version": _CACHE_VERSION,
            "key": key,
            "created_at": time.time(),
            "request": _request_metadata(request),
            "result": _result_data(result),
        }
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._ensure_loaded()
            if key in self._records:
                return False
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
            self._records[key] = record
        return True

    def key_for_request(self, request: dict[str, Any]) -> str:
        payload = {
            "version": _CACHE_VERSION,
            "prompt_version": os.getenv("BEACON_HINTER_PROMPT_VERSION", "structured_hint_v2"),
            "question": str(request.get("question") or ""),
            "ground_truth": str(request.get("ground_truth") or ""),
            "raw_images": _fingerprint_value(request.get("raw_images")),
            "extract_mode": str(
                request.get("extract_mode") or os.getenv("BEACON_HINTER_EXTRACT_MODE", "")
            ),
            "extract_subgoals": _extract_subgoals_value(request),
            "include_tool_steps": os.getenv("BEACON_HINTER_INCLUDE_TOOL_STEPS_IN_HINT", ""),
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path or not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = str(record.get("key") or "")
                if key:
                    self._records[key] = record


def _build_result(result_cls: type[Any], result_data: dict[str, Any]) -> Any:
    if dataclasses.is_dataclass(result_cls):
        fields = {field.name for field in dataclasses.fields(result_cls)}
        result_data = {key: value for key, value in result_data.items() if key in fields}
    return result_cls(**result_data)


def _is_cacheable_result(result: Any) -> bool:
    return bool(
        getattr(result, "success", False)
        and getattr(result, "gemini_correct", False)
        and str(getattr(result, "hint", "") or "").strip()
    )


def _result_data(result: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(result):
        raw = dataclasses.asdict(result)
    else:
        raw = dict(getattr(result, "__dict__", {}))
    raw.pop("uid", None)
    raw["from_cache"] = False
    return _json_safe(raw)


def _request_metadata(request: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt_version": os.getenv("BEACON_HINTER_PROMPT_VERSION", "structured_hint_v2"),
        "question": str(request.get("question") or ""),
        "ground_truth": str(request.get("ground_truth") or ""),
        "raw_images_fingerprint": _fingerprint_value(request.get("raw_images")),
        "extract_mode": str(request.get("extract_mode") or os.getenv("BEACON_HINTER_EXTRACT_MODE", "")),
        "extract_subgoals": _extract_subgoals_value(request),
    }


def _extract_subgoals_value(request: dict[str, Any]) -> str:
    value = request.get("extract_subgoals")
    if value is None:
        value = os.getenv("BEACON_HINTER_EXTRACT_SUBGOALS", "")
    return str(value)


def _fingerprint_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return {"type": "bytes", "sha256": hashlib.sha256(value).hexdigest(), "len": len(value)}
    if isinstance(value, dict):
        return {str(key): _fingerprint_value(val) for key, val in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_fingerprint_value(item) for item in value]
    pil_fingerprint = _fingerprint_pil_image(value)
    if pil_fingerprint is not None:
        return pil_fingerprint
    array_fingerprint = _fingerprint_array_like(value)
    if array_fingerprint is not None:
        return array_fingerprint
    return {"type": type(value).__name__, "repr": repr(value)}


def _fingerprint_pil_image(value: Any) -> dict[str, Any] | None:
    if not hasattr(value, "save") or not hasattr(value, "mode") or not hasattr(value, "size"):
        return None
    buffer = io.BytesIO()
    value.convert("RGB").save(buffer, format="PNG")
    data = buffer.getvalue()
    return {
        "type": "pil_image",
        "mode": str(value.mode),
        "size": list(value.size),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _fingerprint_array_like(value: Any) -> dict[str, Any] | None:
    if not hasattr(value, "tobytes"):
        return None
    try:
        data = value.tobytes()
    except Exception:
        return None
    return {
        "type": type(value).__name__,
        "shape": list(getattr(value, "shape", [])),
        "dtype": str(getattr(value, "dtype", "")),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    pil_fingerprint = _fingerprint_pil_image(value)
    if pil_fingerprint is not None:
        return pil_fingerprint
    array_fingerprint = _fingerprint_array_like(value)
    if array_fingerprint is not None:
        return array_fingerprint
    return repr(value)


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}
