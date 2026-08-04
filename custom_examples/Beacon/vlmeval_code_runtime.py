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
"""Ray-free runtime utilities for the VLMEvalKit-style Beacon code loop."""

from __future__ import annotations

import asyncio
import ast
import base64
import contextlib
import copy
import io
import json
import logging
import multiprocessing as mp
import os
import queue
import re
import signal
import subprocess
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from PIL import Image

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"^```(?:python|py)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
IMAGE_REF_RE = re.compile(r"^[qg]\d+$")
_DEBUG_VISION_INFO_ENABLED = os.getenv("VERL_DEBUG_VISION_INFO", "1") != "0"
_DEBUG_VISION_INFO_MAX_LOGS = int(os.getenv("VERL_DEBUG_VISION_INFO_MAX_LOGS", "8"))
_DEBUG_VISION_INFO_LOG_COUNT = 0
_DEBUG_AGENT_STAGE_ENABLED = os.getenv("VERL_DEBUG_AGENT_LOOP_STAGE", "0") != "0"
_DEBUG_AGENT_STAGE_MAX_LOGS = int(os.getenv("VERL_DEBUG_AGENT_LOOP_STAGE_MAX_LOGS", "512"))
_DEBUG_AGENT_STAGE_LOG_COUNT = 0
_DEBUG_TOOL_PREVIEW_MAX_CHARS = int(os.getenv("VERL_DEBUG_TOOL_PREVIEW_MAX_CHARS", "20000"))
_SANDBOX_EXEC_TIMEOUT_SECONDS = float(os.getenv("VERL_SANDBOX_EXEC_TIMEOUT", "180"))
_SANDBOX_EXEC_MODE = os.getenv("VERL_SANDBOX_EXEC_MODE", "process").strip().lower()
_SANDBOX_MP_CONTEXT = os.getenv("VERL_SANDBOX_MP_CONTEXT", "fork" if hasattr(os, "fork") else "spawn")
_SANDBOX_KILL_GRACE_SECONDS = float(os.getenv("VERL_SANDBOX_KILL_GRACE_SECONDS", "2"))
_SANDBOX_OUTPUT_DIR = os.getenv("VERL_SANDBOX_OUTPUT_DIR", "sandbox_outputs").strip() or "sandbox_outputs"


@dataclass
class SandboxExecutionResult:
    text: str
    generated_refs: list[str] = field(default_factory=list)
    generated_images: list[Image.Image] = field(default_factory=list)
    error: str | None = None
    registry_snapshot: dict[str, Any] | None = None


class SandboxExecutionTimeout(TimeoutError):
    """Raised when one sandbox code execution exceeds the configured timeout."""


@contextlib.contextmanager
def _sandbox_execution_timeout(seconds: float):
    if seconds <= 0 or threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_timeout(signum, frame):
        raise SandboxExecutionTimeout(f"Sandbox code execution timed out after {seconds:g} seconds.")

    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if old_timer[0] > 0 or old_timer[1] > 0:
            signal.setitimer(signal.ITIMER_REAL, *old_timer)


def _resolve_sandbox_output_dir(output_dir: str | os.PathLike | None = None) -> str:
    raw_output_dir = os.fspath(output_dir) if output_dir is not None else _SANDBOX_OUTPUT_DIR
    raw_output_dir = raw_output_dir.strip() or "sandbox_outputs"
    expanded_output_dir = os.path.expanduser(raw_output_dir)
    if os.path.isabs(expanded_output_dir):
        return expanded_output_dir
    return os.path.abspath(os.path.join(_REPO_ROOT, expanded_output_dir))


@contextlib.contextmanager
def _sandbox_working_directory(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    previous_cwd = os.getcwd()
    os.chdir(output_dir)
    try:
        yield
    finally:
        os.chdir(previous_cwd)


def _maybe_log_vision_info(stage: str, **payload) -> None:
    global _DEBUG_VISION_INFO_LOG_COUNT
    if not _DEBUG_VISION_INFO_ENABLED or _DEBUG_VISION_INFO_LOG_COUNT >= _DEBUG_VISION_INFO_MAX_LOGS:
        return
    _DEBUG_VISION_INFO_LOG_COUNT += 1
    print(
        f"[vision_info_debug][vlmeval][pid={os.getpid()}][{stage}] "
        + ", ".join(f"{key}={value}" for key, value in payload.items()),
        flush=True,
    )


def _preview_text(text: Any, limit: int = 180) -> str:
    if text is None:
        return "<none>"
    preview = str(text).replace("\n", "\\n")
    if len(preview) > limit:
        return preview[:limit] + "...(truncated)"
    return preview


def _maybe_log_agent_stage(stage: str, **payload) -> None:
    global _DEBUG_AGENT_STAGE_LOG_COUNT
    if not _DEBUG_AGENT_STAGE_ENABLED or _DEBUG_AGENT_STAGE_LOG_COUNT >= _DEBUG_AGENT_STAGE_MAX_LOGS:
        return
    _DEBUG_AGENT_STAGE_LOG_COUNT += 1
    value_limits = {
        "code_preview": _DEBUG_TOOL_PREVIEW_MAX_CHARS,
        "response_preview": _DEBUG_TOOL_PREVIEW_MAX_CHARS,
    }
    print(
        f"[agent_stage_debug][vlmeval][pid={os.getpid()}][{stage}] "
        + ", ".join(
            f"{key}={_preview_text(value, limit=value_limits.get(key, 220))}" for key, value in payload.items()
        ),
        flush=True,
    )


def _to_object_list(value: Any) -> list[Any]:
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


def _decode_image_bytes(value: str | bytes | bytearray | memoryview) -> bytes:
    if isinstance(value, memoryview):
        return value.tobytes()
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        normalized = value.strip()
        if normalized.startswith("data:image/"):
            _, _, normalized = normalized.partition(",")
        try:
            return base64.b64decode(normalized, validate=False)
        except Exception:
            return normalized.encode("latin1")
    raise TypeError(f"Unsupported image bytes type: {type(value)!r}")


def _coerce_message_image_item(image: Any) -> dict[str, Any]:
    if isinstance(image, Image.Image):
        return {"type": "image", "image": image.convert("RGB")}
    if isinstance(image, dict):
        payload = copy.deepcopy(image)
        if "bytes" in payload and "image" not in payload:
            payload["image"] = Image.open(BytesIO(_decode_image_bytes(payload.pop("bytes")))).convert("RGB")
        return {"type": "image", **payload}
    if isinstance(image, (str, os.PathLike)):
        return {"type": "image", "image": os.fspath(image)}
    raise TypeError(f"Unsupported raw image type for runtime placeholder materialization: {type(image)!r}")


def _coerce_runtime_image(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, dict):
        if image.get("image") is not None:
            return _coerce_runtime_image(image["image"])
        if image.get("bytes") is not None:
            return Image.open(BytesIO(_decode_image_bytes(image["bytes"]))).convert("RGB")
        for key in ("image_url", "source", "data", "file", "file_path", "local_path", "uri", "path", "src", "url"):
            if image.get(key) is not None:
                return _coerce_runtime_image(image[key])
    if isinstance(image, (str, os.PathLike)):
        return Image.open(os.fspath(image)).convert("RGB")
    raise TypeError(f"Unsupported raw image type for runtime image coercion: {type(image)!r}")


def _coerce_runtime_images(images: Any) -> list[Image.Image]:
    output = []
    for image in _to_object_list(images):
        output.append(_coerce_runtime_image(image))
    return output


def _summarize_media_list(items: Any) -> str:
    values = _to_object_list(items)
    if not values:
        return "[]"
    summary = []
    for idx, item in enumerate(values[:4]):
        if isinstance(item, Image.Image):
            summary.append(f"{idx}:PIL{item.size}")
        elif isinstance(item, dict):
            if item.get("bytes") is not None:
                image_bytes = item["bytes"]
                try:
                    length = len(image_bytes)
                except TypeError:
                    length = "?"
                summary.append(f"{idx}:dict(bytes,len={length})")
            elif item.get("image") is not None:
                summary.append(f"{idx}:dict(image={type(item['image']).__name__})")
            else:
                summary.append(f"{idx}:dict(keys={sorted(item.keys())})")
        else:
            summary.append(f"{idx}:{type(item).__name__}")
    if len(values) > 4:
        summary.append(f"... total={len(values)}")
    return "[" + "; ".join(summary) + "]"


def _summarize_multi_modal_data(multi_modal_data: dict[str, Any]) -> str:
    images = multi_modal_data.get("images")
    videos = multi_modal_data.get("videos")
    return (
        f"images={_summarize_media_list(images)}, "
        f"videos_count={len(videos) if videos is not None else 0}, "
        f"keys={sorted(multi_modal_data.keys())}"
    )


def _count_runtime_media_placeholders(messages: list[dict[str, Any]]) -> tuple[int, int]:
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


def _messages_expect_runtime_images(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and "<image>" in content:
            return True
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "image":
                    return True
    return False


def _materialize_runtime_media_placeholders(
    messages: list[dict[str, Any]],
    *,
    images: list[Any] | None = None,
    videos: list[Any] | None = None,
) -> None:
    image_offset = 0
    video_offset = 0
    images = _to_object_list(images)
    videos = _to_object_list(videos)

    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if "<image>" not in content and "<video>" not in content:
            continue

        parts: list[dict[str, Any]] = []
        for segment in re.split("(<image>|<video>)", content):
            if not segment:
                continue
            if segment == "<image>":
                if image_offset < len(images):
                    parts.append(_coerce_message_image_item(images[image_offset]))
                    image_offset += 1
                else:
                    parts.append({"type": "text", "text": segment})
            elif segment == "<video>":
                if video_offset < len(videos):
                    parts.append({"type": "video", **copy.deepcopy(videos[video_offset])})
                    video_offset += 1
                else:
                    parts.append({"type": "text", "text": segment})
            else:
                parts.append({"type": "text", "text": segment})
        message["content"] = parts


class RuntimeImageRegistry:
    """Runtime mapping between symbolic refs and PIL images."""

    def __init__(self) -> None:
        self._refs: dict[str, Image.Image] = {}
        self._question_count = 0
        self._generated_count = 0

    def register_question_images(self, images: list[Image.Image] | None) -> dict[str, Image.Image]:
        registered = {}
        for image in images or []:
            ref = f"q{self._question_count}"
            self._question_count += 1
            registered[ref] = self._coerce_image(image)
            self._refs[ref] = registered[ref]
        return registered

    def register_generated_image(self, image: Any) -> tuple[str, Image.Image]:
        ref = f"g{self._generated_count}"
        self._generated_count += 1
        pil_image = self._coerce_image(image)
        self._refs[ref] = pil_image
        return ref, pil_image

    def resolve(self, ref: str) -> Image.Image:
        if ref not in self._refs:
            _maybe_log_vision_info("missing_image_ref", requested_ref=ref, available_refs=self.list_refs())
            raise KeyError(f"Unknown image ref: {ref}. Available refs: {', '.join(self.list_refs()) or '<none>'}")
        return self._refs[ref].copy()

    def list_refs(self) -> list[str]:
        return list(self._refs.keys())

    def question_count(self) -> int:
        return self._question_count

    def describe_refs(self) -> str:
        refs = self.list_refs()
        if not refs:
            return "No runtime image refs are currently available."
        question_refs = [ref for ref in refs if ref.startswith("q")]
        generated_refs = [ref for ref in refs if ref.startswith("g")]
        lines = []
        if question_refs:
            lines.append("Original image refs: " + ", ".join(question_refs))
        if generated_refs:
            lines.append("Generated image refs: " + ", ".join(generated_refs))
        return "\n".join(lines)

    def snapshot(self) -> dict[str, Any]:
        return {
            "refs": {ref: image.copy() for ref, image in self._refs.items()},
            "question_count": self._question_count,
            "generated_count": self._generated_count,
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, Any]) -> "RuntimeImageRegistry":
        registry = cls()
        registry.replace_from_snapshot(snapshot)
        return registry

    def replace_from_snapshot(self, snapshot: dict[str, Any]) -> None:
        self._refs = {ref: image.copy() for ref, image in snapshot.get("refs", {}).items()}
        self._question_count = int(snapshot.get("question_count", 0))
        self._generated_count = int(snapshot.get("generated_count", 0))

    def _coerce_image(self, image: Any) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, dict):
            return _coerce_runtime_image(image)
        if isinstance(image, (str, os.PathLike)):
            return Image.open(image).convert("RGB")
        raise TypeError(f"Expected PIL image or image path, got {type(image)!r}")


class SandboxSessionExecutor:
    """Small local Python executor with notebook-style state.

    This is intentionally a minimal local backend. It keeps state in-process for
    one agent-loop trajectory. For hardened isolation, wrap this class with a
    Sandbox Fusion client later while preserving the same protocol surface.
    """

    class _QuestionImages:
        def __init__(self, registry: RuntimeImageRegistry) -> None:
            self._registry = registry

        def __getitem__(self, index: int | slice) -> Image.Image | list[Image.Image]:
            if isinstance(index, slice):
                return [self[idx] for idx in range(*index.indices(len(self)))]
            return self._registry.resolve(f"q{int(index)}")

        def __len__(self) -> int:
            return self._registry.question_count()

    def __init__(self, image_registry: RuntimeImageRegistry, output_dir: str | os.PathLike | None = None) -> None:
        self.image_registry = image_registry
        self.output_dir = _resolve_sandbox_output_dir(output_dir)
        self.globals: dict[str, Any] = {
            "__name__": "__main__",
            "get_image": self.image_registry.resolve,
            "images": self._QuestionImages(self.image_registry),
            "Image": Image,
            "sandbox_output_dir": self.output_dir,
        }
        self._worker_proc: mp.Process | None = None
        self._request_queue: mp.Queue | None = None
        self._response_queue: mp.Queue | None = None
        self._request_id = 0

    def _image_open_with_refs(self, fp: Any, *args, **kwargs) -> Image.Image:
        if isinstance(fp, (str, os.PathLike)):
            ref = os.fspath(fp)
            if IMAGE_REF_RE.fullmatch(ref):
                return self.image_registry.resolve(ref)
        return self._original_image_open(fp, *args, **kwargs)

    def execute(self, code: str) -> SandboxExecutionResult:
        if _SANDBOX_EXEC_MODE in {"inline", "inprocess", "in_process"}:
            return self._execute_in_process(code)
        return self._execute_in_worker_process(code)

    async def execute_async(self, code: str) -> SandboxExecutionResult:
        if _SANDBOX_EXEC_MODE in {"inline", "inprocess", "in_process"}:
            return self._execute_in_process(code)
        return await self._execute_in_worker_process_async(code)

    def _execute_in_worker_process(self, code: str) -> SandboxExecutionResult:
        self._ensure_worker_process()
        assert self._request_queue is not None
        assert self._response_queue is not None

        self._request_id += 1
        request_id = self._request_id
        self._request_queue.put((request_id, code))
        timeout = _SANDBOX_EXEC_TIMEOUT_SECONDS if _SANDBOX_EXEC_TIMEOUT_SECONDS > 0 else None

        try:
            response_request_id, result = self._response_queue.get(timeout=timeout)
            while response_request_id != request_id:
                response_request_id, result = self._response_queue.get(timeout=timeout)
        except queue.Empty:
            self._terminate_worker_process()
            message = f"Sandbox code execution timed out after {_SANDBOX_EXEC_TIMEOUT_SECONDS:g} seconds."
            return SandboxExecutionResult(text=f"error:\n{message}", error=message)
        except Exception:
            self._terminate_worker_process()
            error = traceback.format_exc()
            return SandboxExecutionResult(text="error:\n" + error.rstrip(), error=error)

        if result.registry_snapshot is not None:
            self.image_registry.replace_from_snapshot(result.registry_snapshot)
        return result

    async def _execute_in_worker_process_async(self, code: str) -> SandboxExecutionResult:
        self._ensure_worker_process()
        assert self._request_queue is not None
        assert self._response_queue is not None

        self._request_id += 1
        request_id = self._request_id
        self._request_queue.put((request_id, code))
        timeout = _SANDBOX_EXEC_TIMEOUT_SECONDS if _SANDBOX_EXEC_TIMEOUT_SECONDS > 0 else None
        deadline = None if timeout is None else time.monotonic() + timeout

        try:
            while True:
                try:
                    response_request_id, result = self._response_queue.get_nowait()
                except queue.Empty:
                    if deadline is not None and time.monotonic() >= deadline:
                        self._terminate_worker_process()
                        message = f"Sandbox code execution timed out after {_SANDBOX_EXEC_TIMEOUT_SECONDS:g} seconds."
                        return SandboxExecutionResult(text=f"error:\n{message}", error=message)
                    await asyncio.sleep(0.05)
                    continue

                if response_request_id != request_id:
                    continue

                if result.registry_snapshot is not None:
                    self.image_registry.replace_from_snapshot(result.registry_snapshot)
                return result
        except asyncio.CancelledError:
            self._terminate_worker_process()
            raise
        except Exception:
            self._terminate_worker_process()
            error = traceback.format_exc()
            return SandboxExecutionResult(text="error:\n" + error.rstrip(), error=error)

    def _ensure_worker_process(self) -> None:
        if self._worker_proc is not None and self._worker_proc.is_alive():
            return

        ctx = mp.get_context(_SANDBOX_MP_CONTEXT)
        self._request_queue = ctx.Queue()
        self._response_queue = ctx.Queue()
        self._worker_proc = ctx.Process(
            target=_sandbox_worker_main,
            args=(self._request_queue, self._response_queue, self.image_registry.snapshot(), self.output_dir),
            daemon=True,
        )
        self._worker_proc.start()

    def _terminate_worker_process(self) -> None:
        proc = self._worker_proc
        self._worker_proc = None
        self._request_queue = None
        self._response_queue = None
        if proc is None:
            return
        if not proc.is_alive():
            proc.join(timeout=0)
            return
        try:
            if hasattr(os, "killpg"):
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
            else:
                proc.terminate()
            proc.join(timeout=_SANDBOX_KILL_GRACE_SECONDS)
            if proc.is_alive():
                if hasattr(os, "killpg"):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
                else:
                    proc.kill()
                proc.join(timeout=_SANDBOX_KILL_GRACE_SECONDS)
        except ProcessLookupError:
            return
        except Exception:
            logger.warning("Failed to terminate sandbox worker process", exc_info=True)

    def close(self) -> None:
        if self._request_queue is not None:
            try:
                self._request_queue.put(None)
            except Exception:
                pass
        self._terminate_worker_process()

    def __del__(self):
        try:
            self.close()
        except BaseException:
            pass

    def _execute_in_process(self, code: str) -> SandboxExecutionResult:
        code = _strip_code_fence(code)
        stdout = io.StringIO()
        stderr = io.StringIO()
        last_value = None
        error = None
        self._original_image_open = Image.open
        original_popen = subprocess.Popen
        spawned_processes: list[subprocess.Popen] = []

        def _tracking_popen(*args, **kwargs):
            kwargs.setdefault("start_new_session", True)
            proc = original_popen(*args, **kwargs)
            spawned_processes.append(proc)
            return proc

        try:
            Image.open = self._image_open_with_refs
            subprocess.Popen = _tracking_popen
            tree = ast.parse(code, mode="exec")
            body = list(tree.body)
            with (
                _sandbox_working_directory(self.output_dir),
                _sandbox_execution_timeout(_SANDBOX_EXEC_TIMEOUT_SECONDS),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                if body and isinstance(body[-1], ast.Expr):
                    exec_tree = ast.Module(body=body[:-1], type_ignores=[])
                    ast.fix_missing_locations(exec_tree)
                    if exec_tree.body:
                        exec(compile(exec_tree, "<vlmeval-sandbox>", "exec"), self.globals, self.globals)
                    expr = ast.Expression(body[-1].value)
                    ast.fix_missing_locations(expr)
                    last_value = eval(compile(expr, "<vlmeval-sandbox>", "eval"), self.globals, self.globals)
                else:
                    exec(compile(tree, "<vlmeval-sandbox>", "exec"), self.globals, self.globals)
        except Exception:
            error = traceback.format_exc()
        finally:
            Image.open = self._original_image_open
            subprocess.Popen = original_popen
            _cleanup_spawned_processes(spawned_processes)

        generated_refs, generated_images = self._register_generated_images(last_value)

        result_parts = []
        if stdout.getvalue():
            result_parts.append("stdout:\n" + stdout.getvalue().rstrip())
        if stderr.getvalue():
            result_parts.append("stderr:\n" + stderr.getvalue().rstrip())
        if error:
            result_parts.append("error:\n" + error.rstrip())
        elif generated_refs:
            result_parts.append("generated_images: " + ", ".join(generated_refs))
        elif last_value is not None:
            result_parts.append("result:\n" + _safe_repr(last_value))
        if not result_parts:
            result_parts.append("result:\n<no output>")

        return SandboxExecutionResult(
            text="\n\n".join(result_parts),
            generated_refs=generated_refs,
            generated_images=generated_images,
            error=error,
            registry_snapshot=self.image_registry.snapshot(),
        )

    def _register_generated_images(self, value: Any) -> tuple[list[str], list[Image.Image]]:
        refs: list[str] = []
        images: list[Image.Image] = []

        for image in self._iter_images(value):
            ref, pil_image = self.image_registry.register_generated_image(image)
            refs.append(ref)
            images.append(pil_image)

        # Catch common matplotlib workflows where the figure was created but not
        # explicitly returned as the final expression.
        if not refs:
            for image in self._collect_open_matplotlib_figures():
                ref, pil_image = self.image_registry.register_generated_image(image)
                refs.append(ref)
                images.append(pil_image)

        return refs, images

    def _iter_images(self, value: Any):
        if value is None:
            return
        if isinstance(value, Image.Image):
            yield value
            return
        if _looks_like_matplotlib_figure(value):
            yield _matplotlib_figure_to_image(value)
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                yield from self._iter_images(item)

    def _collect_open_matplotlib_figures(self) -> list[Image.Image]:
        try:
            import matplotlib.pyplot as plt
        except Exception:
            return []

        images = []
        try:
            for figure_id in plt.get_fignums():
                figure = plt.figure(figure_id)
                images.append(_matplotlib_figure_to_image(figure))
            plt.close("all")
        except Exception:
            logger.debug("Failed to collect matplotlib figures", exc_info=True)
        return images


def _cleanup_spawned_processes(processes: list[subprocess.Popen]) -> None:
    for proc in processes:
        if proc.poll() is not None:
            continue
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            continue
        except Exception:
            logger.debug("Failed to terminate sandbox child process", exc_info=True)

    for proc in processes:
        if proc.poll() is not None:
            continue
        try:
            proc.wait(timeout=_SANDBOX_KILL_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                if hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                continue
            except Exception:
                logger.debug("Failed to kill sandbox child process", exc_info=True)
        except Exception:
            logger.debug("Failed to wait for sandbox child process", exc_info=True)


def _sandbox_worker_main(
    request_queue: mp.Queue,
    response_queue: mp.Queue,
    registry_snapshot: dict[str, Any],
    output_dir: str,
) -> None:
    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(signum, signal.SIG_DFL)
        except Exception:
            pass

    if hasattr(os, "setsid"):
        try:
            os.setsid()
        except Exception:
            pass

    registry = RuntimeImageRegistry.from_snapshot(registry_snapshot)
    executor = SandboxSessionExecutor(registry, output_dir=output_dir)
    while True:
        item = request_queue.get()
        if item is None:
            executor.close()
            return
        request_id, code = item
        result = executor._execute_in_process(code)
        response_queue.put((request_id, result))


def _extract_latest_tool_code(text: str) -> str | None:
    matches = TOOL_CALL_RE.findall(text)
    if not matches:
        return None
    payload = matches[-1].strip()
    if not payload:
        return None

    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return _strip_code_fence(payload)

    if isinstance(parsed, dict):
        if isinstance(parsed.get("code"), str):
            return parsed["code"]
        arguments = parsed.get("arguments")
        if isinstance(arguments, dict) and isinstance(arguments.get("code"), str):
            return arguments["code"]
        if isinstance(arguments, str):
            try:
                arguments_obj = json.loads(arguments)
            except json.JSONDecodeError:
                return arguments
            if isinstance(arguments_obj, dict) and isinstance(arguments_obj.get("code"), str):
                return arguments_obj["code"]
    return _strip_code_fence(payload)


def _extract_answer(text: str) -> str | None:
    matches = ANSWER_RE.findall(text)
    if not matches:
        return None
    answer = matches[-1].strip()
    return answer or None


def _fallback_plain_answer(text: str) -> str:
    text = TOOL_CALL_RE.sub("", text)
    text = re.sub(r"<tool_response>.*?</tool_response>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?observation>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</?answer>", "", text, flags=re.IGNORECASE)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text.strip()


def _strip_code_fence(code: str) -> str:
    code = code.strip()
    match = CODE_FENCE_RE.match(code)
    if match:
        return match.group(1).strip()
    return code


def _safe_repr(value: Any) -> str:
    try:
        if isinstance(value, str):
            return value
        return repr(value)
    except Exception:
        return f"<unrepresentable {type(value).__name__}>"


def _looks_like_matplotlib_figure(value: Any) -> bool:
    return hasattr(value, "savefig") and value.__class__.__name__.lower().endswith("figure")


def _matplotlib_figure_to_image(figure: Any) -> Image.Image:
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        figure.savefig(tmp.name, bbox_inches="tight")
        tmp.seek(0)
        return Image.open(tmp.name).convert("RGB").copy()
