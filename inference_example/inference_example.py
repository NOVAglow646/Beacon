#!/usr/bin/env python3
"""Run Beacon with the same offline vLLM engine used by VLMEvalKit."""

from __future__ import annotations

import inspect
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor

from custom_examples.Beacon.prompts.system_prompt import SYSTEM_PROMPT
from custom_examples.Beacon.vlmeval_code_runtime import (
    RuntimeImageRegistry,
    SandboxSessionExecutor,
    _extract_answer,
    _extract_latest_tool_code,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ID = os.environ.get("BEACON_EXAMPLE_ID", "example1").strip()
QUESTIONS_DIR = REPO_ROOT / "inference_example/questions"
OUTPUT_IMAGE_DIR = REPO_ROOT / "inference_example/output_images"


def _load_example(example_id: str) -> dict[str, str]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", example_id):
        raise ValueError(
            "BEACON_EXAMPLE_ID may contain only letters, numbers, underscores, and hyphens; "
            f"current value: {example_id!r}"
        )

    question_file = QUESTIONS_DIR / f"{example_id}.json"
    if not question_file.is_file():
        raise FileNotFoundError(f"Question JSON does not exist: {question_file}")

    try:
        payload = json.loads(question_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid question JSON: {question_file}: {exc}") from exc

    if not isinstance(payload, dict):
        raise TypeError(f"Question JSON must contain an object: {question_file}")

    image_path_value = payload.get("image_path")
    question = payload.get("question")
    if not isinstance(image_path_value, str) or not image_path_value.strip():
        raise ValueError(f"Question JSON requires a non-empty string field 'image_path': {question_file}")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"Question JSON requires a non-empty string field 'question': {question_file}")

    image_path = Path(image_path_value).expanduser()
    if not image_path.is_absolute():
        image_path = question_file.parent / image_path

    return {
        "image": str(image_path.resolve()),
        "question": question.strip(),
    }


EXAMPLE = _load_example(EXAMPLE_ID)

# Local Beacon checkpoint. Set BEACON_MODEL_PATH instead of editing this value.
MODEL_PATH = os.environ.get("BEACON_MODEL_PATH", "/path/to/Beacon/checkpoint")
MAX_TOOL_CALLS = int(os.environ.get("BEACON_MAX_TOOL_CALLS", "12"))
MAX_NEW_TOKENS = int(os.environ.get("BEACON_MAX_NEW_TOKENS", "8192"))
TEMPERATURE = float(os.environ.get("BEACON_TEMPERATURE", "0.7"))
TOP_P = float(os.environ.get("BEACON_TOP_P", "0.8"))
TOP_K = int(os.environ.get("BEACON_TOP_K", "20"))
REPETITION_PENALTY = float(os.environ.get("BEACON_REPETITION_PENALTY", "1.0"))
PRESENCE_PENALTY = float(os.environ.get("BEACON_PRESENCE_PENALTY", "1.5"))
SEED = int(os.environ.get("BEACON_SEED", "0"))
MAX_MODEL_LEN = os.environ.get("BEACON_MAX_MODEL_LEN", "").strip()
MAX_NUM_SEQS = int(os.environ.get("BEACON_VLLM_MAX_NUM_SEQS", "1"))
MAX_IMAGE_INPUTS = int(os.environ.get("BEACON_VLLM_MAX_IMAGE_INPUTS", "24"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("BEACON_GPU_MEMORY_UTILIZATION", "0.9"))
TENSOR_PARALLEL_SIZE = int(
    os.environ.get("BEACON_TENSOR_PARALLEL_SIZE", str(torch.cuda.device_count() or 1))
)

# Match VLMEvalKit's code-execution-safe vLLM defaults. These must be set
# before constructing vLLM's engine workers.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_USE_V1", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL | re.IGNORECASE)


def _validate_paths() -> None:
    if not os.path.isdir(MODEL_PATH):
        raise FileNotFoundError(
            "Set BEACON_MODEL_PATH to a local Beacon checkpoint directory; "
            f"current value: {MODEL_PATH!r}"
        )
    if not os.path.isfile(EXAMPLE["image"]):
        raise FileNotFoundError(
            "The bundled example image is missing; "
            f"current value: {EXAMPLE['image']!r}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Beacon vLLM inference requires at least one visible CUDA GPU.")
    if MAX_TOOL_CALLS < 0:
        raise ValueError("BEACON_MAX_TOOL_CALLS must be non-negative.")
    if MAX_NEW_TOKENS < 1:
        raise ValueError("BEACON_MAX_NEW_TOKENS must be at least 1.")
    if TEMPERATURE < 0:
        raise ValueError("BEACON_TEMPERATURE must be non-negative.")
    if not 0 < TOP_P <= 1:
        raise ValueError("BEACON_TOP_P must be in the interval (0, 1].")
    if TOP_K == 0 or TOP_K < -1:
        raise ValueError("BEACON_TOP_K must be -1 (disabled) or a positive integer.")
    if REPETITION_PENALTY <= 0:
        raise ValueError("BEACON_REPETITION_PENALTY must be positive.")
    if not -2 <= PRESENCE_PENALTY <= 2:
        raise ValueError("BEACON_PRESENCE_PENALTY must be in the interval [-2, 2].")
    if SEED < 0:
        raise ValueError("BEACON_SEED must be non-negative.")
    if MAX_NUM_SEQS < 1:
        raise ValueError("BEACON_VLLM_MAX_NUM_SEQS must be at least 1.")
    if MAX_IMAGE_INPUTS < 1:
        raise ValueError("BEACON_VLLM_MAX_IMAGE_INPUTS must be at least 1.")
    if TENSOR_PARALLEL_SIZE < 1:
        raise ValueError("BEACON_TENSOR_PARALLEL_SIZE must be at least 1.")
    if not 0 < GPU_MEMORY_UTILIZATION <= 1:
        raise ValueError("BEACON_GPU_MEMORY_UTILIZATION must be in the interval (0, 1].")
    if MAX_MODEL_LEN and int(MAX_MODEL_LEN) < 1:
        raise ValueError("BEACON_MAX_MODEL_LEN must be at least 1 when set.")


def _append_content(
    messages: list[dict[str, Any]],
    role: str,
    content: list[dict[str, Any]],
) -> None:
    if messages and messages[-1]["role"] == role:
        messages[-1]["content"].extend(content)
    else:
        messages.append({"role": role, "content": content})


def _save_runtime_image(ref: str, image: Image.Image) -> Path:
    """Persist a qN/gN runtime image using the example ID as its prefix."""
    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_IMAGE_DIR / f"{EXAMPLE_ID}_{ref}.png"
    image.convert("RGB").save(output_path, format="PNG")
    print(f"[saved runtime image] ref={ref}, path={output_path}", flush=True)
    return output_path


def _chat_template(processor, messages: list[dict[str, Any]]) -> str:
    continue_assistant = messages[-1]["role"] == "assistant"
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=not continue_assistant,
    )
    # Qwen chat templates close the last assistant turn. Remove that suffix
    # when a generation needs to continue after an <observation> block.
    if continue_assistant and text.endswith("<|im_end|>\n"):
        text = text[: -len("<|im_end|>\n")]
    return text


def _prepare_request(processor, messages: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError as exc:
        raise ImportError("Install qwen-vl-utils before running this example.") from exc

    text = _chat_template(processor, messages)
    images, videos, video_kwargs = process_vision_info(
        messages,
        image_patch_size=16,
        return_video_kwargs=True,
        return_video_metadata=True,
    )

    multimodal_data: dict[str, Any] = {}
    if images is not None:
        multimodal_data["image"] = images
    if videos is not None:
        multimodal_data["video"] = videos

    request: dict[str, Any] = {"prompt": text}
    if multimodal_data:
        request["multi_modal_data"] = multimodal_data
    if video_kwargs:
        request["mm_processor_kwargs"] = video_kwargs
    return request


def _accepts_kwarg(callable_obj, name: str) -> bool:
    try:
        parameters = inspect.signature(callable_obj).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == name or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _build_vllm():
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError(
            'Install the Beacon inference extra before running this example: '
            'pip install -e ".[beacon_inference]"'
        ) from exc

    if os.path.isdir(MODEL_PATH):
        # Prevent an inherited setting from treating an absolute checkpoint
        # path as a ModelScope model ID.
        os.environ["VLLM_USE_MODELSCOPE"] = "False"

    llm_kwargs: dict[str, Any] = {
        "model": MODEL_PATH,
        "tokenizer": MODEL_PATH,
        "max_num_seqs": MAX_NUM_SEQS,
        "limit_mm_per_prompt": {"image": MAX_IMAGE_INPUTS},
        "tensor_parallel_size": TENSOR_PARALLEL_SIZE,
        # This example is intentionally single-node and Ray-free.
        "distributed_executor_backend": "mp",
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "trust_remote_code": True,
        "enforce_eager": True,
        "seed": SEED,
    }
    if MAX_MODEL_LEN:
        llm_kwargs["max_model_len"] = int(MAX_MODEL_LEN)
    if _accepts_kwarg(LLM, "disable_async_output_proc"):
        llm_kwargs["disable_async_output_proc"] = True

    try:
        llm = LLM(**llm_kwargs)
    except TypeError as exc:
        if (
            "disable_async_output_proc" not in llm_kwargs
            or "disable_async_output_proc" not in str(exc)
        ):
            raise
        llm_kwargs.pop("disable_async_output_proc")
        llm = LLM(**llm_kwargs)

    sampling_kwargs: dict[str, Any] = {
        "temperature": TEMPERATURE,
        "max_tokens": MAX_NEW_TOKENS,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "repetition_penalty": REPETITION_PENALTY,
        "presence_penalty": PRESENCE_PENALTY,
        "stop": ["</tool_call>", "</answer>"],
    }
    if _accepts_kwarg(SamplingParams, "include_stop_str_in_output"):
        sampling_kwargs["include_stop_str_in_output"] = True
    return llm, SamplingParams(**sampling_kwargs)


def _generate(llm, processor, sampling_params, messages: list[dict[str, Any]]) -> str:
    outputs = llm.generate(
        [_prepare_request(processor, messages)],
        sampling_params=sampling_params,
        use_tqdm=False,
    )
    if not outputs or not outputs[0].outputs:
        raise RuntimeError("vLLM returned no generation candidates.")
    return outputs[0].outputs[0].text.strip()


def _truncate_after_latest_tool_call(text: str) -> str:
    matches = list(TOOL_CALL_RE.finditer(text))
    return text[: matches[-1].end()].rstrip() if matches else text


def _tool_response(result, registry: RuntimeImageRegistry) -> list[dict[str, Any]]:
    refs = ", ".join(registry.list_refs())
    text = f"<tool_response>\n{result.text}"
    if refs:
        text += f"\nAvailable image refs: {refs}"

    content: list[dict[str, Any]] = [{"type": "text", "text": text + "\n"}]
    content.extend({"type": "image", "image": image} for image in result.generated_images)
    content.append({"type": "text", "text": "\n</tool_response>"})
    return content


def run_example(llm, processor, sampling_params) -> str:
    question_image = Image.open(EXAMPLE["image"]).convert("RGB")
    registry = RuntimeImageRegistry()
    question_images = registry.register_question_images([question_image])
    for ref, image in question_images.items():
        _save_runtime_image(ref, image)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": question_image},
                {
                    "type": "text",
                    "text": (
                        f"{EXAMPLE['question']}\n\n"
                        "Runtime image reference: q0. Use get_image(\"q0\") in Python."
                    ),
                },
            ],
        },
    ]

    with tempfile.TemporaryDirectory(prefix="beacon-inference-") as output_dir:
        executor = SandboxSessionExecutor(registry, output_dir=output_dir)
        try:
            for step in range(MAX_TOOL_CALLS + 1):
                generated_text = _generate(llm, processor, sampling_params, messages)
                if not generated_text:
                    raise RuntimeError("The model returned an empty response.")

                tool_code = _extract_latest_tool_code(generated_text)
                assistant_text = (
                    _truncate_after_latest_tool_call(generated_text)
                    if tool_code is not None
                    else generated_text
                )
                _append_content(messages, "assistant", [{"type": "text", "text": assistant_text}])
                print(f"\n[assistant step {step + 1}]\n{assistant_text}", flush=True)

                answer = _extract_answer(assistant_text)
                if answer is not None:
                    return answer

                if tool_code is None:
                    if "</observation>" in assistant_text:
                        continue
                    raise RuntimeError(
                        "The model produced neither a tool call nor a tagged final answer. "
                        f"Last response: {assistant_text}"
                    )

                if step >= MAX_TOOL_CALLS:
                    raise RuntimeError(f"Exceeded BEACON_MAX_TOOL_CALLS={MAX_TOOL_CALLS}.")

                result = executor.execute(tool_code)
                for ref, image in zip(result.generated_refs, result.generated_images):
                    _save_runtime_image(ref, image)
                response_content = _tool_response(result, registry)
                _append_content(messages, "user", response_content)
                print(f"\n[tool response {step + 1}]\n{result.text}", flush=True)
        finally:
            executor.close()

    raise RuntimeError("Beacon stopped without producing an <answer>.")


def main() -> None:
    _validate_paths()
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    llm, sampling_params = _build_vllm()

    answer = run_example(llm, processor, sampling_params)
    print(f"\n[final answer]\n{answer}")


if __name__ == "__main__":
    main()
