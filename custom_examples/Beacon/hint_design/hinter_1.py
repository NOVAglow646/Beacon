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

import base64
import concurrent.futures
import io
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from PIL import Image
from tqdm import tqdm

from custom_examples.Beacon.gemini_client import (
    build_gemini_openai_client,
    resolve_gemini_client_config,
)
from custom_examples.Beacon.hint_cache import HintCache
from custom_examples.Beacon.prompts.system_prompt import SYSTEM_PROMPT_MUST_CODE
from custom_examples.Beacon.reward import compute_score
from verl.experimental.agent_loop.vlmeval_code_agent_loop import (
    RuntimeImageRegistry,
    SandboxSessionExecutor,
    _coerce_runtime_images,
    _extract_latest_tool_code,
)

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)


class SingleHintTimeoutError(TimeoutError):
    pass


@dataclass
class GeminiTrajectory:
    text: str = ""  # 完整轨迹文本，包括 assistant 输出和 tool response
    used_code: bool = False  # 是否发生过 <tool_call> 并执行代码
    correct: bool = False  # 是否被 compute_score 判为正确
    score: float = 0.0  # 准确性分数
    judge: str = ""
    judge_reason: str = ""
    attempts: int = 0  # 第几次尝试
    error: str = ""  # 异常信息


@dataclass
class HintResult:
    uid: str
    success: bool = False  # 是否成功生成 hint
    gemini_correct: bool = False  # Gemini 是否至少有一次解对
    gemini_used_code: bool = False  # 最终采用的 Gemini 轨迹是否用了代码
    gemini_trajectory: str = ""  # 被用于提取 hint 的完整轨迹
    gemini_score: float = 0.0
    judge: str = ""
    judge_reason: str = ""
    hint: str = ""  # 最终 hint
    subgoals: list[str] = field(default_factory=list)  # 中间推理目标
    tool_steps: list[dict[str, str]] = field(default_factory=list)  # 工具调用序列、期望子目标及执行结果
    used_code: bool = False
    attempts: int = 0
    error: str = ""  # 失败原因
    from_cache: bool = False


def generate_hints_for_groups(requests: list[dict[str, Any]], max_workers: int | None = None) -> dict[str, HintResult]:
    """Generate hints concurrently for all-wrong groups."""

    if not requests:
        return {}
    max_workers = max_workers or _env_int("BEACON_HINTER_MAX_WORKERS", min(8, len(requests)))
    cache = HintCache.from_env()
    results: dict[str, HintResult] = {}
    missing_requests = []
    request_by_uid = {}
    for request in requests:
        uid = str(request["uid"])
        request_by_uid[uid] = request
        cached_result = cache.get(request, HintResult)
        if cached_result is None:
            missing_requests.append(request)
        else:
            results[uid] = cached_result
    start_time = time.monotonic()
    show_progress = _env_flag("BEACON_HINTER_SHOW_PROGRESS", default=True)
    _print_hint_generation_start(requests=missing_requests, max_workers=max_workers, cache_hits=len(results))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        future_to_uid = {
            executor.submit(generate_hint_for_group, **request): str(request["uid"]) for request in missing_requests
        }
        completed = concurrent.futures.as_completed(future_to_uid)
        progress = tqdm(
            completed,
            total=len(future_to_uid),
            desc="Gemini hint generation",
            dynamic_ncols=True,
            disable=not show_progress,
        )
        for future in progress:
            uid = future_to_uid[future]
            try:
                results[uid] = future.result()
                cache.put(request_by_uid[uid], results[uid])
            except Exception as exc:
                results[uid] = HintResult(uid=uid, error=f"{type(exc).__name__}: {exc}")
    _print_hint_generation_stats(total=len(requests), results=results, elapsed=time.monotonic() - start_time)
    return results


def summarize_hint_generation(total: int, results: dict[str, HintResult], elapsed: float) -> dict[str, float]:
    gemini_correct = [result for result in results.values() if result.gemini_correct]
    correct_with_code = sum(1 for result in gemini_correct if result.gemini_used_code)
    correct_without_code = len(gemini_correct) - correct_with_code
    return {
        "attempted_all_wrong_groups": float(total),
        "cache_hits": float(sum(1 for result in results.values() if getattr(result, "from_cache", False))),
        "gemini_correct": float(len(gemini_correct)),
        "gemini_correct_with_code": float(correct_with_code),
        "gemini_correct_without_code": float(correct_without_code),
        "elapsed_sec": float(elapsed),
    }


def _print_hint_generation_stats(total: int, results: dict[str, HintResult], elapsed: float) -> None:
    stats = summarize_hint_generation(total=total, results=results, elapsed=elapsed)
    error_counts = Counter(result.error for result in results.values() if result.error)
    error_preview = "; ".join(f"{error} x{count}" for error, count in error_counts.most_common(5))
    print(
        "[beacon_hinter] hint generation finished: "
        f"attempted_all_wrong_groups={stats['attempted_all_wrong_groups']:.0f}, "
        f"cache_hits={stats['cache_hits']:.0f}, "
        f"gemini_correct={stats['gemini_correct']:.0f}, "
        f"gemini_correct_with_code={stats['gemini_correct_with_code']:.0f}, "
        f"gemini_correct_without_code={stats['gemini_correct_without_code']:.0f}, "
        f"elapsed_sec={stats['elapsed_sec']:.2f}, "
        f"top_errors={error_preview or '<none>'}",
        flush=True,
    )
    if total > 0 and not any(result.gemini_correct for result in results.values()) and elapsed < 1.0:
        print(
            "[beacon_hinter][debug] all hint attempts finished in under 1s with no Gemini-correct result. "
            "This usually means the Gemini request failed before remote generation. Check the errors above.",
            flush=True,
        )


def _print_hint_generation_start(requests: list[dict[str, Any]], max_workers: int, cache_hits: int = 0) -> None:
    model = os.getenv("BEACON_HINTER_MODEL", "pa/gemini-3.1-pro-preview")
    client_config = resolve_gemini_client_config(
        model=model,
        old_api_key_envs=(
            "BEACON_HINTER_API_KEY",
            "GEMINI_JUDGE_API_KEY",
            "GEMINI_API_KEY",
            "NOVITA_API_KEY",
            "OPENAI_API_KEY",
        ),
        old_base_url_envs=("BEACON_HINTER_BASE_URL", "GEMINI_JUDGE_BASE_URL"),
    )
    print(
        "[beacon_hinter] hint generation start: "
        f"requests={len(requests)}, cache_hits={cache_hits}, max_workers={max_workers}, "
        f"single_hint_timeout={_single_hint_timeout_seconds():g}s, "
        f"mode={client_config.mode}, model={model}, "
        f"base_url={client_config.base_url}, api_key_present={client_config.secret_present}",
        flush=True,
    )
    for idx, request in enumerate(requests[:3]):
        question = str(request.get("question") or "").replace("\n", " ")[:240]
        raw_images = request.get("raw_images")
        print(
            "[beacon_hinter][debug] request_preview "
            f"idx={idx}, uid={request.get('uid')}, ground_truth_present={bool(request.get('ground_truth'))}, "
            f"raw_images_type={type(raw_images).__name__}, question={question!r}",
            flush=True,
        )


def generate_hint_for_group(
    *,
    uid: str,
    question: str,
    ground_truth: str,
    raw_images: Any = None,
    extract_mode: str | None = None,
    extract_subgoals: bool | None = None,
    max_attempts: int | None = None,
) -> HintResult:
    max_attempts = max_attempts or _env_int("BEACON_HINTER_MAX_ATTEMPTS", 3)
    extract_mode = extract_mode or os.getenv("BEACON_HINTER_EXTRACT_MODE", "tool_sequence_with_subgoals")
    if extract_subgoals is None:
        extract_subgoals = _env_flag("BEACON_HINTER_EXTRACT_SUBGOALS", default=True)

    best_non_code: GeminiTrajectory | None = None
    best_code_without_hint: GeminiTrajectory | None = None
    last_error = ""
    timeout_s = _single_hint_timeout_seconds()
    deadline = time.monotonic() + timeout_s if timeout_s > 0 else None
    attempt = 0
    try:
        for attempt in range(1, max_attempts + 1):
            _raise_if_deadline_expired(deadline, "before_gemini_trajectory")
            trajectory = _run_gemini_trajectory(
                question=question,
                ground_truth=ground_truth,
                raw_images=raw_images,
                attempt=attempt,
                deadline=deadline,
            )
            last_error = trajectory.error
            if not trajectory.correct:
                continue
            if trajectory.used_code:
                _raise_if_deadline_expired(deadline, "before_hint_extract")
                hint, subgoals, tool_steps = _extract_hint(
                    question=question,
                    ground_truth=ground_truth,
                    trajectory=trajectory.text,
                    extract_mode=extract_mode,
                    extract_subgoals=extract_subgoals,
                    deadline=deadline,
                )
                if hint.strip():
                    return HintResult(
                        uid=uid,
                        success=True,
                        gemini_correct=True,
                        gemini_used_code=True,
                        gemini_trajectory=trajectory.text,
                        gemini_score=trajectory.score,
                        judge=trajectory.judge,
                        judge_reason=trajectory.judge_reason,
                        hint=hint,
                        subgoals=subgoals,
                        tool_steps=tool_steps,
                        used_code=True,
                        attempts=attempt,
                    )
                best_code_without_hint = best_code_without_hint or trajectory
                last_error = "empty_hint"
                continue
            if best_non_code is None:
                best_non_code = trajectory

        if best_non_code is not None:
            _raise_if_deadline_expired(deadline, "before_non_code_hint_extract")
            hint, subgoals, tool_steps = _extract_hint(
                question=question,
                ground_truth=ground_truth,
                trajectory=best_non_code.text,
                extract_mode=extract_mode,
                extract_subgoals=extract_subgoals,
                deadline=deadline,
            )
            return HintResult(
                uid=uid,
                success=bool(hint.strip()),
                gemini_correct=True,
                gemini_used_code=False,
                gemini_trajectory=best_non_code.text,
                gemini_score=best_non_code.score,
                judge=best_non_code.judge,
                judge_reason=best_non_code.judge_reason,
                hint=hint,
                subgoals=subgoals,
                tool_steps=tool_steps,
                used_code=False,
                attempts=max_attempts,
                error="" if hint.strip() else "empty_hint",
            )

        if best_code_without_hint is not None:
            return HintResult(
                uid=uid,
                success=False,
                gemini_correct=True,
                gemini_used_code=True,
                gemini_trajectory=best_code_without_hint.text,
                gemini_score=best_code_without_hint.score,
                judge=best_code_without_hint.judge,
                judge_reason=best_code_without_hint.judge_reason,
                used_code=True,
                attempts=max_attempts,
                error=last_error or "empty_hint",
            )

        return HintResult(uid=uid, attempts=max_attempts, error=last_error or "no_correct_gemini_trajectory")
    except SingleHintTimeoutError:
        return HintResult(uid=uid, attempts=attempt, error=f"single_hint_timeout>{timeout_s:g}s")


def _run_gemini_trajectory(
    *,
    question: str,
    ground_truth: str,
    raw_images: Any,
    attempt: int,
    deadline: float | None = None,
) -> GeminiTrajectory:
    client = _build_client()
    images = _safe_coerce_images(raw_images)
    registry = RuntimeImageRegistry()
    registry.register_question_images(images)
    executor = SandboxSessionExecutor(registry)
    question_with_refs = _build_question_text(question, registry)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_MUST_CODE},
        {"role": "user", "content": _build_question_content(question_with_refs, images)},
    ]
    trajectory_parts: list[str] = []
    used_code = False
    tool_calls = 0
    max_tool_calls = _env_int("BEACON_HINTER_MAX_TOOL_CALLS", 15)
    max_assistant_turns = _env_int("BEACON_HINTER_MAX_ASSISTANT_TURNS", max_tool_calls + 1)

    try:
        for _turn in range(max_assistant_turns):
            _raise_if_deadline_expired(deadline, "before_assistant_turn")
            content = _chat_completion(client, messages, deadline=deadline)
            truncated_content, has_tool_call = _truncate_after_first_tool_call(content)
            trajectory_parts.append(truncated_content)
            messages.append({"role": "assistant", "content": truncated_content})

            if has_tool_call:
                tool_code = _extract_latest_tool_code(truncated_content)
                if not tool_code or tool_calls >= max_tool_calls:
                    break
                used_code = True
                tool_calls += 1
                _raise_if_deadline_expired(deadline, "before_tool_execution")
                result = executor.execute(tool_code)
                _raise_if_deadline_expired(deadline, "after_tool_execution")
                tool_text = _build_tool_response_text(result.text, registry)
                trajectory_parts.append(tool_text)
                messages.append(
                    {"role": "user", "content": _build_tool_response_content(tool_text, result.generated_images)}
                )
                continue

            if ANSWER_RE.search(truncated_content):
                break

        _raise_if_deadline_expired(deadline, "before_score")
        trajectory_text = "\n".join(trajectory_parts)
        score_info = compute_score(
            data_source=None,
            solution_str=trajectory_text,
            ground_truth=ground_truth,
            extra_info={"question": question},
        )
        score = float(score_info.get("accuracy_reward", score_info.get("acc", score_info.get("score", 0.0))))
        return GeminiTrajectory(
            text=trajectory_text,
            used_code=used_code,
            correct=score >= 1.0,
            score=score,
            judge=str(score_info.get("judge", "") or ""),
            judge_reason=str(score_info.get("judge_reason", "") or ""),
            attempts=attempt,
        )
    except SingleHintTimeoutError:
        raise
    except Exception as exc:
        return GeminiTrajectory(used_code=used_code, attempts=attempt, error=f"{type(exc).__name__}: {exc}")
    finally:
        executor.close()


def _truncate_after_first_tool_call(text: str) -> tuple[str, bool]:
    match = TOOL_CALL_RE.search(text or "")
    if match is None:
        return text, False
    return text[: match.end()].strip(), True


def _extract_hint(
    *,
    question: str,
    ground_truth: str,
    trajectory: str,
    extract_mode: str,
    extract_subgoals: bool,
    deadline: float | None = None,
) -> tuple[str, list[str], list[dict[str, str]]]:
    client = _build_client()
    mode_instruction = {
        "tool_sequence": (
            "Extract only the critical tool-use sequence. Omit tool calls or observations that did not help. "
            "If the trajectory did not use tools, extract the key reasoning idea instead."
        ),
        "tool_sequence_with_intent": (
            "Extract the critical tool-use sequence and, for each step, state what information that tool step was "
            "meant to obtain. Omit tool calls or observations that did not help. If the trajectory did not use tools, "
            "extract the key reasoning idea instead."
        ),
        "tool_sequence_with_subgoals": (
            "Extract the critical tool-use sequence as a step-by-step plan. For each step, state the tool action at "
            "a high level and the expected subgoal or piece of evidence that step is meant to obtain. The tool name "
            "must describe the semantic operation inferred from the code, not the execution backend. Use operation "
            "names that follow the SYSTEM_PROMPT_MUST_CODE style. Keep these canonical names exactly when they "
            "apply: crop, draw_line, draw_box, numeric_calculation, rotation. For other operations, use similar "
            "lower_snake_case names such as zoom_in, read_text, count_objects, measure_distance, extract_table, "
            "compare_regions, or plot_profile instead of generic names like python. Also extract the concrete "
            "result obtained after each tool call from the tool response and subsequent observation. This result "
            "must be a factual declarative statement, not an instruction about what to do. When the tool response "
            "contains precise values such as numbers, coordinates, counts, measurements, OCR text, table entries, "
            "or computed intermediate quantities, preserve those values in subgoal_result and explain how they "
            "serve the step's subgoal without revealing the final answer. "
            "Omit tool calls or observations that did not help. If the trajectory did not use tools, extract "
            "analogous reasoning steps with expected subgoals instead."
        ),
    }.get(extract_mode, extract_mode)

    subgoal_instruction = (
        "Return subgoals as exactly the ordered list of subgoal_result strings from tool_steps. This keeps the "
        "training-facing subgoals grounded in actual tool results rather than intended actions."
        if extract_subgoals
        else "Return an empty subgoals list."
    )
    prompt = (
        "You will convert a correct multimodal reasoning trajectory into a hint for a weaker policy model.\n"
        "The hint must NOT include the final answer, the reference answer, or an explicit restatement of either "
        "answer. It should describe the useful method, evidence to seek, and tool-use plan only.\n"
        "First identify which steps in the Gemini trajectory are truly necessary for reaching the answer, then "
        "condense only those key steps into a short plan. Do NOT copy the full trajectory, every tool call, or "
        "incidental observations. Keep only the reasoning, visual observation, or tool steps that are most useful "
        "for solving the task.\n"
        "The hint field itself must be a numbered list. Each item must use exactly this pattern: "
        "\"1. [Instruction] xxx; [Expected Subgoal] xxx;\". The Instruction should state the reasoning, "
        "observation, or tool action to perform. The Expected Subgoal should state what intermediate evidence or "
        "result that step should obtain, without revealing the final answer.\n"
        "Prefer actionable tool steps over vague advice. Describe code actions at a high level rather than copying "
        "large code blocks from the trajectory. The tool field should be a concise semantic operation label derived "
        "from the Python code content, not merely the word python. Use exact canonical labels from the code-action "
        "prompt when applicable: crop, draw_line, draw_box, numeric_calculation, rotation.\n"
        "For each tool step, subgoal_result must summarize the actual evidence or result obtained after the code "
        "ran. Do not write imperative sentences such as 'crop the image' or 'check the labels' in subgoal_result; "
        "write factual statements such as 'the crop shows ...' or 'the calculation returns ...'. If a tool result "
        "contains exact numeric values, coordinates, counts, OCR strings, table cells, or other precise evidence, "
        "include them explicitly in subgoal_result. Make subgoal_result as informative as needed to show what was "
        "learned and why it matters for that step's subgoal, while keeping it answer-free.\n\n"
        f"Extraction mode:\n{mode_instruction}\n\n"
        f"Subgoal instruction:\n{subgoal_instruction}\n\n"
        "Return exactly one JSON object with this schema:\n"
        "{\n"
        '  "hint": "1. [Instruction] key reasoning, observation, or tool step; [Expected Subgoal] answer-free intermediate evidence or result;\\n2. [Instruction] next key step; [Expected Subgoal] next answer-free intermediate evidence or result;",\n'
        '  "tool_steps": [\n'
        "    {\n"
        '      "step": 1,\n'
        '      "tool": "semantic operation name such as crop, draw_line, draw_box, numeric_calculation, rotation, zoom_in, or read_text",\n'
        '      "action": "high-level tool action, no large code block",\n'
        '      "expected_subgoal": "one concise paragraph describing the intermediate evidence this step is meant to obtain",\n'
        '      "subgoal_result": "detailed factual answer-free result actually obtained, including exact numeric/textual evidence when available and why it matters for this subgoal"\n'
        "    }\n"
        "  ],\n"
        '  "subgoals": ["same ordered strings as tool_steps[*].subgoal_result"]\n'
        "}\n\n"
        f"Question:\n{question}\n\n"
        f"Reference final answer, for filtering only. Do not reveal it in the hint:\n{ground_truth}\n\n"
        f"Correct trajectory:\n{_strip_answer_tags(trajectory)}"
    )
    _raise_if_deadline_expired(deadline, "before_hint_extract_chat")
    content = _chat_completion(
        client,
        [
            {"role": "system", "content": "You extract answer-free training hints. Return only JSON."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=_env_int("BEACON_HINTER_EXTRACT_MAX_TOKENS", 2048),
        deadline=deadline,
    )
    _raise_if_deadline_expired(deadline, "after_hint_extract_chat")
    parsed = _parse_json_object(content)
    if isinstance(parsed, dict):
        hint = str(parsed.get("hint", "")).strip()
        tool_steps = _normalize_tool_steps(parsed.get("tool_steps", []))
        subgoals_raw = parsed.get("subgoals", [])
        parsed_subgoals = (
            [str(item).strip() for item in subgoals_raw if str(item).strip()]
            if isinstance(subgoals_raw, list)
            else []
        )
    else:
        hint = content.strip()
        tool_steps = []
        parsed_subgoals = []
    hint = _strip_answer_tags(hint).strip()
    tool_steps = [_strip_tool_step_answers(step) for step in tool_steps]
    tool_steps = [step for step in tool_steps if _tool_step_has_content(step)]
    parsed_subgoals = [_strip_answer_tags(item).strip() for item in parsed_subgoals]
    parsed_subgoals = [item for item in parsed_subgoals if item]
    subgoals = _subgoal_results_from_tool_steps(tool_steps) or parsed_subgoals
    if extract_subgoals and not subgoals:
        subgoals = [step["expected_subgoal"] for step in tool_steps if step.get("expected_subgoal")]
    hint = _format_hint_with_tool_steps(hint, tool_steps)
    return hint, subgoals if extract_subgoals else [], tool_steps


def _normalize_tool_steps(raw_steps: Any) -> list[dict[str, str]]:
    if not isinstance(raw_steps, list):
        return []

    normalized = []
    for idx, raw_step in enumerate(raw_steps, start=1):
        if isinstance(raw_step, dict):
            action = str(raw_step.get("action", "")).strip()
            expected_subgoal = _merge_expected_subgoal(
                raw_step.get("expected_subgoal", raw_step.get("subgoal", "")),
                "",
            )
            subgoal_result = _normalize_subgoal_result(raw_step)
            step = {
                "step": str(raw_step.get("step", idx)).strip(),
                "tool": _normalize_tool_name(raw_step.get("tool", ""), action, expected_subgoal),
                "action": action,
                "expected_subgoal": expected_subgoal,
                "subgoal_result": subgoal_result,
            }
        else:
            action = str(raw_step).strip()
            step = {
                "step": str(idx),
                "tool": _normalize_tool_name("", action, ""),
                "action": action,
                "expected_subgoal": "",
                "subgoal_result": "",
            }
        normalized.append(step)
    return normalized


def _subgoal_results_from_tool_steps(tool_steps: list[dict[str, str]]) -> list[str]:
    results = []
    for step in tool_steps:
        result = _strip_answer_tags(step.get("subgoal_result", "")).strip()
        if result:
            results.append(result)
    return results


def _merge_expected_subgoal(expected_subgoal: Any, expected_observation: Any) -> str:
    subgoal = str(expected_subgoal or "").strip()
    observation = str(expected_observation or "").strip()
    if not observation:
        return subgoal
    if not subgoal:
        return observation
    if observation.lower() in subgoal.lower():
        return subgoal
    return f"{subgoal} Look for evidence such as: {observation}"


def _normalize_subgoal_result(raw_step: dict[str, Any]) -> str:
    result = (
        raw_step.get("subgoal_result")
        or raw_step.get("actual_result")
        or raw_step.get("result")
        or raw_step.get("observed_result")
        or raw_step.get("observation_result")
        or ""
    )
    if not result:
        result = raw_step.get("expected_observation", raw_step.get("observation", ""))
    return str(result or "").strip()


def _normalize_tool_name(tool: Any, action: str, expected_subgoal: str) -> str:
    tool_name = str(tool or "").strip()
    generic_tools = {"", "python", "python code", "code", "tool", "visual inspection", "image processing"}
    canonical = _canonical_tool_name(tool_name)
    if canonical:
        return canonical
    if tool_name.lower() not in generic_tools:
        return _to_tool_operation_name(tool_name)

    text = f"{action} {expected_subgoal}".lower()
    operation_patterns = [
        ("draw_box", ("draw box", "bounding box", "bbox", "rectangle", "highlight region", "mark region")),
        ("draw_line", ("draw line", "line segment", "auxiliary line", "connect", "axis line", "guideline")),
        ("rotation", ("rotate", "rotation", "orientation", "turn clockwise", "counterclockwise")),
        ("crop", ("crop", "roi", "isolate", "cut out")),
        ("zoom_in", ("zoom", "enlarge", "magnify", "resize", "upscale")),
        ("read_text", ("read text", "ocr", "label", "caption", "sign", "word", "character")),
        ("count_objects", ("count", "number of objects", "how many", "enumerate")),
        ("measure_distance", ("distance", "length", "width", "height", "measure", "pixel")),
        ("extract_table", ("table", "cell", "row", "column", "spreadsheet")),
        ("plot_profile", ("plot", "profile", "histogram", "curve", "chart")),
        ("compare_regions", ("compare", "difference", "match", "align", "contrast")),
        ("numeric_calculation", ("compute", "calculate", "sum", "ratio", "average", "derive", "convert", "math")),
    ]
    for operation, keywords in operation_patterns:
        if any(keyword in text for keyword in keywords):
            return operation
    return "analyze_image"


def _canonical_tool_name(name: str) -> str:
    compact = _to_tool_operation_name(name)
    aliases = {
        "crop": "crop",
        "crop_image": "crop",
        "draw_line": "draw_line",
        "drawline": "draw_line",
        "line": "draw_line",
        "draw_box": "draw_box",
        "drawbox": "draw_box",
        "box": "draw_box",
        "bounding_box": "draw_box",
        "numeric_calculation": "numeric_calculation",
        "numeric": "numeric_calculation",
        "calculation": "numeric_calculation",
        "compute_value": "numeric_calculation",
        "rotation": "rotation",
        "rotate": "rotation",
    }
    return aliases.get(compact, "")


def _to_tool_operation_name(name: str) -> str:
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name or ""))
    compact = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower()
    if not compact:
        return ""
    return re.sub(r"_+", "_", compact)


def _strip_tool_step_answers(step: dict[str, str]) -> dict[str, str]:
    return {key: _strip_answer_tags(value).strip() for key, value in step.items()}


def _tool_step_has_content(step: dict[str, str]) -> bool:
    return any(step.get(key) for key in ("tool", "action", "expected_subgoal", "subgoal_result"))


def _format_hint_with_tool_steps(hint: str, tool_steps: list[dict[str, str]]) -> str:
    if not tool_steps or not _env_flag("BEACON_HINTER_INCLUDE_TOOL_STEPS_IN_HINT", default=True):
        return hint

    lines = [hint.rstrip(), "", "Tool-use plan:"]
    for idx, step in enumerate(tool_steps, start=1):
        label = step.get("step") or str(idx)
        tool = step.get("tool") or "tool"
        action = step.get("action") or "Use the tool to gather the needed evidence."
        expected_subgoal = step.get("expected_subgoal") or "Identify the intermediate evidence needed for the answer."
        subgoal_result = step.get("subgoal_result") or "No concrete tool result was extracted for this step."
        lines.extend(
            [
                f"{label}. Tool: {tool}",
                f"   Action: {action}",
                f"   Expected subgoal: {expected_subgoal}",
                f"   Subgoal result: {subgoal_result}",
            ]
        )
    return "\n".join(line for line in lines if line is not None).strip()


def _build_client():
    return build_gemini_openai_client(
        model=os.getenv("BEACON_HINTER_MODEL", "pa/gemini-3.1-pro-preview"),
        old_api_key_envs=(
            "BEACON_HINTER_API_KEY",
            "GEMINI_JUDGE_API_KEY",
            "GEMINI_API_KEY",
            "NOVITA_API_KEY",
            "OPENAI_API_KEY",
        ),
        old_base_url_envs=("BEACON_HINTER_BASE_URL", "GEMINI_JUDGE_BASE_URL"),
        timeout=float(os.getenv("BEACON_HINTER_TIMEOUT", os.getenv("GEMINI_JUDGE_TIMEOUT", "120"))),
    )


def _chat_completion(
    client,
    messages: list[dict[str, Any]],
    max_tokens: int | None = None,
    deadline: float | None = None,
) -> str:
    thinking_level = os.getenv("BEACON_HINTER_THINKING_LEVEL", "high").strip()
    extra_body = {}
    if thinking_level:
        extra_body["generationConfig"] = {
            "thinkingConfig": {
                "thinkingLevel": thinking_level,
            }
        }

    request_kwargs = {}
    remaining = _deadline_remaining_seconds(deadline)
    if remaining is not None:
        request_kwargs["timeout"] = remaining

    response = client.chat.completions.create(
        model=os.getenv("BEACON_HINTER_MODEL", "pa/gemini-3.1-pro-preview"),
        messages=messages,
        stream=False,
        max_tokens=max_tokens or _env_int("BEACON_HINTER_MAX_TOKENS", 8192),
        temperature=float(os.getenv("BEACON_HINTER_TEMPERATURE", "0.7")),
        response_format={"type": "text"},
        extra_body=extra_body or None,
        **request_kwargs,
    )
    message = response.choices[0].message
    return (getattr(message, "content", None) or "").strip()


def _build_question_content(question: str, images: list[Image.Image]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": question}]
    for image in images:
        content.append({"type": "image_url", "image_url": {"url": _pil_to_data_url(image)}})
    return content


def _build_question_text(question: str, registry: RuntimeImageRegistry) -> str:
    return f"{question}\n\nRuntime image refs available in Python:\n{registry.describe_refs()}".strip()


def _build_tool_response_content(text: str, generated_images: list[Image.Image]) -> list[dict[str, Any]] | str:
    if not generated_images:
        return text
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for image in generated_images:
        content.append({"type": "image_url", "image_url": {"url": _pil_to_data_url(image)}})
    return content


def _build_tool_response_text(body: str, registry: RuntimeImageRegistry) -> str:
    max_chars = _env_int("BEACON_HINTER_MAX_TOOL_RESPONSE_CHARS", 4096)
    if max_chars > 0 and len(body) > max_chars:
        half = max(1, max_chars // 2)
        body = body[:half] + "\n...(truncated)...\n" + body[-half:]
    return f"<tool_response>\n{body}\n\n{registry.describe_refs()}\n</tool_response>"


def _safe_coerce_images(raw_images: Any) -> list[Image.Image]:
    try:
        return _coerce_runtime_images(raw_images)
    except Exception:
        return []


def _pil_to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _parse_json_object(content: str) -> Any:
    try:
        return json.loads(content)
    except Exception:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None


def _strip_answer_tags(text: str) -> str:
    return ANSWER_RE.sub("<answer>[redacted]</answer>", text or "")


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return int(default)
    try:
        return int(value)
    except ValueError:
        return int(default)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return float(default)
    try:
        return float(value)
    except ValueError:
        return float(default)


def _single_hint_timeout_seconds() -> float:
    return max(0.0, _env_float("SINGLE_HINT_TIMEOUT", 240.0))


def _deadline_remaining_seconds(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SingleHintTimeoutError
    return remaining


def _raise_if_deadline_expired(deadline: float | None, stage: str) -> None:
    try:
        _deadline_remaining_seconds(deadline)
    except SingleHintTimeoutError as exc:
        raise SingleHintTimeoutError(stage) from exc


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}
