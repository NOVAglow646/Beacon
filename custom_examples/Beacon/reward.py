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

import json
import os
import re
from typing import Any

from custom_examples.Beacon.gemini_client import build_gemini_openai_client

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
OBSERVATION_RE = re.compile(r"<observation>\s*(.*?)\s*</observation>", re.DOTALL | re.IGNORECASE)
_GEMINI_JUDGE_WARNED = False
ACC_REWARD_V1 = "acc_reward_v1"
ACC_REWARD_V2 = "acc_reward_v2"


def format_reward(solution_str: str) -> float:
    return 1.0 if _extract_answer_tag(solution_str) is not None else 0.0


def beacon_format_reward(solution_str: str) -> float:
    """Strict BEACON format reward.

    Requires a final answer and requires every tool call to be followed by a
    non-empty observation before the next tool call or answer.
    """
    text = solution_str or ""
    if _extract_answer_tag(text) is None:
        return 0.0

    tool_calls = list(TOOL_CALL_RE.finditer(text))
    if not tool_calls:
        return 1.0

    observations = list(OBSERVATION_RE.finditer(text))
    answers = list(ANSWER_RE.finditer(text))
    boundaries = sorted([match.start() for match in tool_calls[1:]] + [match.start() for match in answers])

    for tool_call in tool_calls:
        if not tool_call.group(1).strip():
            return 0.0
        boundary = next((pos for pos in boundaries if pos > tool_call.end()), len(text))
        matched_observation = next(
            (
                observation
                for observation in observations
                if tool_call.end() <= observation.start() < boundary and observation.group(1).strip()
            ),
            None,
        )
        if matched_observation is None:
            return 0.0
    return 1.0


def _is_code_response(solution_str: str) -> bool:
    return any(match.group(1).strip() for match in TOOL_CALL_RE.finditer(solution_str or ""))


def _extract_answer_tag(solution_str: str) -> str | None:
    matches = list(ANSWER_RE.finditer(solution_str or ""))
    if not matches:
        return None
    answer = matches[-1].group(1).strip()
    return answer or None


def _extract_terminal_answer_tag(solution_str: str) -> str | None:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>\s*$", solution_str or "", re.DOTALL | re.IGNORECASE)
    if match is None:
        return None
    answer = match.group(1).strip()
    return answer or None


def _extract_question_for_judge(extra_info: dict[str, Any]) -> str:
    for key in ("question", "vlmeval_debug_prompt"):
        value = extra_info.get(key)
        if value:
            return str(value)
    return _format_raw_prompt(extra_info.get("raw_prompt"))


def _extract_last_model_reply(solution_str: str) -> str:
    return str(solution_str or "").strip()


def _acc_reward_version() -> str:
    raw_version = os.getenv("ACC_REWARD_VERSION", os.getenv("BEACON_ACC_REWARD_VERSION", ACC_REWARD_V1)).strip()
    aliases = {
        "v1": ACC_REWARD_V1,
        "1": ACC_REWARD_V1,
        ACC_REWARD_V1: ACC_REWARD_V1,
        "v2": ACC_REWARD_V2,
        "2": ACC_REWARD_V2,
        ACC_REWARD_V2: ACC_REWARD_V2,
    }
    version = aliases.get(raw_version)
    if version is None:
        raise ValueError(
            f"Unsupported ACC_REWARD_VERSION={raw_version!r}; use {ACC_REWARD_V1} or {ACC_REWARD_V2}."
        )
    return version


def compute_score(
    data_source: str | None,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    format_score: float = 0.1,
    score: float = 1.0,
    **kwargs,
) -> dict[str, Any]:
    """Math reward with <answer>...</answer> format shaping.

    Accuracy first extracts ``<answer>...</answer>``. Extracted answers are
    checked with local string equivalence first; Gemini is used only when local
    equivalence fails or no answer tag is present.

    The only custom behavior is the format reward: an incorrect response gets a
    partial reward when it contains a well-formed ``<answer>...</answer>`` tag.
    """

    del data_source, kwargs

    acc_reward_version = _acc_reward_version()
    accuracy_reward, judge_info = _accuracy_reward(
        solution_str,
        ground_truth,
        extra_info,
        version=acc_reward_version,
    )
    judge_info = _normalize_judge_info(judge_info, accuracy_reward)
    tagged_answer_reward = format_reward(solution_str)
    tagged_beacon_format_reward = beacon_format_reward(solution_str)
    is_code_response = _is_code_response(solution_str)
    is_correct = accuracy_reward >= 1.0

    if is_correct:
        reward = float(score)
    elif tagged_answer_reward > 0.0:
        reward = float(format_score)
    else:
        reward = 0.0

    return {
        "score": reward,
        "accuracy_reward": float(accuracy_reward),
        "acc": float(accuracy_reward),
        "format_reward": tagged_answer_reward,
        "beacon_format_reward": tagged_beacon_format_reward,
        "is_code_response": float(is_code_response),
        "is_plain_text_response": float(not is_code_response),
        "code_correct": float(is_code_response and is_correct),
        "plain_text_correct": float((not is_code_response) and is_correct),
        "acc_reward_version": acc_reward_version,
        **judge_info,
    }


def _normalize_judge_info(judge_info: dict[str, Any], accuracy_reward: float) -> dict[str, Any]:
    normalized = {
        "judge": "",
        "judge_correct": float(accuracy_reward),
        "judge_reason": "",
        "answer_source": "",
        "extracted_answer": "",
    }
    normalized.update(judge_info)
    return normalized


def _accuracy_reward(
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None,
    *,
    version: str,
) -> tuple[float, dict[str, Any]]:
    if version == ACC_REWARD_V2:
        return _accuracy_reward_v2(solution_str, ground_truth, extra_info)
    return _accuracy_reward_v1(solution_str, ground_truth, extra_info)


def _accuracy_reward_v1(
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None,
) -> tuple[float, dict[str, Any]]:
    extra_info = extra_info or {}
    question = _extract_question_for_judge(extra_info)
    extracted_answer = _extract_answer_tag(solution_str)

    if extracted_answer is not None:
        local_score = float(is_equiv(extracted_answer, ground_truth))
        if local_score >= 1.0:
            return local_score, {
                "judge": "local_answer_tag",
                "judge_correct": local_score,
                "answer_source": "answer_tag",
                "extracted_answer": extracted_answer,
            }

        gemini_result = _maybe_gemini_accuracy_reward(
            question=question,
            candidate_answer=extracted_answer,
            ground_truth=ground_truth,
            extra_info=extra_info,
            answer_source="answer_tag",
        )
        if gemini_result is not None:
            return gemini_result

        return local_score, {
            "judge": "local_answer_tag",
            "judge_correct": local_score,
            "answer_source": "answer_tag",
            "extracted_answer": extracted_answer,
        }

    gemini_result = _maybe_gemini_accuracy_reward(
        question=question,
        candidate_answer=_extract_last_model_reply(solution_str),
        ground_truth=ground_truth,
        extra_info=extra_info,
        answer_source="last_model_reply",
    )
    if gemini_result is not None:
        return gemini_result

    return 0.0, {
        "judge": "missing_answer_tag",
        "judge_correct": 0.0,
        "answer_source": "last_model_reply",
    }


def _accuracy_reward_v2(
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None,
) -> tuple[float, dict[str, Any]]:
    extra_info = extra_info or {}
    question = _extract_question_for_judge(extra_info)
    terminal_answer = _extract_terminal_answer_tag(solution_str)

    if terminal_answer is None:
        return 0.0, {
            "judge": "missing_terminal_answer_tag",
            "judge_correct": 0.0,
            "judge_reason": "response does not end with a non-empty <answer>...</answer> tag",
            "answer_source": "terminal_answer_tag",
            "extracted_answer": "",
        }

    local_score = float(is_equiv(terminal_answer, ground_truth))
    if local_score >= 1.0:
        return local_score, {
            "judge": "local_terminal_answer_tag",
            "judge_correct": local_score,
            "answer_source": "terminal_answer_tag",
            "extracted_answer": terminal_answer,
        }

    gemini_result = _maybe_gemini_accuracy_reward(
        question=question,
        candidate_answer=terminal_answer,
        ground_truth=ground_truth,
        extra_info=extra_info,
        answer_source="terminal_answer_tag",
    )
    if gemini_result is not None:
        return gemini_result

    return local_score, {
        "judge": "local_terminal_answer_tag",
        "judge_correct": local_score,
        "answer_source": "terminal_answer_tag",
        "extracted_answer": terminal_answer,
    }


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _maybe_gemini_accuracy_reward(
    *,
    question: str,
    candidate_answer: str,
    ground_truth: str,
    extra_info: dict[str, Any],
    answer_source: str,
) -> tuple[float, dict[str, Any]] | None:
    if not _env_flag("GEMINI_JUDGE_ENABLE", default=False):
        return None

    return _gemini_accuracy_reward(
        question=question,
        candidate_answer=candidate_answer,
        ground_truth=ground_truth,
        extra_info=extra_info,
        answer_source=answer_source,
    )


def _gemini_accuracy_reward(
    *,
    question: str,
    candidate_answer: str,
    ground_truth: str,
    extra_info: dict[str, Any],
    answer_source: str,
) -> tuple[float, dict[str, Any]] | None:
    global _GEMINI_JUDGE_WARNED

    try:
        model = os.getenv("GEMINI_JUDGE_MODEL", "pa/gemini-3-flash-preview")
        client = build_gemini_openai_client(
            model=model,
            old_api_key_envs=("GEMINI_JUDGE_API_KEY", "NOVITA_API_KEY", "OPENAI_API_KEY"),
            old_base_url_envs=("GEMINI_JUDGE_BASE_URL",),
            timeout=float(os.getenv("GEMINI_JUDGE_TIMEOUT", "60")),
        )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict but fair math/STEM answer judge. Decide whether the model answer is "
                        "equivalent to the reference answer. Focus on the final answer, not style. Return only JSON. "
                        "If you can confirm the reference answer is rounded, judge a candidate as correct when it "
                        "matches the reference after applying the same rounding. If you cannot extract a clear answer "
                        "from the model response, judge it as incorrect. Be lenient towards minor formatting issues, "
                        "but be strict about mathematical correctness."
                    ),
                },
                {
                    "role": "user",
                    "content": _build_gemini_judge_prompt(
                        question=question,
                        candidate_answer=candidate_answer,
                        ground_truth=ground_truth,
                        answer_source=answer_source,
                    ),
                },
            ],
            stream=False,
            max_tokens=int(os.getenv("GEMINI_JUDGE_MAX_TOKENS", "512")),
            response_format={"type": "text"},
        )
        content = response.choices[0].message.content or ""
        correct, reason = _parse_gemini_judge_response(content)
        score = 1.0 if correct else 0.0
        if _env_flag("GEMINI_JUDGE_LOG_RESULT", default=False):
            _print_gemini_judge_result(
                score=score,
                content=content,
                candidate_answer=candidate_answer,
                ground_truth=ground_truth,
            )
        return score, {
            "judge": "gemini",
            "judge_correct": score,
            "judge_reason": reason,
            "answer_source": answer_source,
            "extracted_answer": candidate_answer if answer_source in {"answer_tag", "terminal_answer_tag"} else "",
        }
    except Exception as exc:
        if not _GEMINI_JUDGE_WARNED:
            print(f"[reward][gemini] Judge request failed; using local answer-tag result. error={exc}")
            _GEMINI_JUDGE_WARNED = True
        return None


def _print_gemini_judge_result(
    *,
    score: float,
    content: str,
    candidate_answer: str,
    ground_truth: str,
) -> None:
    max_chars = int(os.getenv("GEMINI_JUDGE_LOG_MAX_CHARS", "1000"))
    candidate_preview = _truncate_text(candidate_answer.replace("\n", "\\n"), max_chars)
    gt_preview = _truncate_text(ground_truth.replace("\n", "\\n"), max_chars)
    raw_preview = _truncate_text(content.replace("\n", "\\n"), max_chars)
    print(
        "[reward][gemini][result] "
        f"candidate={candidate_preview}, gt={gt_preview}, judge_result={score}, raw={raw_preview}",
        flush=True,
    )


def _build_gemini_judge_prompt(
    *,
    question: str,
    candidate_answer: str,
    ground_truth: str,
    answer_source: str,
) -> str:
    question = _truncate_text(question, int(os.getenv("GEMINI_JUDGE_PROMPT_MAX_CHARS", "12000")))
    candidate_answer = _truncate_text(candidate_answer, int(os.getenv("GEMINI_JUDGE_SOLUTION_MAX_CHARS", "12000")))

    return (
        "Judge whether the candidate answer is correct for the question.\n\n"
        "You should compare the candidate answer with the reference answer and decide if they are equivalent in terms of correctness. Focus on the final answer, not style. Be lenient towards minor formatting issues, but be strict about mathematical and logical correctness. "
        "If you can confirm the reference answer is rounded, judge the candidate as correct when applying the same rounding to the candidate answer yields the reference answer. "
        "If the candidate answer is not clearly correct or doesn't contain a clear answer, judge it as false. "
        "Return exactly one JSON object with this schema:\n"
        '{"correct": true/false, "reason": "brief explanation"}\n\n'
        f"Question/context:\n{question}\n\n"
        f"Reference answer:\n{ground_truth}\n\n"
        f"Candidate source:\n{answer_source}\n\n"
        f"Candidate answer/response:\n{candidate_answer}"
    )


def _format_raw_prompt(raw_prompt: Any) -> str:
    if raw_prompt is None:
        return ""
    if isinstance(raw_prompt, list):
        parts = []
        for message in raw_prompt:
            if isinstance(message, dict):
                role = message.get("role", "unknown")
                content = message.get("content", "")
                parts.append(f"[{role}] {content}")
            else:
                parts.append(str(message))
        return "\n".join(parts)
    return str(raw_prompt)


def _truncate_text(text: Any, max_chars: int) -> str:
    text = "" if text is None else str(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"


def _parse_gemini_judge_response(content: str) -> tuple[bool, str]:
    parsed = None
    try:
        parsed = json.loads(content)
    except Exception:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except Exception:
                parsed = None

    if isinstance(parsed, dict):
        correct = parsed.get("correct", False)
        if isinstance(correct, str):
            correct = correct.strip().lower() in {"true", "yes", "correct", "1"}
        return bool(correct), str(parsed.get("reason", "")).strip()

    lowered = content.strip().lower()
    correct = lowered.startswith("correct") or '"correct": true' in lowered or "'correct': true" in lowered
    return correct, _truncate_text(content, 512)


def is_equiv(str1: str | None, str2: str | None, verbose: bool = False) -> bool:
    if str1 is None and str2 is None:
        print("WARNING: Both None")
        return True
    if str1 is None or str2 is None:
        return False

    try:
        ss1 = strip_string(str1)
        ss2 = strip_string(str2)
        if verbose:
            print(ss1, ss2)
        return ss1 == ss2
    except Exception:
        return str1 == str2


def fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except Exception:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def fix_a_slash_b(string: str) -> str:
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except Exception:
        return string


def remove_right_units(string: str) -> str:
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def strip_string(string: str) -> str:
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = remove_right_units(string)
    string = string.replace("\\\\%", "")
    string = string.replace("\\%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]

    string = fix_sqrt(string)
    string = string.replace(" ", "")
    string = fix_fracs(string)

    if string == "0.5":
        string = "\\frac{1}{2}"

    string = fix_a_slash_b(string)

    return string
