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

import os
from dataclasses import dataclass
from typing import Iterable

GEMINI_OLD = "gemini_old"
GEMINI_NEW = "gemini_new"

DEFAULT_OLD_BASE_URL = "https://api.novita.ai/openai"
# Provider-specific gateway values; override them with GEMINI_NEW_* variables.
DEFAULT_NEW_BASE_URL = "https://YOUR_GEMINI_GATEWAY/v1"
DEFAULT_NEW_USER_KEY = "YOUR_GATEWAY_USER_KEY"
DEFAULT_NEW_BIZ_SCENE = "YOUR_GATEWAY_BIZ_SCENE"


@dataclass(frozen=True)
class GeminiClientConfig:
    mode: str
    api_key: str
    base_url: str
    default_headers: dict[str, str] | None = None
    secret_present: bool = True


def gemini_call_mode() -> str:
    raw_mode = os.getenv("GEMINI_CALL_MODE", GEMINI_OLD).strip()
    aliases = {
        "old": GEMINI_OLD,
        "novita": GEMINI_OLD,
        "gemini_old": GEMINI_OLD,
        "new": GEMINI_NEW,
        "kigress": GEMINI_NEW,
        "gemini_new": GEMINI_NEW,
    }
    mode = aliases.get(raw_mode)
    if mode is None:
        raise ValueError(
            f"Unsupported GEMINI_CALL_MODE={raw_mode!r}; use {GEMINI_OLD} or {GEMINI_NEW}."
        )
    return mode


def resolve_gemini_client_config(
    *,
    model: str,
    old_api_key_envs: Iterable[str],
    old_base_url_envs: Iterable[str],
    old_default_base_url: str = DEFAULT_OLD_BASE_URL,
) -> GeminiClientConfig:
    mode = gemini_call_mode()
    if mode == GEMINI_NEW:
        x_api_key = _first_env(("GEMINI_NEW_X_API_KEY", "KIGRESS_X_API_KEY"))
        headers = {
            "x-api-key": x_api_key or "",
            "x-ks-user-key": os.getenv("GEMINI_NEW_X_KS_USER_KEY", DEFAULT_NEW_USER_KEY),
            "x-ks-llm-model": model,
            "x-ks-biz-scene": os.getenv("GEMINI_NEW_X_KS_BIZ_SCENE", DEFAULT_NEW_BIZ_SCENE),
        }
        return GeminiClientConfig(
            mode=mode,
            api_key=os.getenv("GEMINI_NEW_OPENAI_API_KEY", "dummy"),
            base_url=os.getenv("GEMINI_NEW_BASE_URL", DEFAULT_NEW_BASE_URL),
            default_headers=headers,
            secret_present=bool(x_api_key),
        )

    api_key = _first_env(old_api_key_envs)
    return GeminiClientConfig(
        mode=mode,
        api_key=api_key or "",
        base_url=_first_env(old_base_url_envs) or old_default_base_url,
        default_headers=None,
        secret_present=bool(api_key),
    )


def build_gemini_openai_client(
    *,
    model: str,
    old_api_key_envs: Iterable[str],
    old_base_url_envs: Iterable[str],
    old_default_base_url: str = DEFAULT_OLD_BASE_URL,
    timeout: float,
):
    from openai import OpenAI

    config = resolve_gemini_client_config(
        model=model,
        old_api_key_envs=old_api_key_envs,
        old_base_url_envs=old_base_url_envs,
        old_default_base_url=old_default_base_url,
    )
    if not config.secret_present:
        secret_name = (
            "GEMINI_NEW_X_API_KEY" if config.mode == GEMINI_NEW else "Gemini API key"
        )
        raise RuntimeError(f"GEMINI_CALL_MODE={config.mode} but {secret_name} is not set.")
    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=timeout,
        default_headers=config.default_headers,
    )


def _first_env(names: Iterable[str]) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None
