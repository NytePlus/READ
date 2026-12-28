"""One reference-free ASR post-edit per utterance, via the AISpeech DeepSeek gateway.

Web lookup is opt-in. Only the model can request a search, once, before it
emits its transcript. The four recognizers and references are never inputs.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import ssl
from dataclasses import dataclass

from model.backends.web_search import TOOL, public_query, search_web

HOST = "apifusion.aispeech.com.cn"
KEY_ENV = "GUXIAOYU_AISPEECH_AIP_KEY"
MODEL = "deepseek-flash"
MAX_TOKENS = 384
PROMPT = "按语境和世界知识校正听错的人名、地名、术语，只输出修正后的原文。"
WEB_PROMPT = "凭世界知识纠正转写，仅时效存疑的公开专名用search_web核实，只给原文。"


class PostEditError(RuntimeError):
    """A failed request or unsupported protocol. Messages never contain response bodies."""


def _post(payload: dict, key_env: str) -> dict:
    key = os.environ.get(key_env, "").strip()
    if not re.fullmatch(r"[!-~]{12,1024}", key):
        raise PostEditError(f"Missing or invalid {key_env}")
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    if key.encode() in body:
        raise PostEditError("Refused credential in request body")
    conn = http.client.HTTPSConnection(HOST, timeout=150, context=ssl.create_default_context())
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body,
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise PostEditError(f"API HTTP {response.status}")
        raw = response.read(2_000_001)
        if len(raw) > 2_000_000 or key.encode() in raw:
            raise PostEditError("Invalid gateway response")
        return json.loads(raw)
    except (http.client.HTTPException, OSError, ValueError) as exc:
        raise PostEditError(f"Gateway failure ({type(exc).__name__})") from None
    finally:
        conn.close()


def _metadata(data: dict) -> dict:
    # Do not serialize a gateway message, chain of thought, tool arguments or search results.
    usage = data["usage"]
    tokens = int(usage["completion_tokens"])
    inputs = int(usage["prompt_tokens"])
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if (
        inputs < 0
        or not 0 <= tokens <= MAX_TOKENS
        or (reasoning is not None and not 0 <= int(reasoning) <= tokens)
    ):
        raise PostEditError("Invalid token usage")
    model = data.get("model", "")
    return dict(
        requested_model=MODEL,
        provider_model=model if re.fullmatch(r"(?i)deepseek[-/.a-z0-9]{1,50}", model) else "unreported",
        input_tokens=inputs,
        output_tokens=tokens,
        reasoning_tokens=None if reasoning is None else int(reasoning),
        searches=0,
        failed_searches=0,
        results=0,
        requests=1,
    )


def _answer(data: dict) -> tuple[dict, str]:
    if data.get("error"):
        raise PostEditError("Gateway returned an error")
    (answer,) = data["choices"]
    msg = answer["message"]
    if msg.get("server_tool_calls") or msg.get("annotations") or data["usage"].get("server_tool_use"):
        raise PostEditError("Unexpected server-side tool activity")
    return msg, answer["finish_reason"]


def _result(data: dict, msg: dict, finish: str) -> dict:
    if msg.get("tool_calls") or finish not in {"stop", "length", "content_filter"}:
        raise PostEditError("Unsupported completion or client tool request")
    text = msg.get("content")
    if text is None and finish != "stop":
        text = ""
    if not isinstance(text, str):
        raise PostEditError("Invalid completion")
    return dict(generated=text, finish=finish, **_metadata(data))


@dataclass(frozen=True)
class DeepSeekPostEditor:
    """Only the current ASR hypothesis and explicit prior transcript are sent."""

    web: str = "off"
    thinking: str = "disabled"
    key_env: str = KEY_ENV
    system_prompt: str | None = None
    history: str = ""

    def __post_init__(self):
        if self.web not in ("off", "auto") or self.thinking not in ("disabled", "default"):
            raise ValueError("Invalid web or thinking mode")
        if self.web == "auto" and self.thinking != "disabled":
            raise ValueError("Web tool requires non-thinking mode")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", self.key_env):
            raise ValueError("Expected an environment variable name")

    def request(self, hyp: str) -> dict:
        if not isinstance(hyp, str):
            raise TypeError("Expected a hypothesis string")
        system = self.system_prompt or (WEB_PROMPT if self.web == "auto" else PROMPT)
        messages = [{"role": "system", "content": system}]
        if self.history:
            # Previous transcript is a separate completed turn. The user message stays identical.
            messages.append({"role": "assistant", "content": self.history})
        messages.append({"role": "user", "content": hyp})
        payload = dict(
            model=MODEL,
            messages=messages,
            temperature=0,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        if self.thinking == "disabled":
            payload["thinking"] = {"type": "disabled"}
        if self.web == "auto":
            payload["tools"] = [TOOL]
        return payload

    def fingerprint(self, hyp: str) -> str:
        data = json.dumps(self.request(hyp), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()

    def generate(self, hyp: str) -> dict:
        payload = self.request(hyp)
        data = _post(payload, self.key_env)
        try:
            msg, finish = _answer(data)
            if self.web == "auto" and finish == "tool_calls":
                return self._after_search(hyp, payload, msg["tool_calls"], _metadata(data))
            return _result(data, msg, finish)
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError):
            raise PostEditError("Malformed gateway response") from None

    def _after_search(self, hyp: str, payload: dict, calls: list, usage: dict) -> dict:
        # Abstain on multiple calls, rejected keywords, missing results or a failed search.
        fallback = dict(usage, generated=hyp, finish="search_failed", failed_searches=1)
        if len(calls) != 1:
            return fallback
        call = calls[0]
        try:
            if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
                return fallback
            query = public_query(call, hyp)
            fallback["searches"] = 1
            results = search_web(query)
        except (ValueError, KeyError, TypeError, http.client.HTTPException, OSError):
            return fallback
        if not results:
            return fallback
        # The second request cannot call a tool, and has only one possible final transcript.
        payload = {k: v for k, v in payload.items() if k != "tools"}
        payload["messages"] = payload["messages"] + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": call["id"],
                        "function": {"name": "search_web", "arguments": call["function"]["arguments"]},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(results, ensure_ascii=False),
            },
        ]
        data = _post(payload, self.key_env)
        result = _result(data, *_answer(data))
        result.update(searches=1, results=len(results), requests=2)
        result["input_tokens"] += usage["input_tokens"]
        result["output_tokens"] += usage["output_tokens"]
        if usage["reasoning_tokens"] is not None:
            result["reasoning_tokens"] = usage["reasoning_tokens"] + (result["reasoning_tokens"] or 0)
        return result
