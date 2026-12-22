import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from tomato_gateway.providers.base import (
    BaseProviderAdapter,
    ProviderCompletionResult,
    ProviderStreamSession,
)
from tomato_gateway.providers.tokens import estimate_messages_tokens, estimate_text_tokens


class MockProviderAdapter(BaseProviderAdapter):
    """
    Deterministic low-latency mock LLM provider for unit tests, CI,
    and pure gateway overhead load testing (G2).
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        name: str = "mock",
        timeout_seconds: float = 10.0,
    ) -> None:
        super().__init__(client=client, timeout_seconds=timeout_seconds)
        self.name = name

    def _build_mock_reply(self, payload: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
        messages = payload.get("messages") or []
        tools = payload.get("tools") or []
        last_role = messages[-1].get("role") if messages else "user"
        last_content = str(messages[-1].get("content") or "") if messages else ""

        # If tools are provided and we haven't received a tool result yet, emit a tool call
        if tools and last_role != "tool":
            first_fn = tools[0].get("function") or {}
            fn_name = first_fn.get("name", "lookup_order")
            props = (first_fn.get("parameters") or {}).get("properties") or {}
            args: dict[str, Any] = {}
            for key, schema in props.items():
                stype = schema.get("type", "string")
                if stype == "number" or stype == "integer":
                    args[key] = 100
                elif stype == "boolean":
                    args[key] = True
                else:
                    args[key] = f"mock_{key}"
            return None, [
                {
                    "id": f"call_{uuid.uuid4().hex[:16]}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args)},
                }
            ]

        resp_fmt = payload.get("response_format") or {}
        if resp_fmt.get("type") in ("json_object", "json_schema"):
            return json.dumps({"status": "ok", "reply": last_content[:80]}), []

        return f"Mock response ({self.name}): {last_content[:120]}", []

    async def chat_completion(
        self,
        model: str,
        payload: dict[str, Any],
    ) -> ProviderCompletionResult:
        t0 = time.perf_counter()
        text, tool_calls = self._build_mock_reply(payload)
        prompt_tokens = estimate_messages_tokens(payload["messages"])
        completion_tokens = estimate_text_tokens(text or json.dumps(tool_calls))
        total_tokens = prompt_tokens + completion_tokens
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        message: dict[str, Any] = {"role": "assistant", "content": text}
        if tool_calls:
            message["tool_calls"] = tool_calls

        data = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:20]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
        }
        return ProviderCompletionResult(
            provider=self.name,
            model=model,
            response_json=data,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            provider_latency_ms=round(elapsed_ms, 2),
            tool_calls_count=len(tool_calls),
            response_text=text or "",
        )

    async def chat_completion_stream(
        self,
        model: str,
        payload: dict[str, Any],
    ) -> ProviderStreamSession:
        t0 = time.perf_counter()
        text, tool_calls = self._build_mock_reply(payload)
        prompt_tokens = estimate_messages_tokens(payload["messages"])
        completion_tokens = estimate_text_tokens(text or json.dumps(tool_calls))
        total_tokens = prompt_tokens + completion_tokens
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
        created = int(time.time())

        session = ProviderStreamSession(
            provider=self.name,
            model=model,
            chunks=_empty_iter(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            tool_calls_count=len(tool_calls),
        )

        async def _gen() -> AsyncIterator[str]:
            session.ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            # Initial role delta
            yield (
                "data: "
                + json.dumps(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                        ],
                    },
                    separators=(",", ":"),
                )
                + "\n\n"
            )

            if tool_calls:
                for idx, tc in enumerate(tool_calls):
                    yield (
                        "data: "
                        + json.dumps(
                            {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": idx,
                                                    "id": tc["id"],
                                                    "type": "function",
                                                    "function": tc["function"],
                                                }
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            },
                            separators=(",", ":"),
                        )
                        + "\n\n"
                    )
            elif text:
                words = text.split(" ")
                for i, word in enumerate(words):
                    piece = word if i == 0 else f" {word}"
                    session.collected_text_parts.append(piece)
                    yield (
                        "data: "
                        + json.dumps(
                            {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": piece},
                                        "finish_reason": None,
                                    }
                                ],
                            },
                            separators=(",", ":"),
                        )
                        + "\n\n"
                    )

            yield (
                "data: "
                + json.dumps(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "tool_calls" if tool_calls else "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": total_tokens,
                        },
                    },
                    separators=(",", ":"),
                )
                + "\n\n"
            )
            yield "data: [DONE]\n\n"
            session.provider_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            session.completed = True

        session.chunks = _gen()
        return session


async def _empty_iter() -> AsyncIterator[str]:
    if False:  # pragma: no cover
        yield ""
