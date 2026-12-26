import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from tomato_gateway.providers.base import (
    BaseProviderAdapter,
    ProviderCompletionResult,
    ProviderError,
    ProviderStreamSession,
    build_provider_timeout,
    is_retryable_status,
    parse_retry_after_seconds,
)
from tomato_gateway.providers.tokens import estimate_messages_tokens, estimate_text_tokens


def _openai_to_anthropic_messages(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    system_parts: list[str] = []
    out_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "system":
            if isinstance(content, str) and content:
                system_parts.append(content)
            continue

        if role == "tool":
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id") or f"call_{uuid.uuid4().hex[:12]}",
                "content": content if isinstance(content, str) else json.dumps(content or ""),
            }
            if out_messages and out_messages[-1]["role"] == "user" and isinstance(
                out_messages[-1]["content"], list
            ):
                out_messages[-1]["content"].append(tool_block)
            else:
                out_messages.append({"role": "user", "content": [tool_block]})
            continue

        if role == "assistant" and msg.get("tool_calls"):
            blocks: list[dict[str, Any]] = []
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "name": fn.get("name", ""),
                        "input": parsed_args if isinstance(parsed_args, dict) else {},
                    }
                )
            out_messages.append({"role": "assistant", "content": blocks})
            continue

        text_content = content if isinstance(content, str) else json.dumps(content or "")
        out_messages.append(
            {
                "role": "assistant" if role == "assistant" else "user",
                "content": text_content,
            }
        )

    system_str = "\n\n".join(system_parts) if system_parts else None
    return system_str, out_messages


def _openai_to_anthropic_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    result: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") or {}
        result.append(
            {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters")
                or {"type": "object", "properties": {}},
            }
        )
    return result


class AnthropicAdapter(BaseProviderAdapter):
    """Adapter translating OpenAI chat completions to Anthropic Messages API."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        client: httpx.AsyncClient,
        timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(client=client, timeout_seconds=timeout_seconds)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    def _build_body(self, model: str, payload: dict[str, Any], stream: bool) -> dict[str, Any]:
        system_str, messages = _openai_to_anthropic_messages(payload["messages"])
        max_tokens = (
            payload.get("max_tokens")
            or payload.get("max_completion_tokens")
            or 1024
        )
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "stream": stream,
        }
        if system_str:
            body["system"] = system_str
        if payload.get("temperature") is not None:
            body["temperature"] = payload["temperature"]
        if payload.get("top_p") is not None:
            body["top_p"] = payload["top_p"]
        if payload.get("tools"):
            body["tools"] = _openai_to_anthropic_tools(payload["tools"])
        return body

    async def chat_completion(
        self,
        model: str,
        payload: dict[str, Any],
    ) -> ProviderCompletionResult:
        url = f"{self.base_url}/v1/messages"
        body = self._build_body(model, payload, stream=False)
        t0 = time.perf_counter()

        try:
            resp = await self.client.post(
                url,
                headers=self._headers(),
                json=body,
                timeout=build_provider_timeout(self.timeout_seconds),
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, f"Timeout calling anthropic: {exc}", 504, True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                self.name, f"Network error calling anthropic: {exc}", 502, True
            ) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            raise ProviderError(
                provider=self.name,
                message=resp.text[:400],
                status_code=resp.status_code,
                retryable=is_retryable_status(resp.status_code),
                raw_body=resp.text[:1000],
                retry_after_seconds=parse_retry_after_seconds(resp.headers),
            )

        data = resp.json()
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input") or {}),
                        },
                    }
                )

        response_text = "".join(text_parts)
        stop_reason = data.get("stop_reason")
        finish_reason = "tool_calls" if stop_reason == "tool_use" or tool_calls else "stop"

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        total_tokens = prompt_tokens + completion_tokens

        message: dict[str, Any] = {
            "role": "assistant",
            "content": response_text if response_text else None,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls

        openai_resp = {
            "id": data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:20]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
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
            response_json=openai_resp,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            provider_latency_ms=round(elapsed_ms, 2),
            tool_calls_count=len(tool_calls),
            response_text=response_text,
        )

    async def chat_completion_stream(
        self,
        model: str,
        payload: dict[str, Any],
    ) -> ProviderStreamSession:
        url = f"{self.base_url}/v1/messages"
        body = self._build_body(model, payload, stream=True)
        t0 = time.perf_counter()

        try:
            req = self.client.build_request(
                "POST",
                url,
                headers=self._headers(),
                json=body,
                timeout=build_provider_timeout(self.timeout_seconds),
            )
            resp = await self.client.send(req, stream=True)
        except httpx.TimeoutException as exc:
            raise ProviderError(self.name, f"Timeout streaming anthropic: {exc}", 504, True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                self.name, f"Network error streaming anthropic: {exc}", 502, True
            ) from exc

        if resp.status_code != 200:
            await resp.aread()
            msg = resp.text[:400]
            status_code = resp.status_code
            retry_after = parse_retry_after_seconds(resp.headers)
            await resp.aclose()
            raise ProviderError(
                self.name,
                msg,
                status_code,
                is_retryable_status(status_code),
                resp.text[:1000],
                retry_after_seconds=retry_after,
            )

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
        created = int(time.time())
        session = ProviderStreamSession(provider=self.name, model=model, chunks=_empty_iter())

        async def _stream_generator() -> AsyncIterator[str]:
            first_chunk = False
            tool_idx = -1
            try:
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    etype = event.get("type")
                    if etype == "message_start":
                        usage = (event.get("message") or {}).get("usage") or {}
                        session.prompt_tokens = int(usage.get("input_tokens") or 0)
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"

                    elif etype == "content_block_start":
                        block = event.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            tool_idx += 1
                            session.tool_calls_count += 1
                            chunk = {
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
                                                    "index": tool_idx,
                                                    "id": block.get("id")
                                                    or f"call_{uuid.uuid4().hex[:16]}",
                                                    "type": "function",
                                                    "function": {
                                                        "name": block.get("name", ""),
                                                        "arguments": "",
                                                    },
                                                }
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"

                    elif etype == "content_block_delta":
                        if not first_chunk:
                            first_chunk = True
                            session.ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            text = delta.get("text", "")
                            session.collected_text_parts.append(text)
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [
                                    {"index": 0, "delta": {"content": text}, "finish_reason": None}
                                ],
                            }
                            yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"
                        elif delta.get("type") == "input_json_delta":
                            partial = delta.get("partial_json", "")
                            chunk = {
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
                                                    "index": max(tool_idx, 0),
                                                    "function": {"arguments": partial},
                                                }
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"

                    elif etype == "message_delta":
                        usage = event.get("usage") or {}
                        if usage.get("output_tokens"):
                            session.completion_tokens = int(usage["output_tokens"])
                        session.total_tokens = session.prompt_tokens + session.completion_tokens
                        stop_reason = (event.get("delta") or {}).get("stop_reason")
                        finish_reason = "tool_calls" if stop_reason == "tool_use" else "stop"
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": session.prompt_tokens,
                                "completion_tokens": session.completion_tokens,
                                "total_tokens": session.total_tokens,
                            },
                        }
                        yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"

                yield "data: [DONE]\n\n"
            finally:
                session.provider_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if session.prompt_tokens == 0 and session.completion_tokens == 0:
                    session.prompt_tokens = estimate_messages_tokens(payload["messages"])
                    session.completion_tokens = estimate_text_tokens(session.response_text)
                    session.total_tokens = session.prompt_tokens + session.completion_tokens
                session.completed = True
                await resp.aclose()

        session.chunks = _stream_generator()
        return session


async def _empty_iter() -> AsyncIterator[str]:
    if False:  # pragma: no cover
        yield ""
