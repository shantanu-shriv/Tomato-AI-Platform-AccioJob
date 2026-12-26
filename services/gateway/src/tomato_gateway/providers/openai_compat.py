import asyncio
import json
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import Any

import httpx
from redis.exceptions import RedisError
from tomato_shared.redis_client import KEY_GEMINI_TC_PREFIX, get_redis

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

logger = logging.getLogger("tomato.providers.openai_compat")

# Two-tier cache (in-process L1 + Redis L2) mapping tool_call_id -> Gemini extra_content
# (thought_signature) so multi-turn tool loops work across multiple Gateway workers.
_GEMINI_TOOL_EXTRA_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_GEMINI_CACHE_MAX = 2048
_GEMINI_REDIS_TTL_SECONDS = 300
_gemini_bg_tasks: set[asyncio.Task] = set()


async def _persist_gemini_extra_redis(tc_id: str, extra: dict[str, Any]) -> None:
    try:
        await get_redis().set(
            f"{KEY_GEMINI_TC_PREFIX}{tc_id}",
            json.dumps(extra, separators=(",", ":")),
            ex=_GEMINI_REDIS_TTL_SECONDS,
        )
    except RedisError as exc:
        logger.debug("Redis Gemini thought_signature store skipped for %s: %s", tc_id, exc)


def _remember_gemini_extra(tc_id: str, extra: dict[str, Any]) -> None:
    if not tc_id or not extra:
        return
    _GEMINI_TOOL_EXTRA_CACHE[tc_id] = extra
    _GEMINI_TOOL_EXTRA_CACHE.move_to_end(tc_id)
    while len(_GEMINI_TOOL_EXTRA_CACHE) > _GEMINI_CACHE_MAX:
        _GEMINI_TOOL_EXTRA_CACHE.popitem(last=False)
    try:
        task = asyncio.create_task(_persist_gemini_extra_redis(tc_id, extra))
    except RuntimeError:
        return
    _gemini_bg_tasks.add(task)
    task.add_done_callback(_gemini_bg_tasks.discard)


async def flush_gemini_extra_tasks() -> None:
    if _gemini_bg_tasks:
        await asyncio.gather(*list(_gemini_bg_tasks), return_exceptions=True)


async def _reattach_gemini_thought_signatures(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # Collect any tool_call_ids missing extra_content and not present in L1
    missing_ids: list[str] = []
    has_assistant_tcs = False
    for msg in messages:
        if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            has_assistant_tcs = True
            for tc in msg["tool_calls"]:
                if not tc.get("extra_content"):
                    tc_id = str(tc.get("id") or "")
                    if tc_id and tc_id not in _GEMINI_TOOL_EXTRA_CACHE:
                        missing_ids.append(tc_id)

    if not has_assistant_tcs:
        return messages

    # Single batched Redis MGET for any cross-worker tool_call_ids missing from L1
    if missing_ids:
        unique_ids = list(dict.fromkeys(missing_ids))
        try:
            raw_vals = await get_redis().mget(
                *[f"{KEY_GEMINI_TC_PREFIX}{tid}" for tid in unique_ids]
            )
            for tid, raw in zip(unique_ids, raw_vals, strict=True):
                if raw:
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            _GEMINI_TOOL_EXTRA_CACHE[tid] = parsed
                            _GEMINI_TOOL_EXTRA_CACHE.move_to_end(tid)
                    except json.JSONDecodeError:
                        continue
            while len(_GEMINI_TOOL_EXTRA_CACHE) > _GEMINI_CACHE_MAX:
                _GEMINI_TOOL_EXTRA_CACHE.popitem(last=False)
        except RedisError as exc:
            logger.debug("Redis Gemini thought_signature lookup skipped: %s", exc)

    patched: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            m_copy = dict(msg)
            new_tcs: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                if not tc_copy.get("extra_content"):
                    cached = _GEMINI_TOOL_EXTRA_CACHE.get(str(tc_copy.get("id") or ""))
                    if cached:
                        tc_copy["extra_content"] = cached
                    else:
                        tc_copy["extra_content"] = {
                            "google": {"thought_signature": "skip_thought_signature_validator"}
                        }
                new_tcs.append(tc_copy)
            m_copy["tool_calls"] = new_tcs
            patched.append(m_copy)
        else:
            patched.append(msg)
    return patched


def _extract_error_message(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str):
                return err
            if data.get("message"):
                return str(data["message"])
        if isinstance(data, list) and data and isinstance(data[0], dict):
            err = data[0].get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
    except (ValueError, TypeError, KeyError):
        return resp.text[:400] or f"Upstream HTTP {resp.status_code}"
    return resp.text[:400] or f"Upstream HTTP {resp.status_code}"


def _normalize_tool_calls(tool_calls: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tool_calls:
        return []
    normalized: list[dict[str, Any]] = []
    for tc in tool_calls:
        tc_copy = dict(tc)
        if not tc_copy.get("id"):
            tc_copy["id"] = f"call_{uuid.uuid4().hex[:16]}"
        if not tc_copy.get("type"):
            tc_copy["type"] = "function"
        fn = tc_copy.get("function")
        if isinstance(fn, dict) and not isinstance(fn.get("arguments"), str):
            fn = dict(fn)
            fn["arguments"] = json.dumps(fn.get("arguments", {}))
            tc_copy["function"] = fn
        normalized.append(tc_copy)
    return normalized


class OpenAICompatAdapter(BaseProviderAdapter):
    """
    Adapter for OpenAI-compatible chat/completions endpoints:
    OpenAI, Groq, OpenRouter, and Google Gemini (OpenAI-compat endpoint).
    """

    def __init__(
        self,
        name: str,
        api_key: str,
        base_url: str,
        client: httpx.AsyncClient,
        timeout_seconds: float = 30.0,
        extra_headers: dict[str, str] | None = None,
        default_extra_body: dict[str, Any] | None = None,
        supports_stream_options: bool = True,
        translate_max_completion_tokens: bool = False,
    ) -> None:
        super().__init__(client=client, timeout_seconds=timeout_seconds)
        self.name = name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.extra_headers = extra_headers or {}
        self.default_extra_body = default_extra_body or {}
        self.supports_stream_options = supports_stream_options
        self.translate_max_completion_tokens = translate_max_completion_tokens

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        return headers

    async def _build_body(
        self, model: str, payload: dict[str, Any], stream: bool
    ) -> dict[str, Any]:
        messages = payload["messages"]
        if self.name == "gemini":
            messages = await _reattach_gemini_thought_signatures(messages)
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }

        passthrough_keys = (
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "stop",
            "response_format",
            "user",
            "seed",
            "presence_penalty",
            "frequency_penalty",
        )
        for key in passthrough_keys:
            val = payload.get(key)
            if val is not None:
                body[key] = val

        if (
            self.translate_max_completion_tokens
            and "max_completion_tokens" in body
            and "max_tokens" not in body
        ):
            body["max_tokens"] = body.pop("max_completion_tokens")

        tools = payload.get("tools")
        if tools:
            body["tools"] = tools
            if payload.get("tool_choice") is not None:
                body["tool_choice"] = payload["tool_choice"]

        if stream and self.supports_stream_options:
            stream_opts = dict(payload.get("stream_options") or {})
            stream_opts["include_usage"] = True
            body["stream_options"] = stream_opts

        for k, v in self.default_extra_body.items():
            if k not in body and k not in payload:
                body[k] = v

        return body

    async def chat_completion(
        self,
        model: str,
        payload: dict[str, Any],
    ) -> ProviderCompletionResult:
        url = f"{self.base_url}/chat/completions"
        body = await self._build_body(model, payload, stream=False)
        t0 = time.perf_counter()

        req_timeout = build_provider_timeout(self.timeout_seconds)
        try:
            resp = await self.client.post(
                url,
                headers=self._headers(),
                json=body,
                timeout=req_timeout,
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Timeout calling {self.name}: {exc}",
                status_code=504,
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Network error calling {self.name}: {exc}",
                status_code=502,
                retryable=True,
            ) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Graceful fallback if an OpenAI-compat provider doesn't natively support response_format
        if resp.status_code == 400 and "response_format" in body:
            err_lower = resp.text.lower()
            if any(k in err_lower for k in ("response_format", "json_schema", "structured")):
                rf = body.pop("response_format")
                schema_hint = json.dumps(rf, ensure_ascii=False)
                body["messages"] = [
                    {
                        "role": "system",
                        "content": (
                            "Respond ONLY with raw valid JSON matching this format specification "
                            f"(no markdown fences): {schema_hint}"
                        ),
                    },
                    *body["messages"],
                ]
                try:
                    resp = await self.client.post(
                        url,
                        headers=self._headers(),
                        json=body,
                        timeout=req_timeout,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                except httpx.HTTPError as exc:
                    raise ProviderError(
                        provider=self.name,
                        message=f"Network error calling {self.name}: {exc}",
                        status_code=502,
                        retryable=True,
                    ) from exc

        if resp.status_code != 200:
            raise ProviderError(
                provider=self.name,
                message=_extract_error_message(resp),
                status_code=resp.status_code,
                retryable=is_retryable_status(resp.status_code),
                raw_body=resp.text[:1000],
                retry_after_seconds=parse_retry_after_seconds(resp.headers),
            )

        data = resp.json()
        data.setdefault("id", f"chatcmpl-{uuid.uuid4().hex[:20]}")
        data.setdefault("object", "chat.completion")
        data.setdefault("created", int(time.time()))
        data["model"] = data.get("model") or model

        response_text = ""
        tool_calls_count = 0
        choices = data.get("choices") or []
        for choice in choices:
            msg = choice.get("message") or {}
            if msg.get("tool_calls"):
                msg["tool_calls"] = _normalize_tool_calls(msg["tool_calls"])
                if self.name == "gemini":
                    for tc in msg["tool_calls"]:
                        if isinstance(tc.get("extra_content"), dict):
                            _remember_gemini_extra(str(tc.get("id") or ""), tc["extra_content"])
                tool_calls_count += len(msg["tool_calls"])
            content = msg.get("content")
            if not content and not msg.get("tool_calls") and isinstance(msg.get("reasoning"), str):
                content = msg["reasoning"].strip()
                msg["content"] = content
            if isinstance(content, str) and not response_text:
                response_text = content

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        if prompt_tokens == 0 and completion_tokens == 0:
            prompt_tokens = estimate_messages_tokens(payload["messages"])
            completion_tokens = estimate_text_tokens(response_text)
            total_tokens = prompt_tokens + completion_tokens
            data["usage"] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }

        return ProviderCompletionResult(
            provider=self.name,
            model=model,
            response_json=data,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            provider_latency_ms=round(elapsed_ms, 2),
            tool_calls_count=tool_calls_count,
            response_text=response_text,
        )

    async def chat_completion_stream(
        self,
        model: str,
        payload: dict[str, Any],
    ) -> ProviderStreamSession:
        url = f"{self.base_url}/chat/completions"
        body = await self._build_body(model, payload, stream=True)
        t0 = time.perf_counter()

        req_timeout = build_provider_timeout(self.timeout_seconds)

        async def _open_stream(req_body: dict[str, Any]) -> httpx.Response:
            req = self.client.build_request(
                "POST",
                url,
                headers=self._headers(),
                json=req_body,
                timeout=req_timeout,
            )
            return await self.client.send(req, stream=True)

        try:
            resp = await _open_stream(body)
            # Defensive fallback if an OpenAI-compat provider rejects stream_options
            if resp.status_code == 400 and "stream_options" in body:
                await resp.aread()
                if "stream_options" in resp.text.lower():
                    await resp.aclose()
                    body.pop("stream_options", None)
                    resp = await _open_stream(body)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Timeout opening stream to {self.name}: {exc}",
                status_code=504,
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Network error opening stream to {self.name}: {exc}",
                status_code=502,
                retryable=True,
            ) from exc

        if resp.status_code != 200:
            await resp.aread()
            msg = _extract_error_message(resp)
            raw = resp.text[:1000]
            status_code = resp.status_code
            retry_after = parse_retry_after_seconds(resp.headers)
            await resp.aclose()
            raise ProviderError(
                provider=self.name,
                message=msg,
                status_code=status_code,
                retryable=is_retryable_status(status_code),
                raw_body=raw,
                retry_after_seconds=retry_after,
            )

        session = ProviderStreamSession(
            provider=self.name,
            model=model,
            chunks=_empty_iter(),
        )
        seen_tool_indices: set[int] = set()
        tool_id_by_index: dict[int, str] = {}
        first_chunk_seen = False
        saw_done = False

        async def _stream_generator() -> AsyncIterator[str]:
            nonlocal first_chunk_seen, saw_done
            try:
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue

                    if data_str == "[DONE]":
                        saw_done = True
                        yield "data: [DONE]\n\n"
                        break

                    if not first_chunk_seen:
                        first_chunk_seen = True
                        session.ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    # Normalize tool call deltas & accumulate text/usage
                    choices = chunk.get("choices") or []
                    for choice in choices:
                        delta = choice.get("delta") or {}
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            session.collected_text_parts.append(content)
                        tc_deltas = delta.get("tool_calls")
                        if isinstance(tc_deltas, list):
                            for tc in tc_deltas:
                                idx = int(tc.get("index", 0))
                                if idx not in seen_tool_indices:
                                    seen_tool_indices.add(idx)
                                    session.tool_calls_count += 1
                                    if not tc.get("id"):
                                        tc["id"] = f"call_{uuid.uuid4().hex[:16]}"
                                    tool_id_by_index[idx] = tc["id"]
                                    tc.setdefault("type", "function")
                                elif not tc.get("id") and idx in tool_id_by_index:
                                    # Keep follow-up argument chunks clean
                                    pass
                                if self.name == "gemini" and isinstance(
                                    tc.get("extra_content"), dict
                                ):
                                    tc_id = str(tc.get("id") or tool_id_by_index.get(idx) or "")
                                    if tc_id:
                                        _remember_gemini_extra(tc_id, tc["extra_content"])

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        p_tok = int(usage.get("prompt_tokens") or 0)
                        c_tok = int(usage.get("completion_tokens") or 0)
                        t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
                        if p_tok or c_tok or t_tok:
                            session.prompt_tokens = p_tok
                            session.completion_tokens = c_tok
                            session.total_tokens = t_tok

                    yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"

                if not saw_done:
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
