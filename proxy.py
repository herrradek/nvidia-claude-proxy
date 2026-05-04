#!/usr/bin/env python3
"""
OpenAI-compatible ↔ Claude Code proxy.

Translates Anthropic Messages API → OpenAI Chat Completions and back,
so Claude Code CLI can use any OpenAI-compatible provider.

Supported providers (set LLM_BASE_URL + LLM_API_KEY):
  Nvidia NIM  https://integrate.api.nvidia.com/v1
  Groq        https://api.groq.com/openai/v1        (~500 tok/s free)
  Cerebras    https://api.cerebras.ai/v1             (~1800 tok/s free)
  Together    https://api.together.xyz/v1

Usage:
    ANTHROPIC_BASE_URL=http://127.0.0.1:8082
    ANTHROPIC_API_KEY=fake-key
    claude
"""
import asyncio
import json
import logging
import os
import random
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

load_dotenv()

# ─── Config ────────────────────────────────────────────────────────────────────

# Provider-agnostic names (preferred); NVIDIA_* kept for backward compatibility.
LLM_API_KEY: str = (
    os.environ.get("LLM_API_KEY")
    or os.environ.get("NVIDIA_API_KEY")
    or ""
)
LLM_BASE_URL: str = (
    os.environ.get("LLM_BASE_URL")
    or os.environ.get("NVIDIA_BASE_URL")
    or "https://integrate.api.nvidia.com/v1"
)

PORT: int = int(os.environ.get("PORT", "8082"))
LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO").upper()
MAX_RETRIES: int = int(os.environ.get("MAX_RETRIES", "3"))

_MODEL_DEFAULT = os.environ.get("MODEL_DEFAULT", "meta/llama-3.3-70b-instruct")
_MODEL_FAST    = os.environ.get("MODEL_FAST",    "meta/llama-3.3-70b-instruct")
_MODEL_SMART   = os.environ.get("MODEL_SMART",   "meta/llama-3.3-70b-instruct")
_MODEL_REASON  = os.environ.get("MODEL_REASON",  "meta/llama-3.3-70b-instruct")

# Every Claude model name → NIM model ID
MODEL_MAP: dict[str, str] = {
    "claude-3-5-sonnet-20241022":  _MODEL_DEFAULT,
    "claude-3-5-sonnet-20240620":  _MODEL_DEFAULT,
    "claude-3-7-sonnet-20250219":  _MODEL_DEFAULT,
    "claude-sonnet-4-5":           _MODEL_DEFAULT,
    "claude-sonnet-4-6":           _MODEL_DEFAULT,
    "claude-3-5-haiku-20241022":   _MODEL_FAST,
    "claude-3-haiku-20240307":     _MODEL_FAST,
    "claude-haiku-4-5":            _MODEL_FAST,
    "claude-haiku-4-5-20251001":   _MODEL_FAST,
    "claude-3-opus-20240229":      _MODEL_SMART,
    "claude-opus-4-5":             _MODEL_SMART,
    "claude-opus-4-7":             _MODEL_SMART,
}

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)-8s %(message)s",
)
log = logging.getLogger("nim-proxy")

_client: httpx.AsyncClient | None = None


# ─── App lifecycle ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _client
    if not LLM_API_KEY:
        log.error(
            "LLM_API_KEY (or NVIDIA_API_KEY) is not set.\n"
            "  1. Copy .env.example to .env\n"
            "  2. Set LLM_API_KEY to your provider's API key\n"
            "  3. Re-run ./start.sh"
        )
        raise SystemExit(1)

    _client = httpx.AsyncClient(
        http2=True,
        limits=httpx.Limits(
            max_keepalive_connections=20,
            max_connections=50,
            keepalive_expiry=60,
        ),
        timeout=httpx.Timeout(connect=10.0, read=300.0, write=10.0, pool=10.0),
    )

    log.info("Proxy ready  →  http://127.0.0.1:%d", PORT)
    log.info("Default model: %s", _MODEL_DEFAULT)
    log.info("Set in Claude Code shell:")
    log.info("  export ANTHROPIC_BASE_URL=http://127.0.0.1:%d", PORT)
    log.info("  export ANTHROPIC_API_KEY=fake-key")
    yield
    await _client.aclose()


app = FastAPI(lifespan=lifespan, title="LLM ↔ Claude Code Proxy")


# ─── Helpers ────────────────────────────────────────────────────────────────────

def _resolve_model(requested: str) -> str:
    return MODEL_MAP.get(requested, _MODEL_DEFAULT)


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def _nim_error(error_type: str, message: str | bytes) -> dict:
    return {"type": "error", "error": {"type": error_type, "message": str(message)}}


def _http_error_type(status: int) -> str:
    return {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        429: "rate_limit_error",
    }.get(status, "api_error")


async def _backoff(attempt: int) -> None:
    delay = (2 ** attempt) + random.uniform(0.0, 0.5)
    log.warning("Retrying in %.1fs (attempt %d/%d)", delay, attempt + 1, MAX_RETRIES)
    await asyncio.sleep(delay)


async def _rate_limit_backoff(headers: httpx.Headers, attempt: int) -> None:
    raw = headers.get("Retry-After", "")
    try:
        wait = max(float(raw), 5.0)
    except (ValueError, TypeError):
        # No Retry-After header — use progressive backoff: 30s, 60s, 90s …
        wait = min(30.0 * (attempt + 1), 120.0)
    log.warning("Rate limited (429) — waiting %.0fs before retry %d/%d", wait, attempt + 1, MAX_RETRIES)
    await asyncio.sleep(wait)


# ─── Request translation: Anthropic → OpenAI ───────────────────────────────────

def _to_text(content: Any) -> str:
    """Extract plain text from Anthropic content (str or list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _anthropic_messages_to_openai(messages: list[dict], system: Any) -> list[dict]:
    result: list[dict] = []

    if system:
        text = _to_text(system) if not isinstance(system, str) else system
        if text:
            result.append({"role": "system", "content": text})

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        # Simple string content — pass through
        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            result.append({"role": role, "content": str(content)})
            continue

        if role == "user":
            text_parts: list[str] = []
            tool_results: list[dict] = []

            for block in content:
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "tool_result":
                    tc = block.get("content", "")
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id", ""),
                        "content": _to_text(tc) if isinstance(tc, list) else str(tc),
                    })
                elif btype == "image":
                    text_parts.append("[image omitted — NIM text models do not support vision]")

            if text_parts:
                result.append({"role": "user", "content": "\n".join(text_parts)})
            result.extend(tool_results)

        elif role == "assistant":
            text_parts = []
            tool_calls: list[dict] = []

            for block in content:
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "thinking":
                    think = block.get("thinking", "")
                    if think:
                        text_parts.insert(0, f"<think>\n{think}\n</think>")
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": block.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input", {})),
                        },
                    })

            oai_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) or None,
            }
            if tool_calls:
                oai_msg["tool_calls"] = tool_calls
            result.append(oai_msg)

    return result


def _anthropic_tools_to_openai(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t.get("name", ""),
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {}),
            },
        }
        for t in tools
    ]


def _anthropic_tool_choice_to_openai(tc: Any) -> Any:
    if not tc:
        return None
    if isinstance(tc, str):
        return tc
    t = tc.get("type")
    if t == "auto":   return "auto"
    if t == "any":    return "required"
    if t == "none":   return "none"
    if t == "tool":   return {"type": "function", "function": {"name": tc.get("name", "")}}
    return "auto"


def build_openai_request(req: dict) -> dict:
    model = _resolve_model(req.get("model", ""))
    messages = _anthropic_messages_to_openai(
        req.get("messages", []),
        req.get("system"),
    )
    oai: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": req.get("stream", False),
    }
    for key, oai_key in [
        ("max_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
    ]:
        if key in req:
            oai[oai_key] = req[key]
    if "stop_sequences" in req:
        oai["stop"] = req["stop_sequences"]

    tools = _anthropic_tools_to_openai(req.get("tools"))
    if tools:
        oai["tools"] = tools
        tc = _anthropic_tool_choice_to_openai(req.get("tool_choice"))
        if tc:
            oai["tool_choice"] = tc

    return oai


# ─── Response translation: OpenAI → Anthropic ──────────────────────────────────

_FINISH = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}


def build_anthropic_response(oai: dict, original_model: str) -> dict:
    choice = oai.get("choices", [{}])[0]
    msg = choice.get("message", {})
    content: list[dict] = []

    if msg.get("content"):
        content.append({"type": "text", "text": msg["content"]})

    for tc in msg.get("tool_calls", []):
        fn = tc.get("function", {})
        try:
            input_data = json.loads(fn.get("arguments", "{}") or "{}")
        except (json.JSONDecodeError, TypeError):
            input_data = {"_raw_arguments": fn.get("arguments", "")}
        content.append({
            "type": "tool_use",
            "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:12]}"),
            "name": fn.get("name", ""),
            "input": input_data,
        })

    usage = oai.get("usage", {})
    return {
        "id": f"msg_{oai.get('id', uuid.uuid4().hex)}"[:36],
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": original_model,
        "stop_reason": _FINISH.get(choice.get("finish_reason", "stop"), "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


# ─── Streaming translator ───────────────────────────────────────────────────────

class StreamTranslator:
    """
    Stateful converter: OpenAI streaming chunks → Anthropic SSE event tuples.

    OpenAI sends: data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}
    Anthropic expects a sequence: message_start → content_block_start →
        content_block_delta* → content_block_stop → message_delta → message_stop
    """

    def __init__(self, message_id: str, model: str, input_tokens: int = 0):
        self.message_id = message_id
        self.model = model
        self.input_tokens = input_tokens
        self.output_tokens = 0
        self._next_idx = 0                    # next block index to assign
        self._open_idx: int | None = None     # currently open block index (None = none open)
        self._open_type: str | None = None    # "text" | "tool"
        self._tc_map: dict[int, int] = {}     # OAI tool_call.index → our block index
        self.stop_reason = "end_turn"

    # ── Block lifecycle ────────────────────────────────────────────────────────

    def _close(self) -> list[tuple[str, dict]]:
        if self._open_idx is None:
            return []
        ev = [("content_block_stop", {"type": "content_block_stop", "index": self._open_idx})]
        self._open_idx = None
        self._open_type = None
        return ev

    def _open_text(self) -> list[tuple[str, dict]]:
        evs = self._close()
        idx = self._next_idx
        self._next_idx += 1
        self._open_idx, self._open_type = idx, "text"
        evs.append(("content_block_start", {
            "type": "content_block_start",
            "index": idx,
            "content_block": {"type": "text", "text": ""},
        }))
        return evs

    def _open_tool(self, tc_idx: int, tool_id: str, name: str) -> list[tuple[str, dict]]:
        evs = self._close()
        idx = self._next_idx
        self._next_idx += 1
        self._open_idx, self._open_type = idx, "tool"
        self._tc_map[tc_idx] = idx
        evs.append(("content_block_start", {
            "type": "content_block_start",
            "index": idx,
            "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}},
        }))
        return evs

    # ── Public interface ────────────────────────────────────────────────────────

    def start(self) -> list[tuple[str, dict]]:
        return [
            ("message_start", {
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": self.model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": self.input_tokens, "output_tokens": 1},
                },
            }),
            ("ping", {"type": "ping"}),
        ]

    def process(self, chunk: dict) -> list[tuple[str, dict]]:
        evs: list[tuple[str, dict]] = []
        choices = chunk.get("choices", [])
        if not choices:
            return evs

        choice = choices[0]
        delta = choice.get("delta", {})

        if chunk.get("usage"):
            self.output_tokens = chunk["usage"].get("completion_tokens", self.output_tokens)

        # Text
        text = delta.get("content")
        if text:
            if self._open_type != "text":
                evs.extend(self._open_text())
            evs.append(("content_block_delta", {
                "type": "content_block_delta",
                "index": self._open_idx,
                "delta": {"type": "text_delta", "text": text},
            }))
            self.output_tokens += 1  # approximate when provider omits per-chunk usage

        # Tool calls
        for tc in delta.get("tool_calls", []):
            tc_idx = tc.get("index", 0)

            if tc_idx not in self._tc_map:
                tool_id = tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"
                name = (tc.get("function") or {}).get("name", "")
                evs.extend(self._open_tool(tc_idx, tool_id, name))

            args = (tc.get("function") or {}).get("arguments", "")
            if args:
                evs.append(("content_block_delta", {
                    "type": "content_block_delta",
                    "index": self._tc_map[tc_idx],
                    "delta": {"type": "input_json_delta", "partial_json": args},
                }))

        if choice.get("finish_reason"):
            self.stop_reason = _FINISH.get(choice["finish_reason"], "end_turn")

        return evs

    def finish(self) -> list[tuple[str, dict]]:
        return [
            *self._close(),
            ("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": self.stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": self.output_tokens},
            }),
            ("message_stop", {"type": "message_stop"}),
        ]


# ─── HTTP request to Nvidia NIM ────────────────────────────────────────────────

_BASE_HEADERS = {"Content-Type": "application/json"}


def _auth_headers() -> dict[str, str]:
    return {**_BASE_HEADERS, "Authorization": f"Bearer {LLM_API_KEY}"}


# ─── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/healthz")
async def health():
    return {"status": "ok", "default_model": _MODEL_DEFAULT}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": alias, "object": "model", "created": 0, "owned_by": "nvidia-nim"}
            for alias in MODEL_MAP
        ],
    }


@app.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    body = await request.json()
    chars = sum(len(str(m.get("content", ""))) for m in body.get("messages", []))
    return {"input_tokens": max(1, chars // 4)}


@app.post("/v1/messages")
async def messages_endpoint(request: Request):
    try:
        req = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content=_nim_error(
            "invalid_request_error", "Request body must be valid JSON"
        ))

    original_model = req.get("model", "claude-3-5-sonnet-20241022")
    oai_req = build_openai_request(req)

    if req.get("stream"):
        return StreamingResponse(
            _do_stream(oai_req, original_model),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return await _do_request(oai_req, original_model)


# ─── Non-streaming handler ──────────────────────────────────────────────────────

async def _do_request(oai_req: dict, original_model: str) -> JSONResponse:
    url = f"{LLM_BASE_URL}/chat/completions"

    for attempt in range(MAX_RETRIES):
        try:
            resp = await _client.post(url, json=oai_req, headers=_auth_headers())
        except httpx.TimeoutException:
            if attempt < MAX_RETRIES - 1:
                await _backoff(attempt)
                continue
            return JSONResponse(status_code=503, content=_nim_error("overloaded_error", "Upstream provider timeout"))

        if resp.status_code == 429 and attempt < MAX_RETRIES - 1:
            await _rate_limit_backoff(resp.headers, attempt)
            continue

        if resp.status_code >= 500 and attempt < MAX_RETRIES - 1:
            await _backoff(attempt)
            continue

        if resp.status_code != 200:
            return JSONResponse(
                status_code=resp.status_code,
                content=_nim_error(_http_error_type(resp.status_code), resp.text),
            )

        try:
            return JSONResponse(content=build_anthropic_response(resp.json(), original_model))
        except Exception as exc:
            log.error("Failed to parse provider response: %s", exc)
            return JSONResponse(status_code=502, content=_nim_error("api_error", str(exc)))

    return JSONResponse(status_code=503, content=_nim_error("overloaded_error", "All retries exhausted"))


# ─── Streaming handler ──────────────────────────────────────────────────────────

async def _do_stream(oai_req: dict, original_model: str) -> AsyncIterator[bytes]:
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    url = f"{LLM_BASE_URL}/chat/completions"

    for attempt in range(MAX_RETRIES):
        try:
            async with _client.stream("POST", url, json=oai_req, headers=_auth_headers()) as resp:

                if resp.status_code == 429 and attempt < MAX_RETRIES - 1:
                    await _rate_limit_backoff(resp.headers, attempt)
                    continue

                if resp.status_code != 200:
                    err_body = await resp.aread()
                    # Still need to send message_start so Claude Code can parse the error
                    tr = StreamTranslator(msg_id, original_model)
                    for et, ed in tr.start():
                        yield _sse(et, ed)
                    yield _sse("error", _nim_error(
                        _http_error_type(resp.status_code), err_body.decode()
                    ))
                    return

                tr = StreamTranslator(msg_id, original_model)
                for et, ed in tr.start():
                    yield _sse(et, ed)

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    for et, ed in tr.process(chunk):
                        yield _sse(et, ed)

                for et, ed in tr.finish():
                    yield _sse(et, ed)
                return

        except httpx.ConnectTimeout:
            if attempt < MAX_RETRIES - 1:
                await _backoff(attempt)
                continue
            tr = StreamTranslator(msg_id, original_model)
            for et, ed in tr.start():
                yield _sse(et, ed)
            yield _sse("error", _nim_error("overloaded_error", "Connection timeout to upstream provider"))
            return
        except httpx.TimeoutException:
            if attempt < MAX_RETRIES - 1:
                await _backoff(attempt)
                continue
            tr = StreamTranslator(msg_id, original_model)
            for et, ed in tr.start():
                yield _sse(et, ed)
            yield _sse("error", _nim_error("overloaded_error", "Upstream provider timed out"))
            return

    tr = StreamTranslator(msg_id, original_model)
    for et, ed in tr.start():
        yield _sse(et, ed)
    yield _sse("error", _nim_error("overloaded_error", "All retries exhausted"))


# ─── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level=LOG_LEVEL.lower())
