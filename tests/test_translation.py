"""
Tests for Anthropic ↔ OpenAI translation logic.
No network calls — pure unit tests.
"""
import json
import os
import sys

import pytest

# Ensure proxy module can be imported without NVIDIA_API_KEY set
os.environ.setdefault("NVIDIA_API_KEY", "test-fake-key")

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from proxy import (
    StreamTranslator,
    _MODEL_DEFAULT,
    _anthropic_messages_to_openai,
    _anthropic_tool_choice_to_openai,
    _anthropic_tools_to_openai,
    _resolve_model,
    _to_text,
    build_anthropic_response,
    build_openai_request,
)


# ─── _to_text ──────────────────────────────────────────────────────────────────

def test_to_text_string():
    assert _to_text("hello") == "hello"

def test_to_text_blocks():
    blocks = [{"type": "text", "text": "foo"}, {"type": "text", "text": "bar"}]
    assert _to_text(blocks) == "foo\nbar"

def test_to_text_ignores_non_text_blocks():
    blocks = [{"type": "image", "source": {}}, {"type": "text", "text": "hi"}]
    assert _to_text(blocks) == "hi"

def test_to_text_empty():
    assert _to_text([]) == ""


# ─── model resolution ──────────────────────────────────────────────────────────

def test_resolve_known_model():
    result = _resolve_model("claude-3-5-sonnet-20241022")
    assert result != "claude-3-5-sonnet-20241022"  # must be translated to provider model id

def test_resolve_unknown_falls_back_to_default():
    result = _resolve_model("claude-unknown-9999")
    assert result == _MODEL_DEFAULT  # unknown aliases fall back to MODEL_DEFAULT


# ─── message conversion ────────────────────────────────────────────────────────

def test_simple_user_message():
    msgs = [{"role": "user", "content": "Hello!"}]
    result = _anthropic_messages_to_openai(msgs, system=None)
    assert result == [{"role": "user", "content": "Hello!"}]

def test_system_prompt_prepended():
    msgs = [{"role": "user", "content": "Hi"}]
    result = _anthropic_messages_to_openai(msgs, system="You are a bot")
    assert result[0] == {"role": "system", "content": "You are a bot"}
    assert result[1]["role"] == "user"

def test_system_as_blocks():
    blocks = [{"type": "text", "text": "Be concise."}]
    msgs = [{"role": "user", "content": "Hi"}]
    result = _anthropic_messages_to_openai(msgs, system=blocks)
    assert result[0]["content"] == "Be concise."

def test_user_content_blocks():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "foo"}, {"type": "text", "text": "bar"}]}]
    result = _anthropic_messages_to_openai(msgs, system=None)
    assert result[0]["content"] == "foo\nbar"

def test_assistant_with_text():
    msgs = [{"role": "assistant", "content": [{"type": "text", "text": "Sure!"}]}]
    result = _anthropic_messages_to_openai(msgs, system=None)
    assert result[0]["role"] == "assistant"
    assert result[0]["content"] == "Sure!"

def test_tool_use_block_in_assistant():
    msgs = [{
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me read that."},
            {"type": "tool_use", "id": "tu_01", "name": "read_file", "input": {"path": "/etc/hosts"}},
        ],
    }]
    result = _anthropic_messages_to_openai(msgs, system=None)
    msg = result[0]
    assert msg["role"] == "assistant"
    assert msg["content"] == "Let me read that."
    assert len(msg["tool_calls"]) == 1
    tc = msg["tool_calls"][0]
    assert tc["id"] == "tu_01"
    assert tc["function"]["name"] == "read_file"
    assert json.loads(tc["function"]["arguments"]) == {"path": "/etc/hosts"}

def test_tool_result_in_user_message():
    msgs = [{
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_01", "content": "file contents here"},
        ],
    }]
    result = _anthropic_messages_to_openai(msgs, system=None)
    assert result[0]["role"] == "tool"
    assert result[0]["tool_call_id"] == "tu_01"
    assert result[0]["content"] == "file contents here"

def test_tool_result_with_block_content():
    msgs = [{
        "role": "user",
        "content": [{
            "type": "tool_result",
            "tool_use_id": "tu_02",
            "content": [{"type": "text", "text": "output"}],
        }],
    }]
    result = _anthropic_messages_to_openai(msgs, system=None)
    assert result[0]["content"] == "output"

def test_image_block_replaced_with_notice():
    msgs = [{"role": "user", "content": [{"type": "image", "source": {}}, {"type": "text", "text": "What is this?"}]}]
    result = _anthropic_messages_to_openai(msgs, system=None)
    combined = result[0]["content"]
    assert "omitted" in combined.lower()
    assert "What is this?" in combined

def test_multiturn_conversation():
    msgs = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "How are you?"},
    ]
    result = _anthropic_messages_to_openai(msgs, system=None)
    assert len(result) == 3
    assert [m["role"] for m in result] == ["user", "assistant", "user"]


# ─── tool definitions ──────────────────────────────────────────────────────────

def test_tools_converted():
    tools = [{
        "name": "search",
        "description": "Search the web",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
    }]
    result = _anthropic_tools_to_openai(tools)
    assert result[0]["type"] == "function"
    fn = result[0]["function"]
    assert fn["name"] == "search"
    assert fn["description"] == "Search the web"
    assert "properties" in fn["parameters"]

def test_tools_none_returns_none():
    assert _anthropic_tools_to_openai(None) is None
    assert _anthropic_tools_to_openai([]) is None

def test_tool_choice_auto():
    assert _anthropic_tool_choice_to_openai({"type": "auto"}) == "auto"

def test_tool_choice_any():
    assert _anthropic_tool_choice_to_openai({"type": "any"}) == "required"

def test_tool_choice_specific():
    result = _anthropic_tool_choice_to_openai({"type": "tool", "name": "bash"})
    assert result == {"type": "function", "function": {"name": "bash"}}

def test_tool_choice_none():
    assert _anthropic_tool_choice_to_openai({"type": "none"}) == "none"


# ─── full request build ────────────────────────────────────────────────────────

def test_build_openai_request_minimal():
    req = {
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hi"}],
    }
    oai = build_openai_request(req)
    assert "model" in oai
    assert oai["max_tokens"] == 100
    assert oai["messages"][0]["content"] == "hi"
    assert oai["stream"] is False

def test_build_openai_request_with_stream():
    req = {"model": "claude-3-5-sonnet-20241022", "max_tokens": 10,
           "messages": [{"role": "user", "content": "x"}], "stream": True}
    assert build_openai_request(req)["stream"] is True

def test_build_openai_request_stop_sequences():
    req = {"model": "claude-3-5-sonnet-20241022", "max_tokens": 10,
           "stop_sequences": ["END", "STOP"],
           "messages": [{"role": "user", "content": "x"}]}
    oai = build_openai_request(req)
    assert oai["stop"] == ["END", "STOP"]
    assert "stop_sequences" not in oai


# ─── response conversion ───────────────────────────────────────────────────────

def _oai_resp(content=None, tool_calls=None, finish_reason="stop"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-abc",
        "choices": [{"message": msg, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }

def test_response_text():
    resp = build_anthropic_response(_oai_resp(content="Hello!"), "claude-3-5-sonnet-20241022")
    assert resp["type"] == "message"
    assert resp["role"] == "assistant"
    assert resp["content"][0] == {"type": "text", "text": "Hello!"}
    assert resp["stop_reason"] == "end_turn"
    assert resp["usage"]["input_tokens"] == 10
    assert resp["usage"]["output_tokens"] == 5

def test_response_tool_use():
    tool_calls = [{
        "id": "call_xyz",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path":"/tmp/a"}'},
    }]
    resp = build_anthropic_response(_oai_resp(tool_calls=tool_calls, finish_reason="tool_calls"), "model")
    block = resp["content"][0]
    assert block["type"] == "tool_use"
    assert block["id"] == "call_xyz"
    assert block["name"] == "read_file"
    assert block["input"] == {"path": "/tmp/a"}
    assert resp["stop_reason"] == "tool_use"

def test_response_malformed_tool_arguments():
    tool_calls = [{"id": "x", "type": "function", "function": {"name": "fn", "arguments": "NOTJSON"}}]
    resp = build_anthropic_response(_oai_resp(tool_calls=tool_calls, finish_reason="tool_calls"), "model")
    block = resp["content"][0]
    assert "_raw_arguments" in block["input"]

def test_response_max_tokens():
    resp = build_anthropic_response(_oai_resp(content="...", finish_reason="length"), "model")
    assert resp["stop_reason"] == "max_tokens"


# ─── StreamTranslator ─────────────────────────────────────────────────────────

def _make_chunk(content=None, tool_calls=None, finish_reason=None):
    delta: dict = {}
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    choice: dict = {"delta": delta}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    return {"choices": [choice]}

def _collect(translator, chunks):
    events = list(translator.start())
    for c in chunks:
        events.extend(translator.process(c))
    events.extend(translator.finish())
    return [(et, ed) for et, ed in events]

def test_stream_start_events():
    tr = StreamTranslator("msg_1", "model", input_tokens=10)
    events = tr.start()
    types = [e[0] for e in events]
    assert "message_start" in types
    assert "ping" in types

def test_stream_text_only():
    tr = StreamTranslator("msg_1", "model")
    events = _collect(tr, [
        _make_chunk(content="Hello"),
        _make_chunk(content=" world"),
        _make_chunk(finish_reason="stop"),
    ])
    event_types = [e[0] for e in events]
    assert "message_start" in event_types
    assert "content_block_start" in event_types
    assert "content_block_delta" in event_types
    assert "content_block_stop" in event_types
    assert "message_delta" in event_types
    assert "message_stop" in event_types

    # Text deltas should carry the correct text
    deltas = [e[1]["delta"]["text"] for e in events if e[0] == "content_block_delta"]
    assert deltas == ["Hello", " world"]

    # stop_reason should be end_turn
    msg_delta = next(e[1] for e in events if e[0] == "message_delta")
    assert msg_delta["delta"]["stop_reason"] == "end_turn"

def test_stream_tool_call():
    tr = StreamTranslator("msg_2", "model")
    chunks = [
        _make_chunk(tool_calls=[{"index": 0, "id": "call_1", "type": "function",
                                  "function": {"name": "bash", "arguments": ""}}]),
        _make_chunk(tool_calls=[{"index": 0, "function": {"arguments": '{"cmd"'}}]),
        _make_chunk(tool_calls=[{"index": 0, "function": {"arguments": ':"ls"}'}}]),
        _make_chunk(finish_reason="tool_calls"),
    ]
    events = _collect(tr, chunks)
    event_types = [e[0] for e in events]

    # Should have a tool_use content block start
    starts = [e[1] for e in events if e[0] == "content_block_start"]
    assert any(s["content_block"]["type"] == "tool_use" for s in starts)
    assert any(s["content_block"]["name"] == "bash" for s in starts)

    # Input JSON deltas should appear
    json_deltas = [e[1] for e in events if e[0] == "content_block_delta"
                   and e[1]["delta"]["type"] == "input_json_delta"]
    assert len(json_deltas) == 2
    combined = "".join(d["delta"]["partial_json"] for d in json_deltas)
    assert json.loads(combined) == {"cmd": "ls"}

    # stop_reason should be tool_use
    msg_delta = next(e[1] for e in events if e[0] == "message_delta")
    assert msg_delta["delta"]["stop_reason"] == "tool_use"

def test_stream_text_then_tool():
    tr = StreamTranslator("msg_3", "model")
    chunks = [
        _make_chunk(content="Let me run that."),
        _make_chunk(tool_calls=[{"index": 0, "id": "c1", "type": "function",
                                  "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}}]),
        _make_chunk(finish_reason="tool_calls"),
    ]
    events = _collect(tr, chunks)
    types = [e[0] for e in events]
    # block_stop must appear before each new block_start (after the first)
    starts = [i for i, e in enumerate(events) if e[0] == "content_block_start"]
    stops = [i for i, e in enumerate(events) if e[0] == "content_block_stop"]
    # There must be a stop before the second block starts
    assert len(starts) == 2
    assert stops[0] < starts[1]

def test_stream_empty_chunk_ignored():
    tr = StreamTranslator("msg_4", "model")
    events = tr.process({})
    assert events == []

def test_stream_block_indices_monotonic():
    tr = StreamTranslator("msg_5", "model")
    chunks = [
        _make_chunk(content="text"),
        _make_chunk(tool_calls=[{"index": 0, "id": "t1", "function": {"name": "f", "arguments": "{}"}}]),
        _make_chunk(finish_reason="tool_calls"),
    ]
    events = _collect(tr, chunks)
    indices = [e[1].get("index") for e in events
               if e[0] in ("content_block_start", "content_block_stop", "content_block_delta")]
    # Indices should be non-decreasing (monotonic)
    for a, b in zip(indices, indices[1:]):
        if a is not None and b is not None:
            assert b >= a, f"Index went backwards: {a} → {b}"
