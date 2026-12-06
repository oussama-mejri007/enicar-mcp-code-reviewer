from __future__ import annotations

import json

import httpx
from pydantic import BaseModel

from review_agent.llm import GroqClient, Tool, run_tool_loop


class _SampleOutput(BaseModel):
    answer: str


def test_groq_client_tool_loop_translates_tool_calls_and_results():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        assert request.headers["Authorization"] == "Bearer gsk_test"
        assert payload["tool_choice"] == "required"

        if len(seen_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_note", "arguments": '{"key": "a"}'},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 10},
                },
            )

        return httpx.Response(
            200,
            json={
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "submit_result", "arguments": '{"answer": "value-a"}'},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 40, "completion_tokens": 12},
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = GroqClient(api_key="gsk_test", http_client=http)
    tool = Tool(
        name="read_note",
        description="Read note by key",
        input_schema={"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
        fn=lambda key: f"value-{key}",
    )

    result, usage = run_tool_loop(
        system="Be concise",
        prompt="Find key a",
        output_model=_SampleOutput,
        tools=[tool],
        client=client,
        model="llama-3.3-70b-versatile",
    )

    assert result.answer == "value-a"
    assert usage == {"input_tokens": 65, "output_tokens": 22, "llm_calls": 2}
    second_messages = seen_payloads[1]["messages"]
    assert second_messages[0]["role"] == "system"
    assert second_messages[-2]["role"] == "assistant"
    assert second_messages[-2]["tool_calls"][0]["id"] == "call_1"
    assert second_messages[-1] == {"role": "tool", "tool_call_id": "call_1", "content": "value-a"}


def test_groq_client_inlines_defs_and_recovers_tool_use_failed():
    from review_agent.schemas import Plan

    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        submit_schema = payload["tools"][0]["function"]["parameters"]
        assert "$defs" not in submit_schema
        assert "path" in submit_schema["properties"]["files"]["items"]["properties"]

        if len(seen_payloads) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "tool_use_failed",
                        "message": "missing properties: 'path', 'reason'",
                        "failed_generation": json.dumps({
                            "name": "submit_result",
                            "arguments": {"files": [{"file": "app/db.py", "risk": "high"}], "focus_areas": ["SQL"]},
                        }),
                    }
                },
            )

        return httpx.Response(
            200,
            json={
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "call_ok",
                            "type": "function",
                            "function": {
                                "name": "submit_result",
                                "arguments": json.dumps({
                                    "files": [{"path": "app/db.py", "risk": "high", "reason": "SQLi"}],
                                    "focus_areas": ["SQL"],
                                }),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = GroqClient(api_key="gsk_test", http_client=http)
    result, usage = run_tool_loop(
        system="Plan review",
        prompt="Review diff",
        output_model=Plan,
        client=client,
        model="openai/gpt-oss-120b",
    )

    assert result.files[0].path == "app/db.py"
    assert usage["llm_calls"] == 2
    assert seen_payloads[1]["messages"][-1]["role"] == "tool"
    assert "Invalid result" in seen_payloads[1]["messages"][-1]["content"]
