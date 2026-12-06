"""Explicit tool-calling loop supporting Groq (OpenAI-compatible) and Anthropic Claude.

Each agent gets a set of tools plus a special `submit_result` tool whose input
schema is the agent's Pydantic output model. Forced tool calling ensures every
turn invokes a tool until `submit_result` returns validated, typed output.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

import anthropic
import httpx
from pydantic import BaseModel, ValidationError

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5"


def _load_local_env() -> None:
    """Populate os.environ from a local .env file without overriding existing variables."""
    env_path = Path.cwd() / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


_load_local_env()

SUBMIT_TOOL = "submit_result"
MAX_TOOL_RESULT_CHARS = 20_000

# USD per million tokens (input, output). Override with REVIEW_PRICE_PER_MTOK="input,output".
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}

T = TypeVar("T", bound=BaseModel)


def _use_anthropic() -> bool:
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if provider == "anthropic":
        return True
    if provider == "groq":
        return False
    if os.environ.get("GROQ_API_KEY"):
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def get_default_model() -> str:
    if env_model := os.environ.get("REVIEW_MODEL"):
        return env_model
    return DEFAULT_ANTHROPIC_MODEL if _use_anthropic() else DEFAULT_GROQ_MODEL


DEFAULT_MODEL = get_default_model()


class AgentLoopError(RuntimeError):
    """The model did not produce a valid result within the turn budget."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


def empty_usage() -> dict:
    return {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}


def add_usage(a: dict | None, b: dict | None) -> dict:
    """LangGraph reducer: sum token usage coming from parallel nodes."""
    out = empty_usage()
    for d in (a or {}, b or {}):
        for k in out:
            out[k] += d.get(k, 0)
    return out


def price_for(model: str) -> tuple[float, float] | None:
    override = os.environ.get("REVIEW_PRICE_PER_MTOK")
    if override:
        inp, out = (float(x) for x in override.split(","))
        return inp, out
    return PRICES_PER_MTOK.get(model)


def cost_usd(usage: dict, model: str) -> float | None:
    price = price_for(model)
    if price is None:
        return None
    return usage["input_tokens"] / 1e6 * price[0] + usage["output_tokens"] / 1e6 * price[1]


def _stringify(result: Any) -> str:
    text = result if isinstance(result, str) else json.dumps(result, indent=2, default=str)
    return text[:MAX_TOOL_RESULT_CHARS]


def _inline_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local `#/$defs/...` references inline for OpenAI-compatible tool validators."""
    defs = schema.get("$defs") or {}

    def _resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref = node["$ref"]
            name = ref.rsplit("/", 1)[-1]
            if name in defs:
                merged = {k: v for k, v in node.items() if k != "$ref"}
                return _resolve({**defs[name], **merged})
        return {k: _resolve(v) for k, v in node.items() if k != "$defs"}

    return _resolve(schema)


def _recover_failed_tool_call(response: httpx.Response) -> SimpleNamespace | None:
    """Extract a failed tool call payload from Groq's `tool_use_failed` 400 error."""
    try:
        err = response.json().get("error") or {}
    except ValueError:
        return None
    if err.get("code") != "tool_use_failed":
        return None
    failed_gen = err.get("failed_generation")
    if not isinstance(failed_gen, str):
        return None
    try:
        parsed = json.loads(failed_gen)
    except json.JSONDecodeError:
        return None
    name = parsed.get("name")
    args = parsed.get("arguments")
    if not isinstance(name, str):
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="call_recovered_0", name=name, input=args)],
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=0, output_tokens=0),
    )


def _to_openai_messages(system: str, messages: list[dict]) -> list[dict[str, Any]]:
    """Convert Anthropic-style messages (including tool_use/tool_result blocks) to OpenAI format."""
    converted: list[dict[str, Any]] = []
    if system:
        converted.append({"role": "system", "content": system})

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, str):
            converted.append({"role": role, "content": content})
            continue

        if role == "assistant" and isinstance(content, list):
            tool_calls = []
            text_parts = []
            for block in content:
                btype = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
                if btype == "tool_use":
                    bid = block["id"] if isinstance(block, dict) else block.id
                    bname = block["name"] if isinstance(block, dict) else block.name
                    binput = block["input"] if isinstance(block, dict) else block.input
                    tool_calls.append({
                        "id": bid,
                        "type": "function",
                        "function": {"name": bname, "arguments": json.dumps(binput)},
                    })
                elif btype == "text":
                    btext = block["text"] if isinstance(block, dict) else getattr(block, "text", "")
                    if btext:
                        text_parts.append(btext)
            entry: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts) or None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            converted.append(entry)
            continue

        if role == "user" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    converted.append({
                        "role": "tool",
                        "tool_call_id": block["tool_use_id"],
                        "content": str(block.get("content", "")),
                    })
            continue

        converted.append({"role": role, "content": str(content)})

    return converted


class GroqClient:
    """Adapter exposing Anthropic's `.messages.create()` interface over Groq's Chat Completions API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        self.base_url = (base_url or os.environ.get("GROQ_BASE_URL") or DEFAULT_GROQ_BASE_URL).rstrip("/")
        self._http = http_client or httpx.Client(timeout=60.0)
        self.messages = SimpleNamespace(create=self._create)

    def _create(
        self,
        *,
        model: str,
        max_tokens: int,
        system: str,
        messages: list[dict],
        tools: list[dict],
        tool_choice: dict | str | None = None,
    ) -> SimpleNamespace:
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env or export it in your shell.")

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": _inline_json_schema(t["input_schema"]),
                },
            }
            for t in tools
        ]
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": _to_openai_messages(system, messages),
            "tools": openai_tools,
            "tool_choice": "required" if tool_choice else "auto",
            "temperature": 0.1,
        }

        response = self._http.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if response.status_code in (429, 500, 502, 503, 504):
            response.raise_for_status()
        if response.is_error:
            if recovered := _recover_failed_tool_call(response):
                return recovered
            if response.status_code == 400 and "tool_use_failed" in response.text:
                raise AgentLoopError(f"Groq tool call failed: {response.text}")
            hint = ""
            if response.status_code == 404:
                try:
                    m_resp = self._http.get(
                        f"{self.base_url}/models",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                    )
                    if m_resp.is_success:
                        ids = sorted(m.get("id", "") for m in m_resp.json().get("data", []) if m.get("id"))
                        if ids:
                            hint = f"\nAvailable models for your Groq key: {', '.join(ids)}"
                except Exception:
                    pass
            raise RuntimeError(
                f"Groq API error {response.status_code} for model '{model}': {response.text}{hint}"
            )
        data = response.json()

        choice = data["choices"][0]
        message = choice.get("message", {})
        blocks = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                parsed_args = {}
            blocks.append(
                SimpleNamespace(
                    type="tool_use",
                    id=tc.get("id") or f"call_{idx}",
                    name=fn.get("name", ""),
                    input=parsed_args,
                )
            )
        if not blocks and message.get("content"):
            blocks.append(SimpleNamespace(type="text", text=message["content"]))

        raw_usage = data.get("usage") or {}
        finish_reason = choice.get("finish_reason")
        stop_reason = "max_tokens" if finish_reason == "length" else "tool_use"
        return SimpleNamespace(
            content=blocks,
            stop_reason=stop_reason,
            usage=SimpleNamespace(
                input_tokens=int(raw_usage.get("prompt_tokens", 0)),
                output_tokens=int(raw_usage.get("completion_tokens", 0)),
            ),
        )


def create_llm_client() -> Any:
    """Create the default LLM client (Groq by default, or Anthropic if configured)."""
    if _use_anthropic():
        return anthropic.Anthropic()
    return GroqClient()


def run_tool_loop(
    *,
    system: str,
    prompt: str,
    output_model: type[T],
    tools: list[Tool] | None = None,
    client: Any = None,
    model: str | None = None,
    max_turns: int = 8,
    max_tokens: int = 4096,
) -> tuple[T, dict]:
    """Run the LLM with tools until it calls `submit_result`. Returns (parsed_output, usage)."""
    client = client or create_llm_client()
    model = model or get_default_model()
    tools = tools or []
    by_name = {t.name: t for t in tools}
    tool_specs = [t.spec() for t in tools] + [{
        "name": SUBMIT_TOOL,
        "description": "Submit your final answer. Call this exactly once, when you are done.",
        "input_schema": output_model.model_json_schema(),
    }]

    usage = empty_usage()
    messages: list[dict] = [{"role": "user", "content": prompt}]

    for _ in range(max_turns):
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            tools=tool_specs,
            tool_choice={"type": "any"},
        )
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens
        usage["llm_calls"] += 1
        messages.append({"role": "assistant", "content": response.content})

        results = []
        for block in response.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            if block.name == SUBMIT_TOOL:
                try:
                    return output_model.model_validate(block.input), usage
                except ValidationError as exc:
                    results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                    "content": f"Invalid result, fix and resubmit:\n{exc}"})
                continue
            tool = by_name.get(block.name)
            if tool is None:
                results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                "content": f"Unknown tool {block.name}"})
                continue
            try:
                content, is_error = _stringify(tool.fn(**block.input)), False
            except Exception as exc:  # tool errors go back to the model, which can recover
                content, is_error = f"{type(exc).__name__}: {exc}", True
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": content, "is_error": is_error})

        if not results:
            if response.stop_reason == "max_tokens":
                raise AgentLoopError("Response hit max_tokens before calling a tool")
            messages.append({"role": "user", "content": f"Call {SUBMIT_TOOL} with your answer."})
        else:
            messages.append({"role": "user", "content": results})

    raise AgentLoopError(f"No valid {SUBMIT_TOOL} call after {max_turns} turns")
