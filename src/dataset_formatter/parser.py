from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from .json_utils import dumps_json, loads_jsonish, stable_hash
from .models import ParsedConversation


DATASET_ID = "lambda/hermes-agent-reasoning-traces"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful function-calling AI assistant. Use the available tools "
    "when they help solve the user's request."
)


class ParseError(ValueError):
    pass


_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TOOL_RESPONSE_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
_TOOLS_BLOCK_RE = re.compile(r"\s*<tools>\s*.*?\s*</tools>\s*", re.DOTALL)
_HERMES_CALLING_PREAMBLE_RE = re.compile(
    r"^\s*You are a function calling AI model\.\s*"
    r"You are provided with function signatures within <tools> </tools> XML tags\..*?"
    r"Here are the available tools:\s*",
    re.DOTALL,
)
_HERMES_FUNCTION_FORMAT_RE = re.compile(
    r"\s*For each function call return a JSON object,.*?"
    r"Each function call should be enclosed within <tool_call> </tool_call> XML tags\."
    r"\s*Example:\s*<tool_call>.*?</tool_call>\s*",
    re.DOTALL,
)


def clean_system_prompt(value: str) -> str:
    """Remove Hermes tool boilerplate while preserving non-boilerplate text."""
    text = value or ""
    text = _HERMES_CALLING_PREAMBLE_RE.sub("", text)
    text = _TOOLS_BLOCK_RE.sub("\n", text)
    text = _HERMES_FUNCTION_FORMAT_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if not text or text == "You are a function calling AI model.":
        return DEFAULT_SYSTEM_PROMPT
    return text


def normalize_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if raw_tools in (None, "", []):
        return []

    parsed = loads_jsonish(raw_tools) if isinstance(raw_tools, str) else raw_tools
    if not isinstance(parsed, list):
        raise ParseError(f"tools must be a list, got {type(parsed).__name__}")

    normalized: list[dict[str, Any]] = []
    for index, tool in enumerate(parsed):
        if not isinstance(tool, dict):
            raise ParseError(f"tool #{index} must be an object")

        if isinstance(tool.get("function"), dict):
            function = deepcopy(tool["function"])
        elif "name" in tool:
            function = {
                "name": tool.get("name"),
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters"),
            }
            if "response" in tool:
                function["response"] = tool["response"]
        else:
            raise ParseError(f"tool #{index} has neither function nor name")

        if not function.get("name"):
            raise ParseError(f"tool #{index} missing function name")

        function["parameters"] = normalize_schema(function.get("parameters"))
        function.setdefault("description", "")
        normalized.append({"type": "function", "function": function})

    return normalized


def normalize_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}, "required": []}

    out = deepcopy(schema)
    out.setdefault("type", "object")
    if out.get("required") is None:
        out["required"] = []

    properties = out.get("properties")
    if isinstance(properties, dict):
        out["properties"] = {
            name: normalize_property_schema(prop) for name, prop in properties.items()
        }
    elif out.get("type") == "object":
        out["properties"] = {}

    return out


def normalize_property_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "string"}

    out = deepcopy(schema)
    if out.get("required") is None:
        out["required"] = []
    if "properties" in out and isinstance(out["properties"], dict):
        out["properties"] = {
            name: normalize_property_schema(prop) for name, prop in out["properties"].items()
        }
    if "items" in out and isinstance(out["items"], dict):
        out["items"] = normalize_property_schema(out["items"])
    return out


def parse_row(row: dict[str, Any], source_config: str, source_row_idx: int) -> ParsedConversation:
    row_id = str(row.get("id") or f"{source_config}:{source_row_idx}")
    warnings: list[str] = []
    tools = normalize_tools(row.get("tools"))
    raw_messages = row.get("conversations")
    if not isinstance(raw_messages, list):
        raise ParseError("conversations must be a list")

    messages: list[dict[str, Any]] = []
    for msg_index, raw_msg in enumerate(raw_messages):
        if not isinstance(raw_msg, dict):
            raise ParseError(f"message #{msg_index} is not an object")

        role = raw_msg.get("from")
        value = raw_msg.get("value") or ""

        if role == "system":
            messages.append({"role": "system", "content": clean_system_prompt(value)})
        elif role == "human":
            messages.append({"role": "user", "content": value})
        elif role == "gpt":
            messages.append(parse_assistant_message(value, row_id, msg_index))
        elif role == "tool":
            messages.append(parse_tool_message(value))
        else:
            raise ParseError(f"unexpected ShareGPT role {role!r} at message #{msg_index}")

    if not messages or messages[0].get("role") != "system":
        messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})

    align_tool_messages(messages, warnings)

    return ParsedConversation(
        id=row_id,
        source_config=source_config,
        source_row_idx=source_row_idx,
        category=row.get("category"),
        subcategory=row.get("subcategory"),
        task=row.get("task"),
        tools=tools,
        tools_hash=stable_hash(tools),
        messages=messages,
        warnings=warnings,
    )


def parse_assistant_message(value: str, row_id: str, msg_index: int) -> dict[str, Any]:
    reasoning_parts = [match.group(1).strip() for match in _THINK_RE.finditer(value)]
    without_thinking = _THINK_RE.sub("", value)

    tool_calls: list[dict[str, Any]] = []
    for call_index, match in enumerate(_TOOL_CALL_RE.finditer(without_thinking)):
        raw_block = match.group(1).strip()
        try:
            parsed = loads_jsonish(raw_block)
        except Exception as exc:
            raise ParseError(
                f"could not parse assistant tool_call JSON at message #{msg_index}: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise ParseError(f"assistant tool_call at message #{msg_index} is not an object")

        function = parsed.get("function") if isinstance(parsed.get("function"), dict) else parsed
        name = function.get("name")
        if not name:
            raise ParseError(f"assistant tool_call at message #{msg_index} missing name")

        arguments = function.get("arguments", parsed.get("arguments", {}))
        if isinstance(arguments, str):
            try:
                arguments = loads_jsonish(arguments)
            except Exception:
                pass
        if arguments is None:
            arguments = {}

        tool_calls.append(
            {
                "id": f"{row_id}:{msg_index}:{call_index}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )

    content = _TOOL_CALL_RE.sub("", without_thinking).strip()
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_parts:
        message["reasoning_content"] = "\n\n".join(part for part in reasoning_parts if part)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def parse_tool_message(value: str) -> dict[str, Any]:
    match = _TOOL_RESPONSE_RE.search(value)
    inner = match.group(1).strip() if match else value.strip()

    name = "unknown"
    source_tool_call_id = None
    content: Any = inner

    try:
        parsed = loads_jsonish(inner)
    except Exception:
        parsed = None

    if isinstance(parsed, dict):
        name = str(parsed.get("name") or name)
        source_tool_call_id = parsed.get("tool_call_id")
        content = parsed.get("content", parsed)

    return {
        "role": "tool",
        "tool_call_id": str(source_tool_call_id) if source_tool_call_id else "",
        "source_tool_call_id": str(source_tool_call_id) if source_tool_call_id else "",
        "name": name,
        "content": content if isinstance(content, str) else dumps_json(content),
    }


def align_tool_messages(messages: list[dict[str, Any]], warnings: list[str]) -> None:
    pending: list[dict[str, str]] = []

    for msg in messages:
        if msg.get("role") == "assistant":
            for tool_call in msg.get("tool_calls") or []:
                function = tool_call.get("function", {})
                pending.append(
                    {
                        "id": str(tool_call.get("id") or ""),
                        "name": str(function.get("name") or "unknown"),
                    }
                )
        elif msg.get("role") == "tool":
            if not pending:
                warnings.append("tool response without preceding assistant tool call")
                continue
            expected = pending.pop(0)
            msg["tool_call_id"] = expected["id"]
            if msg.get("name") in ("", "unknown"):
                msg["name"] = expected["name"]
