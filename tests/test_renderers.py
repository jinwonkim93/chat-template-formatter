from __future__ import annotations

import json

from dataset_formatter.parser import parse_row
from dataset_formatter.renderers import Gemma4Renderer, Qwen35Renderer


def fixture_row() -> dict:
    tools = json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search web",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]
    )
    return {
        "id": "render-fixture",
        "tools": tools,
        "category": "Agent Tools",
        "subcategory": "Search",
        "task": "Search Seoul weather",
        "conversations": [
            {
                "from": "system",
                "value": (
                    "You are a function calling AI model. You are provided with function signatures "
                    f"within <tools> </tools> XML tags. Here are the available tools:\n<tools>{tools}</tools>"
                ),
            },
            {"from": "human", "value": "Search Seoul weather."},
            {
                "from": "gpt",
                "value": (
                    "<think>\nNeed current data.\n</think>\nI will search.\n<tool_call>\n"
                    '{"name":"search","arguments":{"query":"Seoul weather"}}\n</tool_call>'
                ),
            },
            {
                "from": "tool",
                "value": (
                    "<tool_response>\n"
                    '{"tool_call_id":"functions.search:0","name":"search","content":{"temp":"12C"}}'
                    "\n</tool_response>"
                ),
            },
            {"from": "gpt", "value": "<think>\nUse the tool result.\n</think>\nIt is 12C."},
        ],
    }


def supervised_text(text: str, spans: list[tuple[int, int]]) -> str:
    return "".join(text[start:end] for start, end in spans)


def test_qwen35_messages_are_native_chatml_dialect() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Qwen35Renderer("Qwen/Qwen3.5-9B")

    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    assert all(set(message) == {"role", "content"} for message in messages)
    assert messages[0]["role"] == "system"
    assert "<tools>" in messages[0]["content"]
    assert "<function=example_function_name>" in messages[0]["content"]
    assert any("<think>" in message["content"] for message in messages if message["role"] == "assistant")
    assert any("<function=search>" in message["content"] for message in messages if message["role"] == "assistant")
    assert any("<parameter=query>" in message["content"] for message in messages if message["role"] == "assistant")
    assert not any("<tool_call>\n{" in message["content"] for message in messages)
    assert any("<tool_response>" in message["content"] for message in messages if message["role"] == "user")


def test_qwen35_rendered_messages_train_assistant_only() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Qwen35Renderer("Qwen/Qwen3.5-9B")
    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    text, spans = renderer.render_hf_messages_with_spans(messages)
    supervised = supervised_text(text, spans)

    assert text.count("<|im_start|>assistant") == 2
    assert "Need current data." in supervised
    assert "Use the tool result." in supervised
    assert "Search Seoul weather." not in supervised
    assert "<tool_response>" not in supervised
    renderer.tokenize_check(text)


def test_gemma4_messages_are_native_chatml_dialect() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Gemma4Renderer("google/gemma-4-E4B-it")

    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    assert all(set(message) == {"role", "content"} for message in messages)
    assert messages[0]["role"] == "system"
    assert "<|tool>" in messages[0]["content"]
    assert any("<|channel>thought" in message["content"] for message in messages if message["role"] == "assistant")
    assert any("<|tool_call>call:search" in message["content"] for message in messages if message["role"] == "assistant")
    assert any("<|tool_response>response:search" in message["content"] for message in messages if message["role"] == "user")


def test_gemma4_rendered_messages_train_assistant_only() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Gemma4Renderer("google/gemma-4-E4B-it")
    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    text, spans = renderer.render_hf_messages_with_spans(messages)
    supervised = supervised_text(text, spans)

    assert text.count("<|turn>model") == 1
    assert "Need current data." in supervised
    assert "I will search." in supervised
    assert "Use the tool result." in supervised
    assert "Search Seoul weather." not in supervised
    assert "<|tool_response>response:search" not in supervised
    renderer.tokenize_check(text)
