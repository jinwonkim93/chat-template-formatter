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
            {"from": "system", "value": f"You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. Here are the available tools:\n<tools>{tools}</tools>"},
            {"from": "human", "value": "Search Seoul weather."},
            {
                "from": "gpt",
                "value": "<think>\nNeed current data.\n</think>\nI will search.\n<tool_call>\n{\"name\":\"search\",\"arguments\":{\"query\":\"Seoul weather\"}}\n</tool_call>",
            },
            {
                "from": "tool",
                "value": "<tool_response>\n{\"tool_call_id\":\"functions.search:0\",\"name\":\"search\",\"content\":{\"temp\":\"12C\"}}\n</tool_response>",
            },
            {"from": "gpt", "value": "<think>\nUse the tool result.\n</think>\nIt is 12C."},
        ],
    }


def test_qwen35_rendering_contains_reasoning_and_native_tool_call() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Qwen35Renderer("Qwen/Qwen3.5-9B")

    prompt, completion, text = renderer.render_example(parsed.messages, 2, parsed.tools)

    assert prompt.endswith("<think>\n")
    assert "Need current data." in completion
    assert "<function=search>" in completion
    assert "<parameter=query>" in completion
    assert "<tool_call>\n{" not in completion
    renderer.tokenize_check(text)


def test_qwen35_conversation_preserves_one_row_all_reasoning() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Qwen35Renderer("Qwen/Qwen3.5-9B")

    text = renderer.render_conversation(parsed.messages, parsed.tools)

    assert text.count("<|im_start|>assistant") == 2
    assert "Need current data." in text
    assert "Use the tool result." in text
    assert "<function=search>" in text
    assert "<tool_response>" in text
    renderer.tokenize_check(text)


def test_qwen35_training_spans_cover_assistant_only() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Qwen35Renderer("Qwen/Qwen3.5-9B")

    text, spans = renderer.render_conversation_with_spans(parsed.messages, parsed.tools)
    supervised = "".join(text[start:end] for start, end in spans)

    assert "Need current data." in supervised
    assert "Use the tool result." in supervised
    assert "Search Seoul weather." not in supervised
    assert "<tool_response>" not in supervised


def test_qwen35_hf_messages_are_role_content_chatml_companion() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Qwen35Renderer("Qwen/Qwen3.5-9B")

    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    assert set(messages[0]) == {"role", "content"}
    assert messages[0]["role"] == "system"
    assert "<tools>" in messages[0]["content"]
    assert any(m["role"] == "assistant" and "<think>" in m["content"] for m in messages)
    assert any(m["role"] == "user" and "<tool_response>" in m["content"] for m in messages)


def test_qwen35_hf_messages_render_with_assistant_spans() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Qwen35Renderer("Qwen/Qwen3.5-9B")
    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    text, spans = renderer.render_hf_messages_with_spans(messages)
    supervised = "".join(text[start:end] for start, end in spans)

    assert "<|im_start|>system" in text
    assert "Need current data." in supervised
    assert "<tool_response>" not in supervised


def test_qwen35_later_turn_does_not_put_previous_reasoning_in_prompt() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Qwen35Renderer("Qwen/Qwen3.5-9B")

    prompt, completion, _ = renderer.render_example(parsed.messages, 4, parsed.tools)

    assert "Need current data." not in prompt
    assert "Use the tool result." in completion


def test_gemma4_rendering_contains_thought_and_native_tool_call() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Gemma4Renderer("google/gemma-4-E4B-it")

    _, completion, text = renderer.render_example(parsed.messages, 2, parsed.tools)

    assert "<|channel>thought" in completion
    assert "Need current data." in completion
    assert "I will search." in completion
    assert "<|tool_call>call:search" in completion
    assert "<|tool_response>" in completion
    renderer.tokenize_check(text)


def test_gemma4_conversation_preserves_one_row_all_reasoning() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Gemma4Renderer("google/gemma-4-E4B-it")

    text = renderer.render_conversation(parsed.messages, parsed.tools)

    assert text.count("<|turn>model") == 1
    assert "Need current data." in text
    assert "Use the tool result." in text
    assert "<|tool_call>call:search" in text
    assert "<|tool_response>response:search" in text
    renderer.tokenize_check(text)


def test_gemma4_training_spans_cover_assistant_only() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Gemma4Renderer("google/gemma-4-E4B-it")

    text, spans = renderer.render_conversation_with_spans(parsed.messages, parsed.tools)
    supervised = "".join(text[start:end] for start, end in spans)

    assert "Need current data." in supervised
    assert "Use the tool result." in supervised
    assert "Search Seoul weather." not in supervised
    assert "<|tool_response>response:search" not in supervised


def test_gemma4_hf_messages_are_loadable_role_content_companion() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Gemma4Renderer("google/gemma-4-E4B-it")

    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    assert set(messages[0]) == {"role", "content"}
    assert messages[0]["role"] == "system"
    assert "<|tool>" in messages[0]["content"]
    assert any(m["role"] == "assistant" and "<|channel>thought" in m["content"] for m in messages)
    assert any(m["role"] == "user" and "<|tool_response>" in m["content"] for m in messages)


def test_gemma4_hf_messages_render_with_assistant_spans() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Gemma4Renderer("google/gemma-4-E4B-it")
    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    text, spans = renderer.render_hf_messages_with_spans(messages)
    supervised = "".join(text[start:end] for start, end in spans)

    assert "<bos><|turn>system" in text
    assert "Need current data." in supervised
    assert "<|tool_response>response:search" not in supervised


def test_gemma4_later_turn_preserves_final_reasoning() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Gemma4Renderer("google/gemma-4-E4B-it")

    prompt, completion, _ = renderer.render_example(parsed.messages, 4, parsed.tools)

    assert "Need current data." not in prompt
    assert "<|channel>thought" in completion
    assert "Use the tool result." in completion
