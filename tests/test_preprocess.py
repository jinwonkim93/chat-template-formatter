from __future__ import annotations

import json

from transformers import AutoProcessor, AutoTokenizer

from dataset_formatter.parser import parse_row
from dataset_formatter.preprocess import preprocess_messages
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
        "id": "preprocess-fixture",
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


def test_qwen35_preprocess_from_messages_only() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Qwen35Renderer("Qwen/Qwen3.5-9B")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    output = preprocess_messages(
        messages,
        target="qwen3_5",
        tokenizer=tokenizer,
        max_length=4096,
    )

    assert set(output) == {"input_ids", "attention_mask", "labels", "assistant_masks"}
    assert len(output["input_ids"]) == len(output["labels"]) == len(output["assistant_masks"])
    assert sum(label != -100 for label in output["labels"]) == sum(output["assistant_masks"])
    assert sum(output["assistant_masks"]) > 0


def test_gemma4_preprocess_from_messages_only() -> None:
    parsed = parse_row(fixture_row(), "kimi", 0)
    renderer = Gemma4Renderer("google/gemma-4-E4B-it")
    tokenizer = AutoProcessor.from_pretrained("google/gemma-4-E4B-it")
    messages = renderer.build_hf_messages(parsed.messages, parsed.tools)

    output = preprocess_messages(
        messages,
        target="gemma4",
        tokenizer=tokenizer,
        max_length=4096,
    )

    assert set(output) == {"input_ids", "attention_mask", "labels", "assistant_masks"}
    assert len(output["input_ids"]) == len(output["labels"]) == len(output["assistant_masks"])
    assert sum(label != -100 for label in output["labels"]) == sum(output["assistant_masks"])
    assert sum(output["assistant_masks"]) > 0
