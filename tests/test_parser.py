from __future__ import annotations

import json

from dataset_formatter.parser import clean_system_prompt, normalize_tools, parse_row


def test_normalize_flat_and_openai_tools() -> None:
    flat = json.dumps(
        [
            {
                "name": "write_file",
                "description": "Write a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": None,
                },
            }
        ]
    )
    openai = json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]
    )

    assert normalize_tools(flat)[0]["function"]["parameters"]["required"] == []
    assert normalize_tools(openai)[0]["function"]["name"] == "search"


def test_parse_row_extracts_reasoning_multi_tool_calls_and_tool_response() -> None:
    tools = json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
        ]
    )
    row = {
        "id": "fixture-1",
        "tools": tools,
        "category": "Agent Tools",
        "subcategory": "Search",
        "task": "Find config",
        "conversations": [
            {"from": "system", "value": f"You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. Here are the available tools:\n<tools>{tools}</tools>\nFor each function call return a JSON object, with the following pydantic model json schema for each:\n{{}}\nEach function call should be enclosed within <tool_call> </tool_call> XML tags.\nExample:\n<tool_call>\n{{'name': <function-name>,'arguments': <args-dict>}}\n</tool_call>"},
            {"from": "human", "value": "Find staging config."},
            {
                "from": "gpt",
                "value": "<think>\nNeed search, then read.\n</think>\nI will inspect it.\n<tool_call>\n{\"name\":\"search\",\"arguments\":{\"query\":\"staging config\"}}\n</tool_call>\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"config/staging.yml\"}}\n</tool_call>",
            },
            {
                "from": "tool",
                "value": "<tool_response>\n{\"tool_call_id\":\"functions.search:0\",\"name\":\"search\",\"content\":{\"success\":true}}\n</tool_response>",
            },
        ],
    }

    parsed = parse_row(row, "kimi", 0)

    assert parsed.messages[0]["role"] == "system"
    assert "<tools>" not in parsed.messages[0]["content"]
    assistant = parsed.messages[2]
    assert assistant["reasoning_content"] == "Need search, then read."
    assert assistant["content"] == "I will inspect it."
    assert [tc["function"]["name"] for tc in assistant["tool_calls"]] == ["search", "read_file"]
    assert parsed.messages[3]["tool_call_id"] == assistant["tool_calls"][0]["id"]
    assert parsed.messages[3]["name"] == "search"


def test_clean_system_prompt_preserves_custom_text() -> None:
    cleaned = clean_system_prompt(
        "Custom policy: be concise.\n<tools>[]</tools>\nExtra note: preserve this."
    )
    assert "Custom policy" in cleaned
    assert "Extra note" in cleaned
    assert "<tools>" not in cleaned
