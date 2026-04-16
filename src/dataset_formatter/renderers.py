from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from transformers import AutoProcessor, AutoTokenizer

from .json_utils import dumps_json


class RenderError(RuntimeError):
    pass


class BaseRenderer:
    target: str
    model_id: str

    def render_example(
        self,
        messages: list[dict[str, Any]],
        target_index: int,
        tools: list[dict[str, Any]],
    ) -> tuple[str, str, str]:
        raise NotImplementedError

    def render_conversation(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> str:
        raise NotImplementedError

    def render_conversation_with_spans(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[str, list[tuple[int, int]]]:
        raise NotImplementedError

    def render_hf_messages_with_spans(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[str, list[tuple[int, int]]]:
        raise NotImplementedError

    def build_hf_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        raise NotImplementedError

    def tokenize_check(self, text: str) -> None:
        raise NotImplementedError


class Qwen35Renderer(BaseRenderer):
    target = "qwen3_5"

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

    def render_example(
        self,
        messages: list[dict[str, Any]],
        target_index: int,
        tools: list[dict[str, Any]],
    ) -> tuple[str, str, str]:
        target = messages[target_index]
        if target.get("role") != "assistant":
            raise RenderError("target message must be assistant")

        history = strip_history_reasoning(messages[:target_index])
        prompt = self.tokenizer.apply_chat_template(
            history,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        completion = render_qwen35_completion(target)
        if not completion.strip():
            raise RenderError("empty Qwen3.5 completion")
        return prompt, completion, prompt + completion

    def render_conversation(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> str:
        text = render_qwen35_conversation(messages, tools)
        if not text.strip():
            raise RenderError("empty Qwen3.5 conversation")
        return text

    def render_conversation_with_spans(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[str, list[tuple[int, int]]]:
        return render_qwen35_conversation_with_spans(messages, tools)

    def render_hf_messages_with_spans(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[str, list[tuple[int, int]]]:
        return render_qwen35_hf_messages_with_spans(messages)

    def build_hf_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        return build_qwen35_hf_messages(messages, tools)

    def tokenize_check(self, text: str) -> None:
        self.tokenizer(text, add_special_tokens=False)


class Gemma4Renderer(BaseRenderer):
    target = "gemma4"

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        if self.tokenizer is None and hasattr(self.processor, "tokenize"):
            # In transformers 5.0.0 this Gemma4 AutoProcessor resolves directly
            # to a tokenizer backend object rather than a wrapper with
            # `.tokenizer`.
            self.tokenizer = self.processor
        if self.tokenizer is None:
            raise RenderError(f"processor for {model_id} does not expose a tokenizer")

    def render_example(
        self,
        messages: list[dict[str, Any]],
        target_index: int,
        tools: list[dict[str, Any]],
    ) -> tuple[str, str, str]:
        target = messages[target_index]
        if target.get("role") != "assistant":
            raise RenderError("target message must be assistant")

        history = prepare_gemma_history(messages[:target_index])
        prompt = self.processor.apply_chat_template(
            history,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        completion = render_gemma4_completion(target)
        if not completion.strip():
            raise RenderError("empty Gemma4 completion")
        return prompt, completion, prompt + completion

    def render_conversation(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> str:
        text = render_gemma4_conversation(self.processor, messages, tools)
        if not text.strip():
            raise RenderError("empty Gemma4 conversation")
        return text

    def render_conversation_with_spans(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[str, list[tuple[int, int]]]:
        return render_gemma4_conversation_with_spans(self.processor, messages, tools)

    def render_hf_messages_with_spans(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[str, list[tuple[int, int]]]:
        return render_gemma4_hf_messages_with_spans(messages)

    def build_hf_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        return build_gemma4_hf_messages(self.processor, messages, tools)

    def tokenize_check(self, text: str) -> None:
        self.tokenizer(text, add_special_tokens=False)


def build_renderers(
    targets: list[str],
    qwen_model_id: str,
    gemma_model_id: str,
) -> dict[str, BaseRenderer]:
    renderers: dict[str, BaseRenderer] = {}
    for target in targets:
        if target == "qwen3_5":
            renderers[target] = Qwen35Renderer(qwen_model_id)
        elif target == "gemma4":
            renderers[target] = Gemma4Renderer(gemma_model_id)
        else:
            raise RenderError(f"unknown target {target!r}")
    return renderers


def strip_history_reasoning(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = deepcopy(messages)
    for msg in out:
        if msg.get("role") == "assistant":
            msg.pop("reasoning_content", None)
            msg.pop("reasoning", None)
    return out


def prepare_gemma_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = strip_history_reasoning(messages)
    for msg in out:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            # Gemma's template renders assistant content after forwarded tool responses.
            # Dropping the pre-tool-call preamble avoids corrupting history order; that
            # preamble is still learned when this assistant turn is the target row.
            msg["content"] = ""
    return out


def render_qwen35_completion(message: dict[str, Any]) -> str:
    reasoning = (message.get("reasoning_content") or "").strip()
    content = (message.get("content") or "").strip()
    tool_calls = message.get("tool_calls") or []

    parts: list[str] = [reasoning, "\n</think>\n\n"]
    if content:
        parts.append(content)

    for index, tool_call in enumerate(tool_calls):
        if index == 0 and content:
            parts.append("\n\n")
        elif index > 0:
            parts.append("\n")
        parts.append(render_qwen_tool_call(tool_call))

    parts.append("<|im_end|>\n")
    return "".join(parts)


def render_qwen35_conversation(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    if not messages:
        raise RenderError("cannot render empty conversation")

    start = 0
    if messages[0].get("role") == "system":
        system_content = (messages[0].get("content") or "").strip()
        start = 1
    else:
        system_content = "You are a helpful function-calling AI assistant."

    parts = [render_qwen35_system(system_content, tools)]
    index = start
    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        if role == "user":
            parts.append(f"<|im_start|>user\n{message.get('content') or ''}<|im_end|>\n")
        elif role == "assistant":
            parts.append("<|im_start|>assistant\n<think>\n")
            parts.append(render_qwen35_completion(message))
        elif role == "tool":
            parts.append("<|im_start|>user\n")
            while index < len(messages) and messages[index].get("role") == "tool":
                parts.append("<tool_response>\n")
                parts.append(str(messages[index].get("content") or ""))
                parts.append("\n</tool_response>\n")
                index += 1
            parts.append("<|im_end|>\n")
            continue
        else:
            raise RenderError(f"unexpected role in Qwen3.5 conversation: {role!r}")
        index += 1
    return "".join(parts)


class SpanWriter:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.spans: list[tuple[int, int]] = []
        self.offset = 0

    def add(self, text: str, trainable: bool = False) -> None:
        if not text:
            return
        start = self.offset
        self.parts.append(text)
        self.offset += len(text)
        if trainable:
            self.spans.append((start, self.offset))

    def finish(self) -> tuple[str, list[tuple[int, int]]]:
        return "".join(self.parts), self.spans


def render_qwen35_conversation_with_spans(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> tuple[str, list[tuple[int, int]]]:
    if not messages:
        raise RenderError("cannot render empty conversation")

    writer = SpanWriter()
    start = 0
    if messages[0].get("role") == "system":
        system_content = (messages[0].get("content") or "").strip()
        start = 1
    else:
        system_content = "You are a helpful function-calling AI assistant."

    writer.add(render_qwen35_system(system_content, tools), trainable=False)
    index = start
    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        if role == "user":
            writer.add(f"<|im_start|>user\n{message.get('content') or ''}<|im_end|>\n", trainable=False)
        elif role == "assistant":
            writer.add("<|im_start|>assistant\n<think>\n", trainable=False)
            writer.add(render_qwen35_completion(message), trainable=True)
        elif role == "tool":
            writer.add("<|im_start|>user\n", trainable=False)
            while index < len(messages) and messages[index].get("role") == "tool":
                writer.add("<tool_response>\n", trainable=False)
                writer.add(str(messages[index].get("content") or ""), trainable=False)
                writer.add("\n</tool_response>\n", trainable=False)
                index += 1
            writer.add("<|im_end|>\n", trainable=False)
            continue
        else:
            raise RenderError(f"unexpected role in Qwen3.5 conversation: {role!r}")
        index += 1
    return writer.finish()


def render_qwen35_system(system_content: str, tools: list[dict[str, Any]]) -> str:
    return f"<|im_start|>system\n{render_qwen35_system_content(system_content, tools)}<|im_end|>\n"


def render_qwen35_system_content(system_content: str, tools: list[dict[str, Any]]) -> str:
    if not tools:
        return system_content

    parts = [
        "# Tools\n\nYou have access to the following functions:\n\n<tools>",
    ]
    for tool in tools:
        parts.append("\n")
        parts.append(json.dumps(tool, ensure_ascii=False))
    parts.append(
        "\n</tools>"
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:"
        "\n\n<tool_call>\n<function=example_function_name>\n"
        "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
        "</function>\n</tool_call>"
        "\n\n<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>"
    )
    if system_content:
        parts.append("\n\n")
        parts.append(system_content)
    return "".join(parts)


def build_qwen35_hf_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> list[dict[str, str]]:
    if not messages:
        raise RenderError("cannot build messages from empty conversation")

    out: list[dict[str, str]] = []
    start = 0
    if messages[0].get("role") == "system":
        system_content = messages[0].get("content") or ""
        start = 1
    else:
        system_content = "You are a helpful function-calling AI assistant."
    out.append({"role": "system", "content": render_qwen35_system_content(system_content, tools)})

    index = start
    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        if role == "user":
            out.append({"role": "user", "content": str(message.get("content") or "")})
        elif role == "assistant":
            out.append({"role": "assistant", "content": render_qwen35_assistant_content(message)})
        elif role == "tool":
            parts: list[str] = []
            while index < len(messages) and messages[index].get("role") == "tool":
                parts.append("<tool_response>\n")
                parts.append(str(messages[index].get("content") or ""))
                parts.append("\n</tool_response>")
                index += 1
            out.append({"role": "user", "content": "\n".join(parts)})
            continue
        else:
            raise RenderError(f"unexpected role in Qwen3.5 HF messages: {role!r}")
        index += 1
    return out


def render_qwen35_hf_messages_with_spans(
    messages: list[dict[str, str]],
) -> tuple[str, list[tuple[int, int]]]:
    if not messages:
        raise RenderError("cannot render empty HF messages")

    writer = SpanWriter()
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "system":
            writer.add(f"<|im_start|>system\n{content}<|im_end|>\n", trainable=False)
        elif role == "user":
            writer.add(f"<|im_start|>user\n{content}<|im_end|>\n", trainable=False)
        elif role == "assistant":
            writer.add("<|im_start|>assistant\n", trainable=False)
            writer.add(content + "<|im_end|>\n", trainable=True)
        else:
            raise RenderError(f"unexpected Qwen3.5 HF role: {role!r}")
    return writer.finish()


def render_qwen35_assistant_content(message: dict[str, Any]) -> str:
    completion = render_qwen35_completion(message)
    if completion.endswith("<|im_end|>\n"):
        completion = completion[: -len("<|im_end|>\n")]
    return "<think>\n" + completion


def render_qwen_tool_call(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function") or {}
    name = function.get("name")
    if not name:
        raise RenderError("Qwen tool call missing function name")
    arguments = function.get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {"arguments": arguments}

    parts = [f"<tool_call>\n<function={name}>\n"]
    for key, value in arguments.items():
        parts.append(f"<parameter={key}>\n")
        if isinstance(value, str):
            parts.append(value)
        else:
            parts.append(dumps_json(value))
        parts.append("\n</parameter>\n")
    parts.append("</function>\n</tool_call>")
    return "".join(parts)


def render_gemma4_completion(message: dict[str, Any]) -> str:
    tool_calls = message.get("tool_calls") or []
    parts = [render_gemma4_assistant_segment(message)]

    if tool_calls:
        parts.append("<|tool_response>")
    else:
        parts.append("<turn|>\n")
    return "".join(parts)


def render_gemma4_conversation(
    processor: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> str:
    if not messages:
        raise RenderError("cannot render empty conversation")

    start = 0
    if messages[0].get("role") == "system":
        system_message = messages[0]
        start = 1
    else:
        system_message = {
            "role": "system",
            "content": "You are a helpful function-calling AI assistant.",
        }

    parts = [
        processor.apply_chat_template(
            [system_message],
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=True,
        )
    ]

    in_model_turn = False
    index = start
    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        next_role = messages[index + 1].get("role") if index + 1 < len(messages) else None

        if role == "user":
            if in_model_turn:
                parts.append("<turn|>\n")
                in_model_turn = False
            parts.append(f"<|turn>user\n{(message.get('content') or '').strip()}<turn|>\n")
        elif role == "assistant":
            if not in_model_turn:
                parts.append("<|turn>model\n")
                in_model_turn = True
            parts.append(render_gemma4_assistant_segment(message))
            if next_role not in ("tool", "assistant"):
                parts.append("<turn|>\n")
                in_model_turn = False
        elif role == "tool":
            if not in_model_turn:
                parts.append("<|turn>model\n")
                in_model_turn = True
            parts.append(render_gemma_tool_response(message))
            if next_role not in ("tool", "assistant"):
                parts.append("<turn|>\n")
                in_model_turn = False
        else:
            raise RenderError(f"unexpected role in Gemma4 conversation: {role!r}")
        index += 1

    if in_model_turn:
        parts.append("<turn|>\n")
    return "".join(parts)


def render_gemma4_conversation_with_spans(
    processor: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> tuple[str, list[tuple[int, int]]]:
    if not messages:
        raise RenderError("cannot render empty conversation")

    writer = SpanWriter()
    start = 0
    if messages[0].get("role") == "system":
        system_message = messages[0]
        start = 1
    else:
        system_message = {
            "role": "system",
            "content": "You are a helpful function-calling AI assistant.",
        }

    writer.add(
        processor.apply_chat_template(
            [system_message],
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=True,
        ),
        trainable=False,
    )

    in_model_turn = False
    index = start
    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        next_role = messages[index + 1].get("role") if index + 1 < len(messages) else None

        if role == "user":
            if in_model_turn:
                writer.add("<turn|>\n", trainable=False)
                in_model_turn = False
            writer.add(f"<|turn>user\n{(message.get('content') or '').strip()}<turn|>\n", trainable=False)
        elif role == "assistant":
            if not in_model_turn:
                writer.add("<|turn>model\n", trainable=False)
                in_model_turn = True
            writer.add(render_gemma4_assistant_segment(message), trainable=True)
            if next_role not in ("tool", "assistant"):
                writer.add("<turn|>\n", trainable=True)
                in_model_turn = False
        elif role == "tool":
            if not in_model_turn:
                writer.add("<|turn>model\n", trainable=False)
                in_model_turn = True
            writer.add(render_gemma_tool_response(message), trainable=False)
            if next_role not in ("tool", "assistant"):
                writer.add("<turn|>\n", trainable=False)
                in_model_turn = False
        else:
            raise RenderError(f"unexpected role in Gemma4 conversation: {role!r}")
        index += 1

    if in_model_turn:
        writer.add("<turn|>\n", trainable=False)
    return writer.finish()


def render_gemma4_assistant_segment(message: dict[str, Any]) -> str:
    reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
    content = (message.get("content") or "").strip()
    tool_calls = message.get("tool_calls") or []

    # Gemma4's native template places tool calls before assistant content. When
    # Hermes has a visible pre-tool-call preamble, fold it into thought so the
    # tool-call chronology stays valid.
    if tool_calls and content:
        reasoning = f"{reasoning}\n\n{content}".strip()
        content = ""

    parts: list[str] = []
    if reasoning:
        parts.append(f"<|channel>thought\n{reasoning}\n<channel|>")

    for tool_call in tool_calls:
        parts.append(render_gemma_tool_call(tool_call))

    if content:
        parts.append(content)
    return "".join(parts)


def build_gemma4_hf_messages(
    processor: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> list[dict[str, str]]:
    # This is a role/content companion representation for HF dataset loading
    # and inspection. Gemma4 should train from the target-native `text` field,
    # because its tokenizer template strips thought-channel content when that
    # content is placed inside a plain assistant message.
    if not messages:
        raise RenderError("cannot build messages from empty conversation")

    out: list[dict[str, str]] = []
    start = 0
    if messages[0].get("role") == "system":
        system_content = messages[0].get("content") or ""
        start = 1
    else:
        system_content = "You are a helpful function-calling AI assistant."
    out.append({"role": "system", "content": render_gemma4_system_content(processor, system_content, tools)})

    index = start
    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        if role == "user":
            out.append({"role": "user", "content": str(message.get("content") or "")})
        elif role == "assistant":
            out.append({"role": "assistant", "content": render_gemma4_assistant_segment(message)})
        elif role == "tool":
            parts: list[str] = []
            while index < len(messages) and messages[index].get("role") == "tool":
                tool = messages[index]
                parts.append(render_gemma_tool_response(tool))
                index += 1
            out.append({"role": "user", "content": "".join(parts)})
            continue
        else:
            raise RenderError(f"unexpected role in Gemma4 HF messages: {role!r}")
        index += 1
    return out


def render_gemma4_system_content(
    processor: Any,
    system_content: str,
    tools: list[dict[str, Any]],
) -> str:
    rendered = processor.apply_chat_template(
        [{"role": "system", "content": system_content}],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
    )
    prefix = "<bos><|turn>system\n"
    suffix = "<turn|>\n"
    if not rendered.startswith(prefix) or not rendered.endswith(suffix):
        raise RenderError("unexpected Gemma4 system template wrapper")
    return rendered[len(prefix) : -len(suffix)]


def render_gemma4_hf_messages_with_spans(
    messages: list[dict[str, str]],
) -> tuple[str, list[tuple[int, int]]]:
    if not messages:
        raise RenderError("cannot render empty HF messages")

    writer = SpanWriter()
    start = 0
    if messages[0].get("role") == "system":
        writer.add(f"<bos><|turn>system\n{messages[0].get('content') or ''}<turn|>\n", trainable=False)
        start = 1
    else:
        writer.add("<bos>", trainable=False)

    in_model_turn = False
    index = start
    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        content = message.get("content") or ""
        next_message = messages[index + 1] if index + 1 < len(messages) else None
        next_is_model_continuation = (
            next_message is not None
            and (
                next_message.get("role") == "assistant"
                or is_gemma_tool_response_message(next_message)
            )
        )

        if role == "user" and is_gemma_tool_response_message(message):
            if not in_model_turn:
                writer.add("<|turn>model\n", trainable=False)
                in_model_turn = True
            writer.add(content, trainable=False)
            if not next_is_model_continuation:
                writer.add("<turn|>\n", trainable=False)
                in_model_turn = False
        elif role == "user":
            if in_model_turn:
                writer.add("<turn|>\n", trainable=False)
                in_model_turn = False
            writer.add(f"<|turn>user\n{content.strip()}<turn|>\n", trainable=False)
        elif role == "assistant":
            if not in_model_turn:
                writer.add("<|turn>model\n", trainable=False)
                in_model_turn = True
            writer.add(content, trainable=True)
            if not next_is_model_continuation:
                writer.add("<turn|>\n", trainable=True)
                in_model_turn = False
        else:
            raise RenderError(f"unexpected Gemma4 HF role: {role!r}")
        index += 1

    if in_model_turn:
        writer.add("<turn|>\n", trainable=False)
    return writer.finish()


def is_gemma_tool_response_message(message: dict[str, str]) -> bool:
    return (
        message.get("role") == "user"
        and (message.get("content") or "").lstrip().startswith("<|tool_response>")
    )


def render_gemma_tool_call(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function") or {}
    name = function.get("name")
    if not name:
        raise RenderError("Gemma tool call missing function name")
    arguments = function.get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {"arguments": arguments}

    arg_text = ",".join(
        f"{key}:{format_gemma_argument(value, escape_keys=False)}"
        for key, value in sorted(arguments.items())
    )
    return f"<|tool_call>call:{name}{{{arg_text}}}<tool_call|>"


def render_gemma_tool_response(message: dict[str, Any]) -> str:
    name = message.get("name") or "unknown"
    content = message.get("content")
    return f"<|tool_response>response:{name}{{value:{format_gemma_argument(content, escape_keys=False)}}}<tool_response|>"


def format_gemma_argument(value: Any, escape_keys: bool = True) -> str:
    if isinstance(value, str):
        return f'<|"|>{value}<|"|>'
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, dict):
        items = []
        for key, child in sorted(value.items()):
            rendered_key = f'<|"|>{key}<|"|>' if escape_keys else str(key)
            items.append(f"{rendered_key}:{format_gemma_argument(child, escape_keys=escape_keys)}")
        return "{" + ",".join(items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(format_gemma_argument(item, escape_keys=escape_keys) for item in value) + "]"
    return str(value)
