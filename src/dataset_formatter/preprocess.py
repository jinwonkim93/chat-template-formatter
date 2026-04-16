from __future__ import annotations

from typing import Any, Callable

from .renderers import (
    render_gemma4_hf_messages_with_spans,
    render_qwen35_hf_messages_with_spans,
)


class PreprocessError(RuntimeError):
    pass


def make_preprocess_fn(
    target: str,
    tokenizer: Any,
    max_length: int | None = None,
    keep_text: bool = False,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a datasets.map-compatible preprocessing function.

    The input example must contain only `messages`. The returned example has
    `input_ids`, `attention_mask`, `labels`, and `assistant_masks`. Labels are
    already assistant-only: non-assistant tokens are set to -100.
    """

    def preprocess(example: dict[str, Any]) -> dict[str, Any]:
        return preprocess_messages(
            example["messages"],
            target=target,
            tokenizer=tokenizer,
            max_length=max_length,
            keep_text=keep_text,
        )

    return preprocess


def preprocess_messages(
    messages: list[dict[str, str]],
    target: str,
    tokenizer: Any,
    max_length: int | None = None,
    keep_text: bool = False,
) -> dict[str, Any]:
    text, spans = render_messages_with_spans(target, messages)
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=max_length is not None,
        max_length=max_length,
    )
    input_ids = list(encoded["input_ids"])
    attention_mask = list(encoded["attention_mask"])
    offsets = list(encoded["offset_mapping"])
    assistant_masks = build_assistant_mask(offsets, spans)
    labels = [
        token_id if mask else -100
        for token_id, mask in zip(input_ids, assistant_masks, strict=True)
    ]
    supervised_token_count = sum(assistant_masks)
    if supervised_token_count == 0:
        raise PreprocessError("record has zero supervised assistant tokens")

    result: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "assistant_masks": assistant_masks,
    }
    if keep_text:
        result["text"] = text
    return result


def render_messages_with_spans(
    target: str,
    messages: list[dict[str, str]],
) -> tuple[str, list[tuple[int, int]]]:
    if target == "qwen3_5":
        return render_qwen35_hf_messages_with_spans(messages)
    if target == "gemma4":
        return render_gemma4_hf_messages_with_spans(messages)
    raise PreprocessError(f"unknown target {target!r}")


def build_assistant_mask(
    offsets: list[tuple[int, int]] | list[list[int]],
    spans: list[tuple[int, int]],
) -> list[int]:
    mask: list[int] = []
    span_index = 0
    sorted_spans = sorted(spans)
    for raw_start, raw_end in offsets:
        start = int(raw_start)
        end = int(raw_end)
        if end <= start:
            mask.append(0)
            continue
        while span_index < len(sorted_spans) and sorted_spans[span_index][1] <= start:
            span_index += 1
        is_assistant = (
            span_index < len(sorted_spans)
            and sorted_spans[span_index][0] < end
            and sorted_spans[span_index][1] > start
        )
        mask.append(1 if is_assistant else 0)
    return mask
