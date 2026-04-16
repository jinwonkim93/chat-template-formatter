from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import orjson

from .json_utils import dumps_json, dumps_jsonl
from .renderers import Gemma4Renderer, Qwen35Renderer


DEFAULT_QWEN_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_GEMMA_MODEL = "google/gemma-4-E4B-it"


def run_validate(output_dir: Path, split: str, tokenize_check: bool) -> dict[str, Any]:
    counters: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    renderers: dict[str, Any] = {}

    for target_dir in sorted(path for path in output_dir.iterdir() if path.is_dir() and path.name != "diagnostics"):
        target = target_dir.name
        jsonl_path = target_dir / f"{split}.jsonl"
        if not jsonl_path.exists():
            continue
        with jsonl_path.open("rb") as handle:
            for line_no, line in enumerate(handle, start=1):
                counters["records_seen"] += 1
                try:
                    record = orjson.loads(line)
                    validate_record(record)
                    if tokenize_check:
                        if target not in renderers:
                            renderers[target] = build_validation_renderer(target)
                        text, spans = renderers[target].render_hf_messages_with_spans(record["messages"])
                        if not spans:
                            raise ValueError("no assistant spans found")
                        renderers[target].tokenize_check(text)
                except Exception as exc:
                    counters["failures"] += 1
                    failures.append(
                        {
                            "path": str(jsonl_path),
                            "line": line_no,
                            "error": str(exc),
                        }
                    )

    diagnostics_dir = output_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "split": split,
        "tokenize_check": tokenize_check,
        "counters": dict(counters),
        "failure_count": len(failures),
    }
    (diagnostics_dir / "validate_report.json").write_text(dumps_json(report) + "\n", encoding="utf-8")
    with (diagnostics_dir / "validate_failures.jsonl").open("w", encoding="utf-8") as handle:
        for failure in failures:
            handle.write(dumps_jsonl(failure))
    return report


def validate_record(record: dict[str, Any]) -> None:
    if set(record) != {"messages"}:
        raise ValueError(f"record must contain only messages, got {sorted(record)}")
    validate_hf_messages(record["messages"])


def validate_hf_messages(messages: Any) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    has_assistant = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"messages[{index}] is not an object")
        if set(message) != {"role", "content"}:
            raise ValueError(f"messages[{index}] must contain only role/content")
        if message["role"] not in {"system", "user", "assistant"}:
            raise ValueError(f"messages[{index}] has unsupported role {message['role']!r}")
        if not isinstance(message["content"], str):
            raise ValueError(f"messages[{index}].content must be a string")
        has_assistant = has_assistant or message["role"] == "assistant"
    if not has_assistant:
        raise ValueError("messages must contain at least one assistant message")


def build_validation_renderer(target: str) -> Any:
    if target == "qwen3_5":
        return Qwen35Renderer(DEFAULT_QWEN_MODEL)
    if target == "gemma4":
        return Gemma4Renderer(DEFAULT_GEMMA_MODEL)
    raise ValueError(f"unknown target directory {target!r}")
