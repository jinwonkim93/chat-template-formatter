from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from datasets import load_dataset

from .json_utils import dumps_json, dumps_jsonl
from .models import ParsedConversation, Reject
from .parser import DATASET_ID, ParseError, parse_row
from .renderers import BaseRenderer, RenderError, build_renderers


def run_convert(
    output_dir: Path,
    configs: list[str],
    targets: list[str],
    qwen_model_id: str,
    gemma_model_id: str,
    split: str,
    limit: int | None,
    streaming: bool,
    tokenize_check: bool,
    sample_mode: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir = output_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    renderers = build_renderers(targets, qwen_model_id, gemma_model_id)
    output_files = {
        target: output_dir / target / f"{split}.jsonl"
        for target in targets
    }
    for path in output_files.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    counters: Counter[str] = Counter()
    target_counters: dict[str, Counter[str]] = defaultdict(Counter)
    rejects: list[Reject] = []

    handles = {target: path.open("w", encoding="utf-8") for target, path in output_files.items()}
    try:
        for config in configs:
            rows = iter_dataset_rows(config=config, split=split, streaming=streaming)
            for row_idx, row in enumerate(rows):
                if limit is not None and row_idx >= limit:
                    break
                counters["source_rows_seen"] += 1
                try:
                    parsed = parse_row(row, config, row_idx)
                except Exception as exc:
                    counters["parse_rejects"] += 1
                    rejects.append(Reject(config, row_idx, row.get("id") if isinstance(row, dict) else None, "parse", str(exc)))
                    continue

                for target, renderer in renderers.items():
                    if sample_mode == "conversation":
                        write_conversation_for_target(
                            parsed=parsed,
                            target=target,
                            renderer=renderer,
                            handle=handles[target],
                            tokenize_check=tokenize_check,
                            counters=counters,
                            target_counter=target_counters[target],
                            rejects=rejects,
                        )
                    elif sample_mode == "assistant_turns":
                        write_examples_for_target(
                            parsed=parsed,
                            target=target,
                            renderer=renderer,
                            handle=handles[target],
                            tokenize_check=tokenize_check,
                            counters=counters,
                            target_counter=target_counters[target],
                            rejects=rejects,
                        )
                    else:
                        raise ValueError(f"unknown sample mode {sample_mode!r}")

                if counters["source_rows_seen"] % 100 == 0:
                    print(
                        f"processed {counters['source_rows_seen']} source rows; "
                        f"examples={counters['examples_written']} rejects={len(rejects)}",
                        file=sys.stderr,
                    )
    finally:
        for handle in handles.values():
            handle.close()

    report = {
        "dataset_id": DATASET_ID,
        "split": split,
        "configs": configs,
        "targets": targets,
        "qwen_model_id": qwen_model_id,
        "gemma_model_id": gemma_model_id,
        "streaming": streaming,
        "tokenize_check": tokenize_check,
        "sample_mode": sample_mode,
        "counters": dict(counters),
        "target_counters": {target: dict(counter) for target, counter in target_counters.items()},
        "output_files": {target: str(path) for target, path in output_files.items()},
        "reject_count": len(rejects),
    }
    (diagnostics_dir / "report.json").write_text(dumps_json(report) + "\n", encoding="utf-8")
    with (diagnostics_dir / "rejects.jsonl").open("w", encoding="utf-8") as handle:
        for reject in rejects:
            handle.write(dumps_jsonl(reject.as_dict()))
    return report


def iter_dataset_rows(config: str, split: str, streaming: bool) -> Iterable[dict[str, Any]]:
    dataset = load_dataset(DATASET_ID, config, split=split, streaming=streaming)
    for row in dataset:
        yield dict(row)


def write_examples_for_target(
    parsed: ParsedConversation,
    target: str,
    renderer: BaseRenderer,
    handle: Any,
    tokenize_check: bool,
    counters: Counter[str],
    target_counter: Counter[str],
    rejects: list[Reject],
) -> None:
    for turn_idx, message in enumerate(parsed.messages):
        if message.get("role") != "assistant":
            continue

        try:
            prompt, completion, text = renderer.render_example(parsed.messages, turn_idx, parsed.tools)
            if tokenize_check:
                renderer.tokenize_check(text)
        except Exception as exc:
            counters["render_rejects"] += 1
            target_counter["render_rejects"] += 1
            rejects.append(
                Reject(parsed.source_config, parsed.source_row_idx, parsed.id, "render", str(exc), turn_idx, target)
            )
            continue

        tool_calls = message.get("tool_calls") or []
        record = {
            "id": parsed.id,
            "source_config": parsed.source_config,
            "source_row_idx": parsed.source_row_idx,
            "turn_idx": turn_idx,
            "target": target,
            "model_id": renderer.model_id,
            "sample_mode": "assistant_turns",
            "prompt": prompt,
            "completion": completion,
            "text": text,
            "category": parsed.category,
            "subcategory": parsed.subcategory,
            "task": parsed.task,
            "tools_hash": parsed.tools_hash,
            "message_count": len(parsed.messages),
            "tool_call_count": len(tool_calls),
            "reasoning_chars": len((message.get("reasoning_content") or "").strip()),
            "warnings": parsed.warnings,
        }
        handle.write(dumps_jsonl(record))
        counters["examples_written"] += 1
        target_counter["examples_written"] += 1


def write_conversation_for_target(
    parsed: ParsedConversation,
    target: str,
    renderer: BaseRenderer,
    handle: Any,
    tokenize_check: bool,
    counters: Counter[str],
    target_counter: Counter[str],
    rejects: list[Reject],
) -> None:
    try:
        hf_messages = renderer.build_hf_messages(parsed.messages, parsed.tools)
        if tokenize_check:
            text, _ = renderer.render_hf_messages_with_spans(hf_messages)
            renderer.tokenize_check(text)
    except Exception as exc:
        counters["render_rejects"] += 1
        target_counter["render_rejects"] += 1
        rejects.append(
            Reject(parsed.source_config, parsed.source_row_idx, parsed.id, "render", str(exc), None, target)
        )
        return

    handle.write(dumps_jsonl({"messages": hf_messages}))
    counters["examples_written"] += 1
    target_counter["examples_written"] += 1
