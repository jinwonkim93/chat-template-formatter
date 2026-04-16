from __future__ import annotations

import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable

from datasets import load_dataset

from .json_utils import dumps_json, dumps_jsonl
from .models import ParsedConversation, Reject
from .parser import DATASET_ID, parse_row
from .renderers import TargetRenderer, build_renderers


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

    with ExitStack() as stack:
        handles = {
            target: stack.enter_context(path.open("w", encoding="utf-8"))
            for target, path in output_files.items()
        }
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
                    rejects.append(
                        Reject(
                            config,
                            row_idx,
                            row.get("id") if isinstance(row, dict) else None,
                            "parse",
                            str(exc),
                        )
                    )
                    continue

                for target, renderer in renderers.items():
                    write_messages_for_target(
                        parsed=parsed,
                        target=target,
                        renderer=renderer,
                        handle=handles[target],
                        tokenize_check=tokenize_check,
                        counters=counters,
                        target_counter=target_counters[target],
                        rejects=rejects,
                    )

                if counters["source_rows_seen"] % 100 == 0:
                    print(
                        f"processed {counters['source_rows_seen']} source rows; "
                        f"examples={counters['examples_written']} rejects={len(rejects)}",
                        file=sys.stderr,
                    )
    report = {
        "dataset_id": DATASET_ID,
        "split": split,
        "configs": configs,
        "targets": targets,
        "qwen_model_id": qwen_model_id,
        "gemma_model_id": gemma_model_id,
        "streaming": streaming,
        "tokenize_check": tokenize_check,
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


def write_messages_for_target(
    parsed: ParsedConversation,
    target: str,
    renderer: TargetRenderer,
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
