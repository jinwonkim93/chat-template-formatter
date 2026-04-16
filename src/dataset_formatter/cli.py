from __future__ import annotations

import argparse
from pathlib import Path

from .converter import run_convert
from .validator import run_validate


DEFAULT_QWEN_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_GEMMA_MODEL = "google/gemma-4-E4B-it"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset-formatter",
        description="Convert Hermes Agent Reasoning Traces into Qwen3.5/Gemma4 prompt-completion JSONL.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert = subparsers.add_parser("convert", help="convert Hugging Face dataset rows")
    convert.add_argument("--output-dir", type=Path, required=True)
    convert.add_argument("--configs", nargs="+", default=["kimi", "glm-5.1"])
    convert.add_argument("--targets", nargs="+", default=["qwen3_5", "gemma4"], choices=["qwen3_5", "gemma4"])
    convert.add_argument("--qwen-model-id", default=DEFAULT_QWEN_MODEL)
    convert.add_argument("--gemma-model-id", default=DEFAULT_GEMMA_MODEL)
    convert.add_argument("--split", default="train")
    convert.add_argument("--limit", type=int, default=None, help="maximum source rows per config")
    convert.add_argument("--no-streaming", action="store_true", help="disable datasets streaming")
    convert.add_argument("--tokenize-check", action="store_true", help="tokenize each generated text during conversion")

    validate = subparsers.add_parser("validate", help="validate generated JSONL files")
    validate.add_argument("--output-dir", type=Path, required=True)
    validate.add_argument("--split", default="train")
    validate.add_argument("--tokenize-check", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "convert":
        report = run_convert(
            output_dir=args.output_dir,
            configs=args.configs,
            targets=args.targets,
            qwen_model_id=args.qwen_model_id,
            gemma_model_id=args.gemma_model_id,
            split=args.split,
            limit=args.limit,
            streaming=not args.no_streaming,
            tokenize_check=args.tokenize_check,
            sample_mode="conversation",
        )
        print(
            f"wrote {report['counters'].get('examples_written', 0)} examples; "
            f"rejects={report['reject_count']}"
        )
    elif args.command == "validate":
        report = run_validate(
            output_dir=args.output_dir,
            split=args.split,
            tokenize_check=args.tokenize_check,
        )
        print(
            f"validated {report['counters'].get('records_seen', 0)} records; "
            f"failures={report['failure_count']}"
        )
    else:
        parser.error(f"unknown command {args.command!r}")


if __name__ == "__main__":
    main()
