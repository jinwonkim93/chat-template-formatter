from __future__ import annotations

import ast
import json
from typing import Any

import orjson


def loads_jsonish(value: str) -> Any:
    """Load strict JSON first, then tolerate Python-literal examples."""
    try:
        return orjson.loads(value)
    except Exception:
        pass

    try:
        return json.loads(value)
    except Exception:
        pass

    return ast.literal_eval(value)


def dumps_json(value: Any) -> str:
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS).decode("utf-8")


def dumps_jsonl(value: dict[str, Any]) -> str:
    return orjson.dumps(value).decode("utf-8") + "\n"
