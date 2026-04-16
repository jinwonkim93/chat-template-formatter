from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ParsedConversation:
    id: str
    source_config: str
    source_row_idx: int
    category: str | None
    subcategory: str | None
    task: str | None
    tools: list[dict[str, Any]]
    tools_hash: str
    messages: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Reject:
    source_config: str
    source_row_idx: int
    id: str | None
    stage: str
    error: str
    turn_idx: int | None = None
    target: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_config": self.source_config,
            "source_row_idx": self.source_row_idx,
            "id": self.id,
            "stage": self.stage,
            "error": self.error,
            "turn_idx": self.turn_idx,
            "target": self.target,
        }
