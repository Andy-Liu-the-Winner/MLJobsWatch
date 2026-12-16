"""Fix recipes (WS-D): fixes that worked before, keyed by fingerprint root, reused without the LLM.

Store: <dir>/recipes.json (atomic writes). A recipe is born `candidate` from a verified ticket;
a person promotes it to `approved` (only approved recipes are looked up); it is `retired`
automatically when uses >= 3 and success rate < 0.5, or by hand. Tier rules still apply to the
result: a tier-2 recipe still needs `fix approve`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .model import FileEdit


@dataclass
class Recipe:
    recipe_id: str
    fingerprint_root: str
    edits: list[FileEdit]
    tier: int
    status: str = "candidate"  # candidate | approved | retired
    source_ticket: str = ""
    approved_by: str = ""
    uses: int = 0
    successes: int = 0
    created_at: float = 0.0

    def to_json(self) -> dict[str, Any]:
        raise NotImplementedError

    @staticmethod
    def from_json(d: dict[str, Any]) -> "Recipe":
        raise NotImplementedError


class RecipeBook:
    def __init__(self, directory: str):
        raise NotImplementedError

    def lookup(self, fingerprint_root: Optional[str], current: dict[str, Optional[str]]) -> Optional[Recipe]:
        """Best approved recipe for the root whose edits all apply to `current`
        (repo-relative path -> text): every `old` occurs exactly once. None otherwise."""
        raise NotImplementedError

    def add_from_ticket(self, ticket: Any, now: float) -> Recipe:
        """New candidate from a verified FixTicket (dedupes identical edits for the same root)."""
        raise NotImplementedError

    def approve(self, recipe_id: str, by: str) -> Recipe:
        raise NotImplementedError

    def retire(self, recipe_id: str) -> Recipe:
        raise NotImplementedError

    def record_outcome(self, recipe_id: str, ok: bool) -> Recipe:
        raise NotImplementedError

    def list(self, status: Optional[str] = None) -> list[Recipe]:
        raise NotImplementedError
