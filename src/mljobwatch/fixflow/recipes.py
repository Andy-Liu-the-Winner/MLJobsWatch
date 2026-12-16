"""Fix recipes (WS-D): fixes that worked before, keyed by fingerprint root, reused without the LLM.

Store: <dir>/recipes.json (atomic writes). A recipe is born `candidate` from a verified ticket;
a person promotes it to `approved` (only approved recipes are looked up); it is `retired`
automatically when uses >= 3 and success rate < 0.5, or by hand. Tier rules still apply to the
result: a tier-2 recipe still needs `fix approve`.

Layout of a recipe directory:

  recipes.json   recipe_id -> recipe (written to a temp file, then os.replace'd into place)
  .lock          held while the store is read-modified-written

A missing recipes.json is an empty book. A recipes.json that is not valid JSON (or not the
expected shape) raises RecipeStoreCorrupt and is never overwritten: a person has to look at it.

Dedupe: a recipe's id is a hash of (fingerprint root, edits), so the same edit set learned twice
for the same root is one recipe. `source_ticket` is the ticket that most recently produced it,
and `source_tickets` lists every ticket that did, oldest first.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from .model import FileEdit, Tier

STATUSES = ("candidate", "approved", "retired")
RETIRE_MIN_USES = 3
RETIRE_BELOW_RATE = 0.5


class RecipeError(ValueError):
    pass


class RecipeStoreCorrupt(RecipeError):
    """recipes.json exists but cannot be read; it is left untouched."""


def _edit_key(e: FileEdit) -> list[Any]:
    # `note` is commentary, not part of what the edit does.
    return [e.path, e.old, e.new]


def recipe_id_for(fingerprint_root: str, edits: list[FileEdit]) -> str:
    blob = json.dumps([fingerprint_root, [_edit_key(e) for e in edits]], sort_keys=True)
    return "r-" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


@dataclass
class Recipe:
    recipe_id: str
    fingerprint_root: str
    edits: list[FileEdit]
    tier: int
    status: str = "candidate"  # candidate | approved | retired
    source_ticket: str = ""  # latest ticket that produced this edit set
    approved_by: str = ""
    uses: int = 0
    successes: int = 0
    created_at: float = 0.0
    source_tickets: list[str] = field(default_factory=list)  # every such ticket, oldest first

    @property
    def success_rate(self) -> float:
        """successes / uses; 0.0 for a recipe never used."""
        return self.successes / self.uses if self.uses else 0.0

    def applies_to(self, current: dict[str, Optional[str]]) -> bool:
        """Every edit applies to `current` (repo-relative path -> text, None = no such file):
        a replacement's `old` occurs exactly once; a create targets a missing file."""
        if not self.edits:
            return False
        for e in self.edits:
            text = current.get(e.path)
            if e.old is None:
                if text is not None:
                    return False
            elif text is None or not e.old or text.count(e.old) != 1:
                return False
        return True

    def to_json(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["edits"] = [e.to_json() for e in self.edits]
        d["source_tickets"] = list(self.source_tickets)
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> "Recipe":
        d = dict(d)
        d["edits"] = [FileEdit.from_json(e) for e in d.get("edits", [])]
        d["source_tickets"] = list(d.get("source_tickets") or ([d["source_ticket"]] if d.get("source_ticket") else []))
        known = {k: v for k, v in d.items() if k in Recipe.__dataclass_fields__}
        return Recipe(**known)


class RecipeBook:
    def __init__(self, directory: str):
        self.root = os.path.abspath(directory)
        os.makedirs(self.root, exist_ok=True)

    # ------------------------------------------------------------ storage

    @property
    def path(self) -> str:
        return os.path.join(self.root, "recipes.json")

    def _read(self) -> dict[str, Recipe]:
        try:
            with open(self.path, encoding="utf-8") as f:
                raw = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            raise RecipeStoreCorrupt(f"cannot read recipe store {self.path}: {e}") from e
        if not isinstance(raw, dict):
            raise RecipeStoreCorrupt(f"recipe store {self.path} is not a JSON object")
        try:
            return {rid: Recipe.from_json(d) for rid, d in raw.items()}
        except (KeyError, TypeError, AttributeError) as e:
            raise RecipeStoreCorrupt(f"recipe store {self.path} has a malformed recipe: {e!r}") from e

    def _write(self, recipes: dict[str, Recipe]) -> None:
        fd, tmp = tempfile.mkstemp(prefix=".recipes.", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({rid: r.to_json() for rid, r in sorted(recipes.items())}, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @contextmanager
    def _locked(self) -> Iterator[dict[str, Recipe]]:
        """Read-modify-write under the lock. Raises before writing if the store is corrupt."""
        with open(os.path.join(self.root, ".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                recipes = self._read()
                yield recipes
                self._write(recipes)
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)

    @staticmethod
    def _get(recipes: dict[str, Recipe], recipe_id: str) -> Recipe:
        r = recipes.get(recipe_id)
        if r is None:
            raise RecipeError(f"no recipe {recipe_id!r}")
        return r

    def get(self, recipe_id: str) -> Optional[Recipe]:
        return self._read().get(recipe_id)

    # ------------------------------------------------------------ lookup

    def lookup(self, fingerprint_root: Optional[str], current: dict[str, Optional[str]]) -> Optional[Recipe]:
        """Best approved recipe for the root whose edits all apply to `current`
        (repo-relative path -> text): every `old` occurs exactly once. None otherwise.

        A create (old=None) applies only when its path is None or missing in `current`.
        Ranking: higher success rate (0.0 when unused), then more uses, then newest."""
        if fingerprint_root is None:
            return None
        hits = [r for r in self._read().values()
                if r.status == "approved" and r.fingerprint_root == fingerprint_root and r.applies_to(current)]
        if not hits:
            return None
        return max(hits, key=lambda r: (r.success_rate, r.uses, r.created_at, r.recipe_id))

    # ------------------------------------------------------------ lifecycle

    def add_from_ticket(self, ticket: Any, now: float) -> Recipe:
        """New candidate from a verified FixTicket (dedupes identical edits for the same root).

        Reads ticket.fingerprint_root, .edits, .tier and .ticket_id. An identical edit set for
        the same root returns the existing recipe (whatever its status) with the ticket appended
        to source_tickets and source_ticket set to it. A tier of None is stored as Tier.CODE
        (the strictest); on dedupe the higher tier of the two is kept."""
        root = getattr(ticket, "fingerprint_root", None)
        if root is None:
            raise ValueError("ticket has no fingerprint root; a recipe needs one to be looked up")
        edits = [e if isinstance(e, FileEdit) else FileEdit.from_json(e) for e in (getattr(ticket, "edits", None) or [])]
        if not edits:
            raise ValueError("ticket has no edits")
        tier_raw = getattr(ticket, "tier", None)
        tier = int(Tier.CODE) if tier_raw is None else int(tier_raw)
        ticket_id = str(getattr(ticket, "ticket_id", "") or "")
        rid = recipe_id_for(root, edits)
        with self._locked() as recipes:
            r = recipes.get(rid)
            if r is None:
                r = Recipe(recipe_id=rid, fingerprint_root=root, edits=edits, tier=tier,
                           source_ticket=ticket_id, created_at=now,
                           source_tickets=[ticket_id] if ticket_id else [])
                recipes[rid] = r
            else:
                r.tier = max(r.tier, tier)
                if ticket_id:
                    r.source_ticket = ticket_id
                    if ticket_id not in r.source_tickets:
                        r.source_tickets.append(ticket_id)
            return r

    def approve(self, recipe_id: str, by: str, *, force: bool = False) -> Recipe:
        """Make a recipe usable by lookup. A retired recipe needs force=True."""
        if not by or not str(by).strip():
            raise RecipeError("approve needs the approver's name")
        with self._locked() as recipes:
            r = self._get(recipes, recipe_id)
            if r.status == "retired" and not force:
                raise RecipeError(f"recipe {recipe_id} is retired; pass force=True to approve it again")
            r.status, r.approved_by = "approved", str(by).strip()
            return r

    def retire(self, recipe_id: str) -> Recipe:
        with self._locked() as recipes:
            r = self._get(recipes, recipe_id)
            r.status = "retired"
            return r

    def record_outcome(self, recipe_id: str, ok: bool) -> Recipe:
        """Count one use; retire when uses >= 3 and success rate < 0.5."""
        with self._locked() as recipes:
            r = self._get(recipes, recipe_id)
            r.uses += 1
            r.successes += int(bool(ok))
            if r.uses >= RETIRE_MIN_USES and r.success_rate < RETIRE_BELOW_RATE:
                r.status = "retired"
            return r

    def list(self, status: Optional[str] = None) -> list[Recipe]:
        """Recipes, oldest first; only those with `status` when given."""
        if status is not None and status not in STATUSES:
            raise RecipeError(f"status must be one of {STATUSES}")
        out = [r for r in self._read().values() if status is None or r.status == status]
        return sorted(out, key=lambda r: (r.created_at, r.recipe_id))
