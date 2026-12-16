"""Git operations for fixes (WS-C). All work happens in a separate worktree on the fix branch;
the user's checkout changes only in apply_to_main (after approval) and revert.
Every function shells out to `git` and raises GitError with stderr on failure."""

from __future__ import annotations

from typing import Iterable

from .model import FileEdit


class GitError(RuntimeError):
    pass


def head(repo: str) -> str:
    raise NotImplementedError


def is_clean(repo: str) -> bool:
    raise NotImplementedError


def prepare_worktree(repo: str, branch: str, base: str, path: str) -> str:
    """Create (or reset) `branch` at `base` checked out at `path`; return path."""
    raise NotImplementedError


def apply_edits(worktree: str, edits: Iterable[FileEdit]) -> list[str]:
    """Exact-text replace (old must occur exactly once) or create; returns changed paths.
    Raises GitError (nothing written) if any edit does not apply."""
    raise NotImplementedError


def commit_fix(worktree: str, message: str) -> str:
    """Commit all changes in the worktree; return the sha."""
    raise NotImplementedError


def write_patch(repo: str, base: str, commit: str, out_path: str) -> str:
    raise NotImplementedError


def apply_to_main(repo: str, commit: str) -> str:
    """Bring `commit` onto the repo's checked-out branch (fast-forward or cherry-pick); refuse
    when the checkout is dirty. Returns the new HEAD sha."""
    raise NotImplementedError


def revert(repo: str, commit: str) -> str:
    """`git revert --no-edit commit` on the checked-out branch; returns the new HEAD sha."""
    raise NotImplementedError


def remove_worktree(repo: str, path: str) -> None:
    raise NotImplementedError
