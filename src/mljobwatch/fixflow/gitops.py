"""Git operations for fixes (WS-C). All work happens in a separate worktree on the fix branch;
the user's checkout changes only in apply_to_main (after approval) and revert.
Every function shells out to `git` and raises GitError with stderr on failure."""

from __future__ import annotations

import os
import subprocess
from typing import Iterable, Optional

from .model import FileEdit


class GitError(RuntimeError):
    pass


# Fixed identity so commits work on machines with no git config (and are easy to audit).
IDENTITY_NAME = "mljobwatch"
IDENTITY_EMAIL = "mljobwatch@localhost"
_IDENTITY_ARGS = ["-c", f"user.name={IDENTITY_NAME}", "-c", f"user.email={IDENTITY_EMAIL}",
                  "-c", "commit.gpgsign=false"]
_IDENTITY_ENV = {
    "GIT_AUTHOR_NAME": IDENTITY_NAME, "GIT_AUTHOR_EMAIL": IDENTITY_EMAIL,
    "GIT_COMMITTER_NAME": IDENTITY_NAME, "GIT_COMMITTER_EMAIL": IDENTITY_EMAIL,
}
_TIMEOUT_S = 120.0


def _git(repo: str, *args: str, identity: bool = False, check: bool = True,
         timeout: float = _TIMEOUT_S) -> subprocess.CompletedProcess:
    argv = ["git", *(_IDENTITY_ARGS if identity else []), "-C", repo, *args]
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    if identity:
        env.update(_IDENTITY_ENV)
    try:
        cp = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GitError(f"git {' '.join(args)}: {e}") from e
    if check and cp.returncode != 0:
        msg = (cp.stderr or cp.stdout or "").strip()
        raise GitError(f"git {' '.join(args)} failed (exit {cp.returncode}): {msg}")
    return cp


def _rev(repo: str, ref: str) -> str:
    cp = _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False)
    if cp.returncode != 0 or not cp.stdout.strip():
        raise GitError(f"unknown commit {ref!r} in {repo}: {cp.stderr.strip()}")
    return cp.stdout.strip()


def head(repo: str) -> str:
    return _rev(repo, "HEAD")


def is_clean(repo: str) -> bool:
    """True when no tracked file differs from HEAD (staged or not). Untracked files (run
    outputs, logs) do not count; git itself refuses a merge that would overwrite one."""
    out = _git(repo, "status", "--porcelain", "--untracked-files=no").stdout
    return not out.strip()


def _is_ancestor(repo: str, a: str, b: str) -> bool:
    cp = _git(repo, "merge-base", "--is-ancestor", a, b, check=False)
    if cp.returncode not in (0, 1):
        raise GitError(f"git merge-base --is-ancestor {a} {b}: {cp.stderr.strip()}")
    return cp.returncode == 0


def _worktrees(repo: str) -> set[str]:
    out = _git(repo, "worktree", "list", "--porcelain").stdout
    return {os.path.realpath(ln[len("worktree "):]) for ln in out.splitlines()
            if ln.startswith("worktree ")}


def prepare_worktree(repo: str, branch: str, base: str, path: str) -> str:
    """Create (or reset) `branch` at `base` checked out at `path`; return path.

    Safe to call again: when `path` is already a worktree of `repo`, the branch is reset to
    `base` there and untracked/ignored files are removed. A non-empty directory that is not a
    worktree is refused."""
    path = os.path.abspath(path)
    base_sha = _rev(repo, base)
    _git(repo, "worktree", "prune")
    top = _git(repo, "rev-parse", "--show-toplevel").stdout.strip()
    if os.path.realpath(path) == os.path.realpath(top):
        raise GitError(f"refusing to use the main checkout {top} as a fix worktree")
    if os.path.realpath(path) in _worktrees(repo):
        _git(path, "checkout", "-f", "-B", branch, base_sha)
        _git(path, "reset", "--hard", base_sha)
        _git(path, "clean", "-fdx")
        return path
    if os.path.exists(path) and (not os.path.isdir(path) or os.listdir(path)):
        raise GitError(f"{path} exists and is not a worktree of {repo}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _git(repo, "worktree", "add", "-B", branch, path, base_sha)
    return path


def _safe_target(root: str, rel: str) -> str:
    """Absolute path for repo-relative `rel`, refusing anything outside the worktree or in .git."""
    if not rel or os.path.isabs(rel) or "\0" in rel:
        raise GitError(f"edit path must be repo-relative: {rel!r}")
    norm = os.path.normpath(rel)
    parts = norm.split(os.sep)
    if norm == "." or parts[0] == ".." or ".git" in parts:
        raise GitError(f"edit path escapes the worktree: {rel!r}")
    full = os.path.join(root, norm)
    real_root = os.path.realpath(root)
    real = os.path.realpath(full)  # resolves symlinks in existing components
    if os.path.commonpath([real_root, real]) != real_root:
        raise GitError(f"edit path escapes the worktree: {rel!r}")
    return full


def apply_edits(worktree: str, edits: Iterable[FileEdit]) -> list[str]:
    """Exact-text replace (old must occur exactly once) or create; returns changed paths.
    Raises GitError (nothing written) if any edit does not apply.

    All edits are first applied to an in-memory copy (so several edits to one file, or a
    create followed by an edit, work in order); files are written only when every edit applies."""
    root = os.path.abspath(worktree)
    pending: dict[str, str] = {}  # full path -> new content
    order: list[tuple[str, str]] = []  # (repo-relative path, full path) in first-touch order
    for i, e in enumerate(edits):
        full = _safe_target(root, e.path)
        exists = full in pending or os.path.exists(full)
        if e.old is None:
            if exists:
                raise GitError(f"edit {i} ({e.path}): create target already exists")
            content = e.new
        else:
            if not e.old:
                raise GitError(f"edit {i} ({e.path}): empty `old`")
            if full in pending:
                cur = pending[full]
            elif os.path.isfile(full):
                try:
                    with open(full, encoding="utf-8", newline="") as f:
                        cur = f.read()
                except (OSError, UnicodeDecodeError) as err:
                    raise GitError(f"edit {i} ({e.path}): cannot read: {err}") from err
            else:
                raise GitError(f"edit {i} ({e.path}): file does not exist")
            n = cur.count(e.old)
            if n != 1:
                raise GitError(f"edit {i} ({e.path}): `old` occurs {n} times (need exactly 1)")
            content = cur.replace(e.old, e.new, 1)
        if full not in pending:
            order.append((os.path.normpath(e.path), full))
        pending[full] = content
    for _rel, full in order:
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(pending[full])
    return [rel for rel, _full in order]


def commit_fix(worktree: str, message: str) -> str:
    """Commit all changes in the worktree; return the sha. Raises GitError when there is
    nothing to commit."""
    _git(worktree, "add", "-A")
    cp = _git(worktree, "diff", "--cached", "--quiet", check=False)
    if cp.returncode == 0:
        raise GitError(f"nothing to commit in {worktree}")
    if cp.returncode != 1:
        raise GitError(f"git diff --cached failed: {cp.stderr.strip()}")
    _git(worktree, "commit", "-q", "-m", message, identity=True)
    return head(worktree)


def write_patch(repo: str, base: str, commit: str, out_path: str) -> str:
    """`git format-patch` of base..commit into out_path (applies with `git am`); returns
    out_path. Raises GitError when the range is empty."""
    out = _git(repo, "format-patch", "--stdout", f"{_rev(repo, base)}..{_rev(repo, commit)}").stdout
    if not out.strip():
        raise GitError(f"no commits in {base}..{commit}")
    d = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(d, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out)
    return out_path


def apply_to_main(repo: str, commit: str) -> str:
    """Bring `commit` onto the repo's checked-out branch (fast-forward or cherry-pick); refuse
    when the checkout is dirty. Returns the new HEAD sha.

    Fast-forward when HEAD is an ancestor of `commit`; otherwise cherry-pick every commit in
    merge-base(HEAD, commit)..commit (a conflict aborts the cherry-pick and raises). When
    `commit` is already contained in HEAD nothing changes and HEAD is returned."""
    sha = _rev(repo, commit)
    if not is_clean(repo):
        raise GitError(f"refusing to apply {sha[:12]}: {repo} has uncommitted changes")
    cur = head(repo)
    if _is_ancestor(repo, sha, cur):
        return cur
    if _is_ancestor(repo, cur, sha):
        _git(repo, "merge", "--ff-only", "-q", sha, identity=True)
        return head(repo)
    mb = _git(repo, "merge-base", cur, sha).stdout.strip()
    cp = _git(repo, "cherry-pick", "-x", f"{mb}..{sha}", identity=True, check=False)
    if cp.returncode != 0:
        _git(repo, "cherry-pick", "--abort", check=False)
        raise GitError(f"cherry-pick of {sha[:12]} failed: {(cp.stderr or cp.stdout).strip()}")
    return head(repo)


def revert(repo: str, commit: str, *, base: Optional[str] = None) -> str:
    """`git revert --no-edit commit` on the checked-out branch; returns the new HEAD sha.

    With `base`, reverts every commit in base..commit (newest first), for a fix that was
    applied as several commits. Refuses a dirty checkout; a conflict aborts and raises."""
    if not is_clean(repo):
        raise GitError(f"refusing to revert {commit}: {repo} has uncommitted changes")
    target = _rev(repo, commit)
    if base is not None:
        target = f"{_rev(repo, base)}..{target}"
    cp = _git(repo, "revert", "--no-edit", target, identity=True, check=False)
    if cp.returncode != 0:
        _git(repo, "revert", "--abort", check=False)
        raise GitError(f"revert of {target} failed: {(cp.stderr or cp.stdout).strip()}")
    return head(repo)


def remove_worktree(repo: str, path: str) -> None:
    """Remove the worktree at `path` (even with local changes) and prune stale entries. The
    branch is kept. A path that is no longer a worktree is not an error."""
    path = os.path.abspath(path)
    if os.path.realpath(path) in _worktrees(repo):
        _git(repo, "worktree", "remove", "--force", path)
    _git(repo, "worktree", "prune")
