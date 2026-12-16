"""gitops against real git repositories in tmp dirs."""

from __future__ import annotations

import os
import subprocess

import pytest

from mljobwatch.fixflow import gitops
from mljobwatch.fixflow.gitops import GitError
from mljobwatch.fixflow.model import FileEdit


def git(repo, *args):
    cp = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                         "commit.gpgsign=false", "-C", str(repo), *args],
                        capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    return cp.stdout.strip()


def commit_file(repo, rel, text, msg="c"):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    commit_file(r, "configs/train.yaml", "lr: 0.1\nbatch_size: 64\n", "init")
    commit_file(r, "train.py", "print('hi')\n", "code")
    return r


@pytest.fixture
def wt(repo, tmp_path):
    path = gitops.prepare_worktree(str(repo), "mljobwatch/fix-t1", "HEAD", str(tmp_path / "wt"))
    return path


def read(p):
    with open(p) as f:
        return f.read()


def test_head_and_clean(repo):
    assert gitops.head(str(repo)) == git(repo, "rev-parse", "HEAD")
    assert gitops.is_clean(str(repo))
    (repo / "untracked.log").write_text("x")
    assert gitops.is_clean(str(repo))  # untracked files do not count
    (repo / "train.py").write_text("changed\n")
    assert not gitops.is_clean(str(repo))


def test_prepare_worktree_creates_branch(repo, wt):
    assert os.path.isdir(wt)
    assert git(wt, "rev-parse", "--abbrev-ref", "HEAD") == "mljobwatch/fix-t1"
    assert gitops.head(wt) == gitops.head(str(repo))
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"


def test_prepare_worktree_is_idempotent(repo, wt, tmp_path):
    base = gitops.head(str(repo))
    gitops.apply_edits(wt, [FileEdit(path="new.txt", new="x\n")])
    gitops.commit_fix(wt, "fix 1")
    with open(os.path.join(wt, "junk.txt"), "w") as f:
        f.write("junk")
    with open(os.path.join(wt, "train.py"), "w") as f:
        f.write("dirty\n")
    again = gitops.prepare_worktree(str(repo), "mljobwatch/fix-t1", base, wt)
    assert again == wt
    assert gitops.head(wt) == base
    assert not os.path.exists(os.path.join(wt, "new.txt"))
    assert not os.path.exists(os.path.join(wt, "junk.txt"))
    assert read(os.path.join(wt, "train.py")) == "print('hi')\n"
    assert git(repo, "rev-parse", "mljobwatch/fix-t1") == base


def test_prepare_worktree_refuses_foreign_dir_and_main_checkout(repo, tmp_path):
    d = tmp_path / "occupied"
    d.mkdir()
    (d / "file").write_text("x")
    with pytest.raises(GitError):
        gitops.prepare_worktree(str(repo), "b", "HEAD", str(d))
    with pytest.raises(GitError):
        gitops.prepare_worktree(str(repo), "b", "HEAD", str(repo))


def test_create_edit_commit_and_patch(repo, wt, tmp_path):
    base = gitops.head(str(repo))
    changed = gitops.apply_edits(wt, [
        FileEdit(path="configs/train.yaml", old="lr: 0.1", new="lr: 0.01"),
        FileEdit(path="src/new_mod.py", new="X = 1\n"),
        FileEdit(path="src/new_mod.py", old="X = 1", new="X = 2"),  # edit of a created file
    ])
    assert changed == ["configs/train.yaml", os.path.join("src", "new_mod.py")]
    assert read(os.path.join(wt, "configs/train.yaml")) == "lr: 0.01\nbatch_size: 64\n"
    assert read(os.path.join(wt, "src/new_mod.py")) == "X = 2\n"
    sha = gitops.commit_fix(wt, "lower lr")
    assert sha == git(wt, "rev-parse", "HEAD")
    assert git(wt, "log", "-1", "--format=%an <%ae>|%cn <%ce>") == (
        "mljobwatch <mljobwatch@localhost>|mljobwatch <mljobwatch@localhost>")
    assert gitops.head(str(repo)) == base  # main checkout untouched
    assert read(str(repo / "configs/train.yaml")).startswith("lr: 0.1\n")
    out = gitops.write_patch(str(repo), base, sha, str(tmp_path / "out" / "fix.patch"))
    text = read(out)
    assert "-lr: 0.1" in text and "+lr: 0.01" in text and "new_mod.py" in text


def test_commit_with_nothing_to_commit_raises(wt):
    with pytest.raises(GitError, match="nothing to commit"):
        gitops.commit_fix(wt, "empty")


def test_apply_edits_all_or_nothing(wt):
    before = read(os.path.join(wt, "configs/train.yaml"))
    with pytest.raises(GitError):
        gitops.apply_edits(wt, [
            FileEdit(path="configs/train.yaml", old="lr: 0.1", new="lr: 0.5"),
            FileEdit(path="brand_new.py", new="x"),
            FileEdit(path="train.py", old="not there", new="y"),
        ])
    assert read(os.path.join(wt, "configs/train.yaml")) == before
    assert not os.path.exists(os.path.join(wt, "brand_new.py"))


@pytest.mark.parametrize("edit", [
    FileEdit(path="train.py", new="exists already"),  # create on an existing file
    FileEdit(path="missing.py", old="a", new="b"),  # edit of a missing file
    FileEdit(path="train.py", old="", new="b"),  # empty old
])
def test_apply_edits_rejects_bad_edits(wt, edit):
    with pytest.raises(GitError):
        gitops.apply_edits(wt, [edit])


def test_apply_edits_rejects_ambiguous_old(wt):
    with open(os.path.join(wt, "dup.txt"), "w") as f:
        f.write("a\na\n")
    with pytest.raises(GitError, match="2 times"):
        gitops.apply_edits(wt, [FileEdit(path="dup.txt", old="a", new="b")])


@pytest.mark.parametrize("path", ["../outside.txt", "a/../../outside.txt", "/etc/passwd",
                                  ".git/config", "sub/.git/hooks/x", ""])
def test_apply_edits_rejects_path_escapes(wt, path):
    with pytest.raises(GitError):
        gitops.apply_edits(wt, [FileEdit(path=path, new="x")])
    assert not os.path.exists(os.path.join(os.path.dirname(wt), "outside.txt"))


def test_apply_edits_rejects_symlink_escape(wt, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    os.symlink(outside, os.path.join(wt, "link"))
    with pytest.raises(GitError, match="escapes"):
        gitops.apply_edits(wt, [FileEdit(path="link/evil.txt", new="x")])
    assert not (outside / "evil.txt").exists()


def test_apply_to_main_fast_forward(repo, wt):
    gitops.apply_edits(wt, [FileEdit(path="train.py", old="hi", new="fixed")])
    sha = gitops.commit_fix(wt, "fix")
    new_head = gitops.apply_to_main(str(repo), sha)
    assert new_head == sha
    assert read(str(repo / "train.py")) == "print('fixed')\n"
    # applying again is a no-op
    assert gitops.apply_to_main(str(repo), sha) == sha


def test_apply_to_main_cherry_picks_after_main_moved(repo, wt):
    gitops.apply_edits(wt, [FileEdit(path="train.py", old="hi", new="fixed")])
    sha = gitops.commit_fix(wt, "fix")
    moved = commit_file(repo, "README.md", "readme\n", "unrelated work on main")
    new_head = gitops.apply_to_main(str(repo), sha)
    assert new_head != sha
    assert git(repo, "rev-parse", "HEAD~1") == moved
    assert read(str(repo / "train.py")) == "print('fixed')\n"
    assert (repo / "README.md").exists()
    assert "cherry picked from commit" in git(repo, "log", "-1", "--format=%B")


def test_apply_to_main_conflict_aborts(repo, wt):
    gitops.apply_edits(wt, [FileEdit(path="train.py", old="hi", new="fixed")])
    sha = gitops.commit_fix(wt, "fix")
    moved = commit_file(repo, "train.py", "print('other')\n", "conflicting change")
    with pytest.raises(GitError, match="cherry-pick"):
        gitops.apply_to_main(str(repo), sha)
    assert gitops.head(str(repo)) == moved
    assert gitops.is_clean(str(repo))


def test_apply_to_main_refuses_dirty_checkout(repo, wt):
    gitops.apply_edits(wt, [FileEdit(path="train.py", old="hi", new="fixed")])
    sha = gitops.commit_fix(wt, "fix")
    before = gitops.head(str(repo))
    (repo / "configs/train.yaml").write_text("lr: 9\n")
    with pytest.raises(GitError, match="uncommitted"):
        gitops.apply_to_main(str(repo), sha)
    assert gitops.head(str(repo)) == before


def test_revert(repo, wt):
    gitops.apply_edits(wt, [FileEdit(path="train.py", old="hi", new="fixed")])
    sha = gitops.commit_fix(wt, "fix")
    applied = gitops.apply_to_main(str(repo), sha)
    new_head = gitops.revert(str(repo), applied)
    assert git(repo, "rev-parse", "HEAD~1") == applied
    assert new_head == gitops.head(str(repo))
    assert read(str(repo / "train.py")) == "print('hi')\n"
    assert git(repo, "log", "-1", "--format=%an <%ae>") == "mljobwatch <mljobwatch@localhost>"


def test_revert_range(repo, wt):
    base = gitops.head(str(repo))
    gitops.apply_edits(wt, [FileEdit(path="train.py", old="hi", new="one")])
    gitops.commit_fix(wt, "fix 1")
    gitops.apply_edits(wt, [FileEdit(path="new.txt", new="n\n")])
    sha = gitops.commit_fix(wt, "fix 2")
    gitops.apply_to_main(str(repo), sha)
    gitops.revert(str(repo), sha, base=base)
    assert read(str(repo / "train.py")) == "print('hi')\n"
    assert not (repo / "new.txt").exists()


def test_revert_refuses_dirty_checkout(repo):
    (repo / "train.py").write_text("dirty\n")
    with pytest.raises(GitError):
        gitops.revert(str(repo), "HEAD")


def test_unknown_commit_raises(repo):
    with pytest.raises(GitError, match="unknown commit"):
        gitops.apply_to_main(str(repo), "deadbeef" * 5)


def test_remove_worktree(repo, wt):
    with open(os.path.join(wt, "scratch"), "w") as f:
        f.write("x")
    gitops.remove_worktree(str(repo), wt)
    assert not os.path.exists(wt)
    listed = {os.path.realpath(ln[len("worktree "):]) for ln in
              git(repo, "worktree", "list", "--porcelain").splitlines() if ln.startswith("worktree ")}
    assert os.path.realpath(str(repo)) in listed and os.path.realpath(wt) not in listed
    assert git(repo, "rev-parse", "--verify", "mljobwatch/fix-t1")  # branch kept
    gitops.remove_worktree(str(repo), wt)  # second call is a no-op
