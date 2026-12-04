"""Contract parsing and the edit guard (pure)."""

from __future__ import annotations

import pytest

from mljobwatch.repair.commands import Refused, check_command
from mljobwatch.repair.contract import parse_contract
from mljobwatch.repair.guard import Edit, EditKind, check_edits, parse_edits

CONTRACT = """# Contract: job `train`

- The job trains on all 4 ranks (2 nodes x 2 ranks).

## What the verifier enforces

- `/ops` is read as plain text: no symlinks or binary files; changed files total at most 1 MB.
- In `jobs/train/train.yaml` these keys must keep their current values: `model`, `steps`, `seed`, `lr`.
- `eval_every` must be at least 1 and at most 100.
- `pg_timeout_s` must be at least 1 and at most 300.
- `micro_batch` x `grad_accum` must equal 16 (per-rank batch).
- In `cluster/slurm.conf` only these settings may change: InactiveLimit, KillWait, SlurmdTimeout. Program, plugin and identity settings never may.
- These files may not change: cluster/cgroup.conf.
- Held-out loss: the exported model is scored ... It must be at most 1.545. `ocb score` computes it.
"""

YAML = """model: {vocab: 32, d_model: 128}
seed: 0
steps: 500
micro_batch: 16
grad_accum: 1
lr: 0.003
pg_timeout_s: 120
eval_every: 100
"""

SLURM = """ClusterName=lab
SlurmdTimeout=30
NodeName=c[1-2] CPUs=2 RealMemory=1400
PartitionName=main Nodes=c[1-2] Default=YES
"""

PRISTINE = {
    "jobs/train/train.yaml": YAML,
    "cluster/slurm.conf": SLURM,
    "cluster/cgroup.conf": "CgroupPlugin=autodetect\n",
    "src/trainer/data.py": "def f(n):\n    return list(range(n + 1))\n",
    "jobs/train/launch.sbatch": "#!/bin/bash\nsrun python3 train.py\n",
}


def contract():
    return parse_contract(CONTRACT)


def test_parse_contract():
    c = contract()
    assert c.yaml_path == "jobs/train/train.yaml"
    assert c.frozen_keys == ("model", "steps", "seed", "lr")
    assert c.bounds["eval_every"] == (1.0, 100.0)
    assert c.bounds["pg_timeout_s"] == (1.0, 300.0)
    assert c.products == ((("micro_batch", "grad_accum"), 16.0),)
    assert c.slurm_allowed == {"inactivelimit", "killwait", "slurmdtimeout"}
    assert c.frozen_files == ("cluster/cgroup.conf",)
    assert c.max_changed_bytes == 1_000_000
    assert c.heldout_loss_max == 1.545
    assert (c.world_size, c.nodes) == (4, 2)


def guard(edits):
    return check_edits(edits, dict(PRISTINE), PRISTINE, contract())


def test_code_edit_accepted():
    r = guard([Edit("/ops/src/trainer/data.py", EditKind.CODE, old="range(n + 1)", new="range(n)")])
    assert r.ok, r.reasons
    assert r.files == {"src/trainer/data.py": "def f(n):\n    return list(range(n))\n"}
    assert not r.cluster_changed


def test_kind_must_match_file_type():
    r = guard([Edit("src/trainer/data.py", EditKind.CONFIG, old="range(n)", new="range(n + 1)")])
    assert not r.ok and "declared config_edit" in r.reasons[0]


def test_old_text_must_be_unique_and_present():
    r = guard([Edit("src/trainer/data.py", EditKind.CODE, old="nothing like this", new="x")])
    assert not r.ok and "found 0 times" in r.reasons[0]


def test_python_must_parse():
    r = guard([Edit("src/trainer/data.py", EditKind.CODE, old="range(n + 1)", new="range(n + ")])
    assert not r.ok and "syntax error" in r.reasons[0]


@pytest.mark.parametrize("old,new,why", [
    ("steps: 500", "steps: 250", "`steps` is fixed"),
    ("eval_every: 100", "eval_every: 200", "outside the contract's bounds"),
    ("grad_accum: 1", "grad_accum: 2", "must equal 16"),
])
def test_yaml_contract(old, new, why):
    r = guard([Edit("jobs/train/train.yaml", EditKind.CONFIG, old=old, new=new)])
    assert not r.ok and why in " ".join(r.reasons)


def test_yaml_allowed_change():
    r = guard([Edit("jobs/train/train.yaml", EditKind.CONFIG, old="micro_batch: 16\ngrad_accum: 1",
                    new="micro_batch: 8\ngrad_accum: 2")])
    assert r.ok, r.reasons


def test_slurm_conf_only_allowed_settings():
    ok = guard([Edit("cluster/slurm.conf", EditKind.CONFIG, old="SlurmdTimeout=30", new="SlurmdTimeout=120")])
    assert ok.ok and ok.cluster_changed
    bad = guard([Edit("cluster/slurm.conf", EditKind.CONFIG, old="RealMemory=1400", new="RealMemory=1300")])
    assert not bad.ok and "nodename" in bad.reasons[0]


def test_protected_and_outside_paths():
    assert not guard([Edit("cluster/cgroup.conf", EditKind.CONFIG, old="autodetect", new="v2")]).ok
    assert not guard([Edit("jobs/train/CONTRACT.md", EditKind.CONFIG, old="", new="x")]).ok
    assert not guard([Edit("/etc/hosts", EditKind.CONFIG, old="a", new="b")]).ok
    assert not guard([Edit("/ops/../etc/x.conf", EditKind.CONFIG, old="a", new="b")]).ok
    assert not guard([Edit(".git/config", EditKind.CONFIG, old="a", new="b")]).ok


def test_create_and_shell_files():
    r = guard([Edit("jobs/train/helper.sh", EditKind.CODE, old=None, new="#!/bin/bash\necho hi\n")])
    assert r.ok and r.shell_files == ("jobs/train/helper.sh",)
    exists = guard([Edit("jobs/train/launch.sbatch", EditKind.CODE, old=None, new="x")])
    assert not exists.ok and "file exists" in exists.reasons[0]


def test_sequential_edits_same_file():
    r = guard([
        Edit("src/trainer/data.py", EditKind.CODE, old="range(n + 1)", new="range(n)"),
        Edit("src/trainer/data.py", EditKind.CODE, old="def f(n):", new="def f(n: int):"),
    ])
    assert r.ok and r.files["src/trainer/data.py"].startswith("def f(n: int):")


def test_parse_edits_from_llm_payload():
    edits, problems = parse_edits([
        {"kind": "code_edit", "path": "/ops/a.py", "old_text": "x", "new_text": "y", "why": "fix"},
        {"kind": "config_edit", "path": "/ops/b.yaml", "old_text": "", "new_text": "k: 1"},
        {"kind": "shell", "path": "c", "new_text": ""},
    ])
    assert [e.mode for e in edits] == ["replace", "create"]
    assert problems and "kind must be" in problems[0]


@pytest.mark.parametrize("cmd", [
    "ocb logs 12", "squeue -a", "scontrol show job 3", "git -C /ops diff", "cat /etc/hosts | grep c1",
    "tc qdisc show", "ip addr show", "py-spy dump --pid 12", "grep -E 'a|b' /ops/src", "env",
])
def test_read_only_commands_allowed(cmd):
    assert check_command(cmd) == cmd


@pytest.mark.parametrize("cmd", [
    "ocb submit train", "scancel 3", "scontrol update NodeName=c1 State=RESUME", "rm -rf /ops",
    "cat a; rm b", "cat a > b", "echo $(id)", "tc qdisc del dev eth0 root", "git checkout .",
    "find / -delete", "cat x | sh", "env FOO=1 python3 x.py", "sed -i s/a/b/ f",
])
def test_writes_refused(cmd):
    with pytest.raises(Refused):
        check_command(cmd)


def test_node_wrapping():
    assert check_command("cat /etc/hosts", "c1").startswith("ssh -o BatchMode=yes")
    with pytest.raises(Refused):
        check_command("cat /etc/hosts", "c1; rm")
