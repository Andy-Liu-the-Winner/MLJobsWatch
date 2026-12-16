from mljobwatch.fixflow import tiers
from mljobwatch.fixflow.model import FileEdit, FixPolicy, Tier
from mljobwatch.types import FailureDomain

CFG = "model:\n  name: gpt\n  layers: 4\ndata:\n  path: /d\nlr: 0.001\nbatch_size: 64\n"


def pol(**kw):
    kw.setdefault("repo_root", "/repo")
    kw.setdefault("config_file", "configs/train.yaml")
    return FixPolicy(**kw)


def test_classify():
    p = pol()
    assert tiers.classify("configs/train.yaml", p) is Tier.CONFIG
    assert tiers.classify("./configs/train.yaml", p) is Tier.CONFIG
    assert tiers.classify("configs/other.yaml", p) is Tier.CODE
    assert tiers.classify("train.py", p) is Tier.CODE
    assert tiers.classify("configs/train.yaml", pol(config_file=None)) is Tier.CODE


def test_classify_edits_is_max():
    p = pol()
    assert tiers.classify_edits([], p) is Tier.INFRA
    assert tiers.classify_edits([FileEdit("configs/train.yaml", "x")], p) is Tier.CONFIG
    assert tiers.classify_edits([FileEdit("configs/train.yaml", "x"), FileEdit("m.py", "y")], p) is Tier.CODE


def test_check_limits_tier_frozen_files_and_paths():
    p = pol(max_tier=Tier.CONFIG, frozen_files=("data/", "eval"))
    assert tiers.check_limits([FileEdit("configs/train.yaml", "a")], p) == []
    r = tiers.check_limits([FileEdit("model.py", "a")], p)
    assert len(r) == 1 and "above fix.max_tier 1" in r[0]
    p2 = pol(frozen_files=("data/", "eval"))
    r = tiers.check_limits([FileEdit("data/loader.py", "a"), FileEdit("eval/x.py", "b"), FileEdit("evaluate.py", "c")], p2)
    assert len(r) == 2 and "data/loader.py: frozen file" in r[0] and "eval/x.py" in r[1]
    r = tiers.check_limits([FileEdit("../etc/passwd", "a"), FileEdit("/abs", "b")], p2)
    assert len(r) == 2 and all("outside the repository" in x for x in r)


def test_check_limits_size():
    r = tiers.check_limits([FileEdit("m.py", "x" * 101)], pol(max_changed_bytes=100))
    assert r and "max_changed_bytes" in r[0]


def test_check_limits_with_current_config_text():
    p = pol(frozen_keys=("model.name",), bounds={"lr": (1e-6, 1e-2)})
    cur = {"configs/train.yaml": CFG}
    ok = [FileEdit("configs/train.yaml", "lr: 0.0005", old="lr: 0.001")]
    assert tiers.check_limits(ok, p, cur) == []
    bad = [FileEdit("configs/train.yaml", "lr: 0.5", old="lr: 0.001")]
    assert "outside bounds" in tiers.check_limits(bad, p, cur)[0]
    frozen = [FileEdit("configs/train.yaml", "name: llama", old="name: gpt")]
    assert "frozen key model.name changed" in tiers.check_limits(frozen, p, cur)[0]
    missing = [FileEdit("configs/train.yaml", "x", old="not there")]
    assert "do not apply" in tiers.check_limits(missing, p, cur)[0]


def test_check_config_frozen_keys_dotted():
    p = pol(frozen_keys=("model.name", "data.path", "absent.key"))
    assert tiers.check_config(p, CFG, CFG.replace("layers: 4", "layers: 8")) == []
    r = tiers.check_config(p, CFG, CFG.replace("/d", "/other"))
    assert r == ["configs/train.yaml: frozen key data.path changed from '/d' to '/other'"]
    r = tiers.check_config(p, CFG, CFG.replace("  name: gpt\n", ""))
    assert "model.name changed from 'gpt' to (absent)" in r[0]


def test_check_config_bounds():
    p = pol(bounds={"lr": (1e-6, 1e-2), "batch_size": (1, None), "model.layers": (None, 6)})
    assert tiers.check_config(p, CFG, CFG) == []
    r = tiers.check_config(p, CFG, CFG.replace("lr: 0.001", "lr: 0.1"))
    assert len(r) == 1 and "lr = 0.1 is outside bounds [1e-06, 0.01]" in r[0]
    assert tiers.check_config(p, CFG, CFG.replace("batch_size: 64", "batch_size: 100000")) == []  # no upper bound
    assert "batch_size = 0" in tiers.check_config(p, CFG, CFG.replace("batch_size: 64", "batch_size: 0"))[0]
    assert "model.layers = 8" in tiers.check_config(p, CFG, CFG.replace("layers: 4", "layers: 8"))[0]
    assert "not a number" in tiers.check_config(p, CFG, CFG.replace("lr: 0.001", "lr: fast"))[0]
    assert tiers.check_config(p, CFG, CFG.replace("lr: 0.001\n", "")) == []  # absent key: nothing to bound


def test_check_config_invalid_yaml():
    r = tiers.check_config(pol(), CFG, "a: [unclosed\n")
    assert r and "not valid YAML" in r[0]


def test_auto_applicable_code_never():
    p = pol()
    assert tiers.auto_applicable(Tier.INFRA, p) and tiers.auto_applicable(Tier.CONFIG, p)
    assert not tiers.auto_applicable(Tier.CODE, p)
    assert not tiers.auto_applicable(Tier.CODE, pol(max_auto_tier=Tier.CODE))  # even if misconfigured
    assert not tiers.auto_applicable(Tier.CONFIG, pol(max_auto_tier=Tier.INFRA))


def test_eligible():
    p = pol()
    assert tiers.eligible("workload", "ValueError", p)
    assert tiers.eligible(FailureDomain.WORKLOAD, None, p)
    assert not tiers.eligible(FailureDomain.INFRASTRUCTURE, "x", p)
    assert not tiers.eligible("unknown", "x", p)
    assert not tiers.eligible("workload", "x", None)
