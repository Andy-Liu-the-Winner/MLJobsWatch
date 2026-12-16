import pytest

from mljobwatch.fixflow.budget import BudgetTracker
from mljobwatch.fixflow.model import FixTicket, IncidentBudget

LIM = IncidentBudget(gpu_hours=2.0, llm_tokens=1_000_000, rounds=3, wall_s=3600.0)
T0 = 1000.0


def test_fresh_tracker_not_exceeded():
    b = BudgetTracker(LIM, T0)
    assert b.exceeded(T0) is None
    assert b.to_cost(T0) == {"gpu_hours": 0.0, "llm_tokens": 0, "rounds": 0, "usd": 0.0, "wall_s": 0.0}


def test_charge_accumulates():
    b = BudgetTracker(LIM, T0)
    b.charge(gpu_hours=0.5, llm_tokens=100, usd=0.01)
    b.charge(gpu_hours=0.25, llm_tokens=50, rounds=1, usd=0.02)
    c = b.to_cost(T0 + 30)
    assert c["gpu_hours"] == pytest.approx(0.75)
    assert c["llm_tokens"] == 150
    assert c["rounds"] == 1
    assert c["usd"] == pytest.approx(0.03)
    assert c["wall_s"] == pytest.approx(30.0)
    assert set(c) == {"gpu_hours", "llm_tokens", "rounds", "usd", "wall_s"}


def test_negative_charge_rejected():
    with pytest.raises(ValueError):
        BudgetTracker(LIM, T0).charge(rounds=-1)


def test_exceeded_each_limit_at_equality():
    b = BudgetTracker(LIM, T0)
    b.charge(gpu_hours=2.0)
    assert b.exceeded(T0) == "GPU-hours 2.00 >= 2.00"
    b = BudgetTracker(LIM, T0)
    b.charge(llm_tokens=1_000_000)
    assert b.exceeded(T0) == "LLM tokens 1,000,000 >= 1,000,000"
    b = BudgetTracker(LIM, T0)
    b.charge(rounds=3)
    assert b.exceeded(T0) == "rounds 3 >= 3"
    b = BudgetTracker(LIM, T0)
    assert b.exceeded(T0 + 3599.9) is None
    assert b.exceeded(T0 + 3600) == "wall time 3600s >= 3600s"


def test_just_below_limits_not_exceeded():
    b = BudgetTracker(LIM, T0)
    b.charge(gpu_hours=1.99, llm_tokens=999_999, rounds=2)
    assert b.exceeded(T0 + 3599) is None


def test_exceeded_order():
    b = BudgetTracker(LIM, T0)
    b.charge(gpu_hours=2.1, llm_tokens=2_000_000, rounds=5)
    assert b.exceeded(T0 + 9999) == "GPU-hours 2.10 >= 2.00"
    b = BudgetTracker(LIM, T0)
    b.charge(llm_tokens=2_000_000, rounds=5)
    assert b.exceeded(T0 + 9999).startswith("LLM tokens")
    b = BudgetTracker(LIM, T0)
    b.charge(rounds=5)
    assert b.exceeded(T0 + 9999).startswith("rounds")


def test_remaining_floors_at_zero():
    b = BudgetTracker(LIM, T0)
    b.charge(gpu_hours=0.5, llm_tokens=400_000, rounds=1)
    r = b.remaining(T0 + 600)
    assert r == {"gpu_hours": pytest.approx(1.5), "llm_tokens": 600_000, "rounds": 2,
                 "wall_s": pytest.approx(3000.0)}
    b.charge(gpu_hours=5, llm_tokens=5_000_000, rounds=10)
    assert b.remaining(T0 + 99_999) == {"gpu_hours": 0.0, "llm_tokens": 0, "rounds": 0, "wall_s": 0.0}


def test_resume_from_ticket_cost():
    b = BudgetTracker(LIM, T0)
    b.charge(gpu_hours=1.0, llm_tokens=300_000, rounds=2, usd=0.5)
    t = FixTicket(ticket_id="r-1-abc", run_id="r", attempt=1, fingerprint_root="x", created_at=T0)
    t.cost = b.to_cost(T0 + 100)
    t2 = FixTicket.from_json(t.to_json())

    b2 = BudgetTracker(LIM, T0, spent=t2.cost)
    # wall time still counts from started_at, not from the stored wall_s
    assert b2.to_cost(T0 + 500) == {"gpu_hours": 1.0, "llm_tokens": 300_000, "rounds": 2, "usd": 0.5,
                                    "wall_s": 500.0}
    b2.charge(rounds=1)
    assert b2.exceeded(T0 + 500) == "rounds 3 >= 3"


def test_wall_before_start_is_zero():
    b = BudgetTracker(LIM, T0)
    assert b.to_cost(T0 - 10)["wall_s"] == 0.0
    assert b.remaining(T0 - 10)["wall_s"] == 3600.0


def test_repair_limits():
    b = BudgetTracker(LIM, T0)
    b.charge(llm_tokens=250_000, rounds=1)
    lim = b.repair_limits(T0 + 1000)
    assert lim == {"max_rounds": 2, "max_input_tokens": 750_000, "budget_s": pytest.approx(2540.0)}
    assert isinstance(lim["max_rounds"], int) and isinstance(lim["max_input_tokens"], int)
    assert isinstance(lim["budget_s"], float)


def test_repair_limits_floor_at_zero():
    b = BudgetTracker(LIM, T0)
    b.charge(llm_tokens=9_000_000, rounds=9)
    assert b.repair_limits(T0 + 3570) == {"max_rounds": 0, "max_input_tokens": 0, "budget_s": 0.0}
    assert BudgetTracker(LIM, T0).repair_limits(T0 + 99_999)["budget_s"] == 0.0


def test_repair_limits_fit_repair_config():
    from mljobwatch.repair.loop import RepairConfig

    cfg = RepairConfig(**BudgetTracker(LIM, T0).repair_limits(T0))
    assert cfg.max_rounds == 3 and cfg.max_input_tokens == 1_000_000 and cfg.budget_s == 3540.0
