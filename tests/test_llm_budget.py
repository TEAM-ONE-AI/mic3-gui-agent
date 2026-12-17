from pathlib import Path
import pytest

from mic3.scope.llm import BudgetExceededError, CostLedger, compute_cost_usd


def test_cost_ledger_tracks_and_enforces_budget(tmp_path: Path):
    ledger_file = tmp_path / "ledger.jsonl"
    ledger = CostLedger(path=ledger_file, limit_usd=1.00)
    assert ledger.total_spent_usd() == 0.0
    assert ledger.remaining_usd() == 1.00

    ledger.check_budget(0.40)
    ledger.record({"cost_usd": 0.65, "input_tokens": 1000, "output_tokens": 200, "purpose": "test"})
    assert abs(ledger.total_spent_usd() - 0.65) < 1e-6

    # Reload from disk to verify persistence
    ledger2 = CostLedger(path=ledger_file, limit_usd=1.00)
    assert abs(ledger2.remaining_usd() - 0.35) < 1e-6

    with pytest.raises(BudgetExceededError):
        ledger2.check_budget(0.40)


def test_compute_cost_usd_sonnet():
    cost = compute_cost_usd("claude-sonnet-4-6", input_tokens=100_000, output_tokens=10_000)
    assert abs(cost - (0.30 + 0.15)) < 1e-6
