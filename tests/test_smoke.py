from pathlib import Path

import pytest

from mic3.data import resolve_data_dir
from mic3.evals.run import run_smoke_eval
from mic3.safety import DoseBudget, SafetyBounds, SafetyViolation


def test_safety_budget_blocks_over_dose_and_out_of_bounds():
    bounds = SafetyBounds(
        max_dose_per_step=10.0,
        total_dose_budget=15.0,
        param_limits={"defocus_nm": (-200.0, 200.0)},
    )
    budget = DoseBudget(bounds=bounds)
    assert budget.request_acquisition(8.0, {"defocus_nm": 25.0}) == 7.0

    with pytest.raises(SafetyViolation, match="outside safe bounds"):
        budget.request_acquisition(5.0, {"defocus_nm": 500.0})

    with pytest.raises(SafetyViolation, match="remaining budget"):
        budget.request_acquisition(8.0)


def test_resolve_data_dir_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MIC3_DATA_DIR", str(tmp_path))
    assert resolve_data_dir() == tmp_path.resolve()


def test_smoke_eval_deterministic():
    a = run_smoke_eval(seed=7, n_tasks=6)
    b = run_smoke_eval(seed=7, n_tasks=6)
    assert a == b
    assert a["unit"] == "nm"
