import numpy as np
import pandas as pd
import pytest

from creditiq.monitoring import interpret, psi, stability_table


def test_identical_samples_have_zero_psi():
    x = np.random.default_rng(0).normal(size=5_000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_matches_hand_calculation():
    # Reference quartiles split 1..8 into four bins of two; current puts 5 of 8 values in the top bin.
    ref = np.arange(1, 9)
    cur = np.array([1, 3, 5, 7, 8, 8, 8, 8])
    expected = np.array([0.25, 0.25, 0.25, 0.25])
    actual = np.array([0.125, 0.125, 0.125, 0.625])
    manual = np.sum((actual - expected) * np.log(actual / expected))
    assert psi(ref, cur, bins=4) == pytest.approx(manual, rel=1e-6)


def test_psi_grows_with_shift_and_is_finite_for_empty_bins():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=10_000)
    small, large = psi(ref, ref + 0.1), psi(ref, ref + 1.0)
    assert 0 < small < large
    assert np.isfinite(psi(ref, np.full(100, 50.0)))


def test_constant_reference_and_bad_input():
    assert psi(np.ones(100), np.ones(50)) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        psi([], [1, 2])
    with pytest.raises(ValueError):
        psi([1, 2], [1, 2], bins=1)


@pytest.mark.parametrize("value,label", [(0.02, "stable"), (0.10, "moderate shift"), (0.3, "significant shift")])
def test_interpretation_bands(value, label):
    assert interpret(value) == label


def test_stability_table_sorted_and_validates_columns():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"a": rng.normal(size=2_000), "b": rng.normal(size=2_000)})
    cur = pd.DataFrame({"a": rng.normal(size=2_000), "b": rng.normal(2, 1, size=2_000)})
    table = stability_table(ref, cur, ["a", "b"])
    assert table["feature"].tolist() == ["b", "a"]
    assert table.loc[0, "status"] == "significant shift"
    with pytest.raises(KeyError):
        stability_table(ref, cur, ["missing"])


def test_stability_script_on_committed_model(tmp_path):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "stability_report.py"
    spec = importlib.util.spec_from_file_location("stability_report", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.main(["--out", str(tmp_path / "stability.json")])
    # A random stratified split should be stable; this is the baseline for future batches.
    assert report["score_status"] == "stable"
    assert (tmp_path / "stability.json").exists()
