import math
from pathlib import Path

import pytest

from evidence_forecast._native_pool import (
    NativePoolBackend, NativePoolError, Study,
    _single_study_result, _pool_random_effects,
)
from evidence_forecast.pico_spec import PICO


ROOT = Path(__file__).resolve().parents[1]


def _pico(pid: str) -> PICO:
    return PICO(
        id=pid, title="t", population="p", intervention="i",
        comparator="c", outcome="o", outcome_type="binary",
        decision_threshold=1.0,
    )


def test_single_study_roundtrip():
    s = Study(label="t", effect=0.86, se_log=(math.log(0.99) - math.log(0.74)) / (2 * 1.96), se_diff=None)
    r = _single_study_result(s, scale="HR")
    assert math.isclose(r["point"], 0.86, abs_tol=1e-9)
    assert math.isclose(r["ci_low"], 0.74, abs_tol=0.005)
    assert math.isclose(r["ci_high"], 0.99, abs_tol=0.005)
    assert r["k"] == 1
    assert r["tau2"] == 0.0
    assert r["i2"] == 0.0


def test_two_study_pool_hfpef_sglt2i():
    studies = [
        Study("DELIVER", 0.82, (math.log(0.92) - math.log(0.73)) / (2 * 1.96), None),
        Study("EMPEROR-P", 0.79, (math.log(0.90) - math.log(0.69)) / (2 * 1.96), None),
    ]
    r = _pool_random_effects(studies, scale="HR")
    # Published Vaduganathan 2022 pooled HR ≈ 0.80 (95% CI ~0.73-0.87)
    assert 0.78 <= r["point"] <= 0.83
    assert r["ci_low"] < r["point"] < r["ci_high"]
    assert r["k"] == 2
    assert r["tau2"] >= 0.0
    # With two nearly-consistent studies, I² should be low
    assert r["i2"] < 0.3


def test_backend_loads_studies_yaml_and_pools():
    be = NativePoolBackend(studies_root=ROOT / "configs" / "studies")
    r = be.pool(_pico("sglt2i_hfpef"))
    assert r["k"] == 2
    assert r["scale"] == "HR"
    assert 0.78 <= r["point"] <= 0.83


def test_backend_single_trial_pico():
    be = NativePoolBackend(studies_root=ROOT / "configs" / "studies")
    r = be.pool(_pico("empareg_t2dm"))
    assert r["k"] == 1
    assert math.isclose(r["point"], 0.86, abs_tol=1e-9)


def test_backend_missing_studies_yaml_fails_closed(tmp_path):
    be = NativePoolBackend(studies_root=tmp_path)
    with pytest.raises(NativePoolError) as exc:
        be.pool(_pico("does_not_exist"))
    assert "no study-level data" in str(exc.value).lower()


def test_prediction_interval_uses_t_k_minus_1_at_k2():
    """PI must use t_{k-1} (Handbook v6.5); t_{k-2} is undefined at k=2.

    Heterogeneous two-study pool so tau2 > 0 and the PI is not simply the CI.
    """
    from scipy import stats

    studies = [Study("A", 0.5, 0.10, None), Study("B", 1.2, 0.10, None)]
    r = _pool_random_effects(studies, scale="HR")
    assert r["tau2"] > 0
    half_log = (math.log(r["pi_high"]) - math.log(r["pi_low"])) / 2
    # re-derive se_re from tau2: weights 1/(v+tau2), equal v here
    se_re = math.sqrt((0.10 ** 2 + r["tau2"]) / 2)
    expected = stats.t.ppf(0.975, df=1) * math.sqrt(r["tau2"] + se_re ** 2)
    assert half_log == pytest.approx(expected, rel=1e-9)
