import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scoring  # noqa: E402
import sensitivity  # noqa: E402

DEFAULTS = {"pipe_age": 25, "pressure_mpa": 5.5, "ecp_flag": True, "last_inspection_year": 2021}


def make_segments(n=60, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "segment_id": [f"SEG-{i:04d}" for i in range(n)],
        "dist_to_river_m": rng.uniform(0, 2000, n),
        "dist_to_wetland_m": rng.uniform(0, 1000, n),
        "dist_to_road_m": rng.uniform(0, 600, n),
        "road_crossings": rng.integers(0, 2, n),
        "slope_deg": rng.uniform(0, 15, n),
        "satellite_ndwi": rng.uniform(-0.8, 0.1, n),
        "soil_corrosivity": rng.uniform(0, 1, n),
        "permafrost_prob": rng.uniform(0, 1, n),
        "flow_reaches_river": rng.integers(0, 2, n),
        "flow_dist_m": rng.uniform(0, 6000, n),
        "flow_via_wetland": rng.integers(0, 2, n),
    })


def factors(df, open_only=True):
    FP, FC, _, _ = scoring.prepare_factors(df, DEFAULTS, 2026, open_only)
    return FP, FC


def test_risk_from_factors_matches_compute():
    df = make_segments()
    out, _, _ = scoring.compute(df, DEFAULTS, now_year=2026, open_only=True)
    FP, FC = factors(df)
    fast = scoring.risk_from_factors(FP, FC, scoring.DEFAULT_W_P, scoring.DEFAULT_W_C)
    assert np.allclose(fast.round(1), out["risk"], atol=0.11)


def test_perturb_stays_in_band():
    rng = np.random.default_rng(0)
    w = {"a": 10, "b": 20}
    for _ in range(100):
        p = sensitivity.perturb(w, rng, 0.5)
        assert 5 <= p["a"] <= 15 and 10 <= p["b"] <= 30


def test_zero_spread_is_perfectly_stable():
    df = make_segments()
    FP, FC = factors(df)
    per, summary = sensitivity.monte_carlo(FP, FC, scoring.DEFAULT_W_P, scoring.DEFAULT_W_C, top_n=10,
                                           n_runs=5, spread=0.0)
    assert summary["overlap_median"] == 1.0
    assert summary["spearman_p5"] == pytest.approx(1.0)
    assert set(per.loc[per["rank_base"] <= 10, "in_top_share"]) == {1.0}
    assert (per.loc[per["rank_base"] > 10, "in_top_share"] == 0).all()


def test_monte_carlo_is_reproducible_and_bounded():
    df = make_segments()
    FP, FC = factors(df)
    a, sa = sensitivity.monte_carlo(FP, FC, scoring.DEFAULT_W_P, scoring.DEFAULT_W_C, 10, n_runs=30, seed=3)
    b, sb = sensitivity.monte_carlo(FP, FC, scoring.DEFAULT_W_P, scoring.DEFAULT_W_C, 10, n_runs=30, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert sa == sb
    assert a["in_top_share"].between(0, 1).all()
    assert (a["rank_lo"] <= a["rank_hi"]).all()
    # в каждом сценарии ровно top_n сегментов в топе
    assert a["in_top_share"].sum() * 30 == pytest.approx(10 * 30)


def test_drop_one_detects_single_factor_dependence():
    # Сегмент 0 рискованный только из-за дороги: без фактора «дороги» он должен выпасть из топа.
    df = make_segments(40)
    df["dist_to_road_m"] = 600.0
    df["road_crossings"] = 0
    df.loc[0, ["dist_to_road_m", "road_crossings"]] = [0.0, 1]
    df.loc[0, ["dist_to_river_m", "dist_to_wetland_m", "satellite_ndwi", "flow_reaches_river"]] = [300, 200, -0.3, 1]
    df.loc[0, "flow_dist_m"] = 1000
    df.loc[0, ["slope_deg", "soil_corrosivity", "permafrost_prob"]] = [0, 0, 0]
    FP, FC = factors(df)
    base = scoring.risk_from_factors(FP, FC, scoring.DEFAULT_W_P, scoring.DEFAULT_W_C)
    top_n = int((base > base.iloc[0]).sum()) + 1     # сегмент 0 — последний в топе
    by_factor, falls = sensitivity.drop_one(FP, FC, scoring.DEFAULT_W_P, scoring.DEFAULT_W_C, top_n)
    assert falls.loc[0, "roads"]
    roads = by_factor.set_index("factor").loc["roads"]
    assert roads["kept"] < roads["top_n"] == top_n
    # факторы паспорта в режиме открытых данных не участвуют
    assert not set(by_factor["factor"]) & set(scoring.PASSPORT_KEYS)


def test_analyze_output_shape():
    df = make_segments()
    res = sensitivity.analyze(df, DEFAULTS, now_year=2026, open_only=True, n_runs=20)
    per = res["per_segment"]
    assert res["top_n"] == sensitivity.pool_size(len(df)) == 20
    assert list(per.index) == list(df.index)
    assert set(per["stability"]) <= {"устойчиво", "скорее устойчиво", "зависит от весов"}
    assert (per.loc[per["rank_base"] > res["top_n"], "depends_on"] == "").all()


def test_stability_label_and_pool_size():
    assert sensitivity.stability_label(0.95) == "устойчиво"
    assert sensitivity.stability_label(0.7) == "скорее устойчиво"
    assert sensitivity.stability_label(0.3) == "зависит от весов"
    assert sensitivity.pool_size(50) == 20 and sensitivity.pool_size(589) == 58 and sensitivity.pool_size(5000) == 100


def test_age_plateaus_at_25_years():
    df = pd.DataFrame({"pipe_age": [0, 10, 25, 40, 60]})
    FP, _, _, _ = scoring.build_factors(df, DEFAULTS, 2026)
    assert FP["age"].tolist() == pytest.approx([0, 0.4, 1, 1, 1])


def test_pressure_uses_maop_when_given():
    df = pd.DataFrame({"pressure_mpa": [5.0, 5.0, 5.0], "maop_mpa": [10.0, 5.0, np.nan]})
    FP, _, _, _ = scoring.build_factors(df, DEFAULTS, 2026)
    # 50% загрузки, 100% загрузки, без MAOP — старая шкала давление / 10 МПа
    assert FP["pressure"].tolist() == pytest.approx([0.5, 1.0, 0.5])
