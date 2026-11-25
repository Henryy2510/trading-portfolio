"""Strict Point-in-Time (PIT) anti-leakage, lag boundary, and end-to-end tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.pit_builder import (
    align_macro_pit,
    build_pit_panel,
    build_pit_panel_from_files,
    compute_available_dates,
)
from src.data.schemas import (
    ReleaseLagsConfig,
    load_experiment_config,
    load_release_lags_config,
    normalize_pandas_freq,
)
from src.data.synthetic import (
    generate_synthetic_dataset,
    write_synthetic_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE_LAGS_PATH = REPO_ROOT / "configs" / "release_lags.yaml"
EXPERIMENT_CONFIG_PATH = REPO_ROOT / "configs" / "experiment.yaml"


def test_configs_and_schemas_valid() -> None:
    release_lags = load_release_lags_config(RELEASE_LAGS_PATH)
    exp_cfg = load_experiment_config(EXPERIMENT_CONFIG_PATH)

    assert len(release_lags.series) == 18
    vn_series = [s for s in release_lags.series.values() if s.region == "VN"]
    global_series = [s for s in release_lags.series.values() if s.region == "GLOBAL"]
    assert len(vn_series) == 12
    assert len(global_series) == 6

    transforms = {s.transform for s in release_lags.series.values()}
    assert transforms == {"yoy", "mom", "diff", "log_diff", "level"}

    assert exp_cfg.seed == 42
    assert exp_cfg.walk_forward.min_train_months == 60
    assert exp_cfg.walk_forward.rolling_window == 60
    assert exp_cfg.walk_forward.rebalance_freq == "M"
    assert exp_cfg.feature_selection.top_k_features == 10
    assert exp_cfg.portfolio.tc_bps == 25
    assert exp_cfg.portfolio.long_only is True
    assert len(exp_cfg.data.sectors) == 8

    assert normalize_pandas_freq("M") == "ME"
    assert normalize_pandas_freq("Q") == "QE"


def test_rejects_available_date_before_period_end() -> None:
    release_lags = load_release_lags_config(RELEASE_LAGS_PATH)
    cpi_spec = release_lags.series["vn_cpi"]

    bad_raw = pd.DataFrame(
        {
            "reference_period": ["2020-03-01"],
            "available_date": ["2020-03-15"],  # Strictly before 2020-03-31 period_end
            "value": [105.0],
        }
    )
    with pytest.raises(ValueError, match="available_date < period_end"):
        compute_available_dates(bad_raw, cpi_spec)


def test_exact_lag_boundaries() -> None:
    release_lags = load_release_lags_config(RELEASE_LAGS_PATH)
    rebalance_dates = pd.DatetimeIndex(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"])

    def _subset_cfg(ids: list[str]) -> ReleaseLagsConfig:
        return ReleaseLagsConfig(series={k: release_lags.series[k] for k in ids})

    # 1. vn_cpi: 6 calendar days -> March (2020-03-31) available 2020-04-06
    cpi_raw = {
        "vn_cpi": pd.DataFrame(
            {
                "reference_period": ["2020-02-15", "2020-03-15"],
                "value": [101.0, 102.0],
            }
        )
    }
    cpi_pit = align_macro_pit(cpi_raw, rebalance_dates, _subset_cfg(["vn_cpi"]))
    assert cpi_pit.loc[cpi_pit["rebalance_date"] == "2020-03-31", "vn_cpi"].item() == 101.0
    assert cpi_pit.loc[cpi_pit["rebalance_date"] == "2020-04-30", "vn_cpi"].item() == 102.0

    # 2. vn_pmi & us_dxy: 1 business day -> 2020-03-31 available 2020-04-01
    pmi_dxy_raw = {
        "vn_pmi": pd.DataFrame(
            {
                "reference_period": ["2020-02-28", "2020-03-31"],
                "value": [49.0, 41.9],
            }
        ),
        "us_dxy": pd.DataFrame(
            {
                "reference_period": ["2020-03-30", "2020-03-31", "2020-04-29"],
                "value": [99.1, 99.5, 100.2],
            }
        ),
    }
    pmi_dxy_pit = align_macro_pit(pmi_dxy_raw, rebalance_dates, _subset_cfg(["vn_pmi", "us_dxy"]))
    assert pmi_dxy_pit.loc[pmi_dxy_pit["rebalance_date"] == "2020-03-31", "vn_pmi"].item() == 49.0
    assert pmi_dxy_pit.loc[pmi_dxy_pit["rebalance_date"] == "2020-04-30", "vn_pmi"].item() == 41.9
    assert pmi_dxy_pit.loc[pmi_dxy_pit["rebalance_date"] == "2020-03-31", "us_dxy"].item() == 99.1
    assert pmi_dxy_pit.loc[pmi_dxy_pit["rebalance_date"] == "2020-04-30", "us_dxy"].item() == 100.2

    # 3. vn_usd_vnd & vn_policy_rate: 0 business days -> 2020-03-31 visible at 2020-03-31, 2020-04-01 invisible
    fx_pol_raw = {
        "vn_usd_vnd": pd.DataFrame(
            {
                "reference_period": ["2020-03-31", "2020-04-01"],
                "value": [23635.0, 23700.0],
            }
        ),
        "vn_policy_rate": pd.DataFrame(
            {
                "reference_period": ["2020-03-31", "2020-04-01"],
                "value": [5.0, 4.5],
            }
        ),
    }
    fx_pol_pit = align_macro_pit(
        fx_pol_raw, rebalance_dates, _subset_cfg(["vn_usd_vnd", "vn_policy_rate"])
    )
    assert fx_pol_pit.loc[fx_pol_pit["rebalance_date"] == "2020-03-31", "vn_usd_vnd"].item() == 23635.0
    assert fx_pol_pit.loc[fx_pol_pit["rebalance_date"] == "2020-03-31", "vn_policy_rate"].item() == 5.0
    assert fx_pol_pit.loc[fx_pol_pit["rebalance_date"] == "2020-04-30", "vn_usd_vnd"].item() == 23700.0

    # 4. vn_m2: 45 calendar days -> Jan 2020 (2020-01-31) available 2020-03-16
    m2_raw = {
        "vn_m2": pd.DataFrame(
            {
                "reference_period": ["2019-11-30", "2020-01-31"],
                "value": [10000.0, 10500.0],
            }
        )
    }
    m2_pit = align_macro_pit(m2_raw, rebalance_dates, _subset_cfg(["vn_m2"]))
    assert m2_pit.loc[m2_pit["rebalance_date"] == "2020-01-31", "vn_m2"].item() == 10000.0
    assert m2_pit.loc[m2_pit["rebalance_date"] == "2020-02-29", "vn_m2"].item() == 10000.0
    assert m2_pit.loc[m2_pit["rebalance_date"] == "2020-03-31", "vn_m2"].item() == 10500.0

    # 5. vn_gdp: quarterly, 15 calendar days -> Q1 (2020-03-31) available 2020-04-15
    gdp_raw = {
        "vn_gdp": pd.DataFrame(
            {
                "reference_period": ["2019-12-31", "2020-03-31"],
                "value": [120.0, 124.0],
            }
        )
    }
    gdp_pit = align_macro_pit(gdp_raw, rebalance_dates, _subset_cfg(["vn_gdp"]))
    assert gdp_pit.loc[gdp_pit["rebalance_date"] == "2020-03-31", "vn_gdp"].item() == 120.0
    assert gdp_pit.loc[gdp_pit["rebalance_date"] == "2020-04-30", "vn_gdp"].item() == 124.0


@pytest.mark.parametrize(
    "probe_date_str",
    [
        "2014-05-31",  # Weekend month-end early in sample
        "2017-03-31",  # Quarter-end mid-sample
        "2020-02-29",  # Leap-year weekend month-end
        "2022-09-30",  # Quarter-end late in sample
        "2025-10-31",  # Near end of sample
    ],
)
def test_strict_macro_perturbation_invariance(probe_date_str: str) -> None:
    """Mutating any macro observation with available_date > t must leave <= t bit-identical."""
    release_lags = load_release_lags_config(RELEASE_LAGS_PATH)
    exp_cfg = load_experiment_config(EXPERIMENT_CONFIG_PATH)
    dataset = generate_synthetic_dataset(
        release_lags=release_lags,
        sectors=exp_cfg.data.sectors,
        start_date=exp_cfg.start_date,
        end_date=exp_cfg.end_date,
        seed=exp_cfg.seed,
    )

    baseline = build_pit_panel(
        macro_raw=dataset.macro_raw,
        sector_returns=dataset.sector_returns,
        release_lags=release_lags,
        sector_cols=exp_cfg.data.sectors,
        benchmark_col=exp_cfg.data.benchmark_col,
        risk_free_col=exp_cfg.data.risk_free_col,
    )

    probe_t = pd.Timestamp(probe_date_str)
    mutated_macro: dict[str, pd.DataFrame] = {}
    for sid, spec in release_lags.series.items():
        raw_df = dataset.macro_raw[sid].copy()
        dated = compute_available_dates(raw_df, spec)

        # Build a matching mask on raw_df via computed available_date per row
        raw_dated = compute_available_dates(
            raw_df.assign(_row=np.arange(len(raw_df))),
            spec,
        )
        # Recompute row-level available_dates directly without deduplication
        ref_norm = pd.to_datetime(raw_df["reference_period"]).dt.normalize()
        if spec.frequency == "monthly":
            per_end = ref_norm.dt.to_period("M").dt.end_time.dt.normalize()
        elif spec.frequency == "quarterly":
            per_end = ref_norm.dt.to_period("Q").dt.end_time.dt.normalize()
        else:
            per_end = ref_norm

        if spec.lag_days == 0:
            avail = per_end
        elif spec.lag_unit == "calendar":
            avail = per_end + pd.to_timedelta(spec.lag_days, unit="D")
        else:
            avail = pd.Series(
                [d + pd.offsets.BDay(spec.lag_days) for d in per_end],
                index=raw_df.index,
            )

        future_mask = avail > probe_t
        assert bool(future_mask.any()), f"{sid}: expected future rows after {probe_t}"
        assert len(dated) > 0

        # Apply extreme shock (negative / scaled / additive) + append synthetic future date
        raw_df.loc[future_mask, "value"] = raw_df.loc[future_mask, "value"] * -999.0 + 12345.67
        extra_row = pd.DataFrame(
            {
                "reference_period": ["2026-06-30"],
                "value": [999999.0],
            }
        )
        mutated_macro[sid] = pd.concat([raw_df, extra_row], ignore_index=True)

    perturbed = build_pit_panel(
        macro_raw=mutated_macro,
        sector_returns=dataset.sector_returns,
        release_lags=release_lags,
        sector_cols=exp_cfg.data.sectors,
        benchmark_col=exp_cfg.data.benchmark_col,
        risk_free_col=exp_cfg.data.risk_free_col,
    )

    base_slice = baseline.panel.loc[baseline.panel["rebalance_date"] <= probe_t].reset_index(drop=True)
    pert_slice = perturbed.panel.loc[perturbed.panel["rebalance_date"] <= probe_t].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_slice, pert_slice, check_exact=True)

    base_lvl_slice = baseline.pit_levels.loc[baseline.pit_levels["rebalance_date"] <= probe_t].reset_index(drop=True)
    pert_lvl_slice = perturbed.pit_levels.loc[perturbed.pit_levels["rebalance_date"] <= probe_t].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_lvl_slice, pert_lvl_slice, check_exact=True)


def test_target_alignment_and_future_market_mutation() -> None:
    release_lags = load_release_lags_config(RELEASE_LAGS_PATH)
    exp_cfg = load_experiment_config(EXPERIMENT_CONFIG_PATH)
    dataset = generate_synthetic_dataset(
        release_lags=release_lags,
        sectors=exp_cfg.data.sectors,
        start_date=exp_cfg.start_date,
        end_date=exp_cfg.end_date,
        seed=exp_cfg.seed,
    )

    baseline = build_pit_panel(
        macro_raw=dataset.macro_raw,
        sector_returns=dataset.sector_returns,
        release_lags=release_lags,
        sector_cols=exp_cfg.data.sectors,
        benchmark_col=exp_cfg.data.benchmark_col,
        risk_free_col=exp_cfg.data.risk_free_col,
    )

    # Verify target_<sector> at row t equals exact sector return at t+1
    sec_raw = dataset.sector_returns.copy()
    sec_raw["date"] = pd.to_datetime(sec_raw["date"])
    for sec in exp_cfg.data.sectors:
        expected_next = sec_raw[sec].shift(-1).iloc[:-1].to_numpy(dtype="float64")
        actual_target = baseline.panel[f"target_{sec}"].to_numpy(dtype="float64")
        np.testing.assert_array_equal(actual_target, expected_next)

    # Mutate all sector/VNINDEX/rf returns strictly after probe_t
    probe_t = pd.Timestamp("2020-06-30")
    mutated_sec = dataset.sector_returns.copy()
    future_mkt_mask = pd.to_datetime(mutated_sec["date"]) > probe_t
    for col in [*exp_cfg.data.sectors, exp_cfg.data.benchmark_col, exp_cfg.data.risk_free_col]:
        mutated_sec.loc[future_mkt_mask, col] = -0.88

    perturbed = build_pit_panel(
        macro_raw=dataset.macro_raw,
        sector_returns=mutated_sec,
        release_lags=release_lags,
        sector_cols=exp_cfg.data.sectors,
        benchmark_col=exp_cfg.data.benchmark_col,
        risk_free_col=exp_cfg.data.risk_free_col,
    )

    # All F_t features (including vnindex_ret_t, rf_monthly_t) at <= probe_t must be bit-identical
    f_cols = ["rebalance_date", *baseline.feature_cols]
    base_f = baseline.panel.loc[baseline.panel["rebalance_date"] <= probe_t, f_cols].reset_index(drop=True)
    pert_f = perturbed.panel.loc[perturbed.panel["rebalance_date"] <= probe_t, f_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_f, pert_f, check_exact=True)

    # Forward targets at strictly < probe_t only reference <= probe_t, so they are also bit-identical
    base_lt = baseline.panel.loc[baseline.panel["rebalance_date"] < probe_t].reset_index(drop=True)
    pert_lt = perturbed.panel.loc[perturbed.panel["rebalance_date"] < probe_t].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_lt, pert_lt, check_exact=True)


def test_synthetic_dataset_properties_and_csv_roundtrip(tmp_path: Path) -> None:
    release_lags = load_release_lags_config(RELEASE_LAGS_PATH)
    exp_cfg = load_experiment_config(EXPERIMENT_CONFIG_PATH)

    ds_a = generate_synthetic_dataset(
        release_lags=release_lags,
        sectors=exp_cfg.data.sectors,
        start_date=exp_cfg.start_date,
        end_date=exp_cfg.end_date,
        seed=exp_cfg.seed,
    )
    ds_b = generate_synthetic_dataset(
        release_lags=release_lags,
        sectors=exp_cfg.data.sectors,
        start_date=exp_cfg.start_date,
        end_date=exp_cfg.end_date,
        seed=exp_cfg.seed,
    )

    assert len(ds_a.rebalance_dates) == 144  # 12 years (>= 10 years)
    assert set(ds_a.true_regimes.unique()) == {0, 1}
    pd.testing.assert_frame_equal(ds_a.sector_returns, ds_b.sector_returns, check_exact=True)
    for sid in release_lags.series_ids:
        pd.testing.assert_frame_equal(ds_a.macro_raw[sid], ds_b.macro_raw[sid], check_exact=True)

    in_memory_panel = build_pit_panel(
        macro_raw=ds_a.macro_raw,
        sector_returns=ds_a.sector_returns,
        release_lags=release_lags,
        sector_cols=exp_cfg.data.sectors,
        benchmark_col=exp_cfg.data.benchmark_col,
        risk_free_col=exp_cfg.data.risk_free_col,
    )
    assert len(in_memory_panel.panel) == 143
    assert int(in_memory_panel.panel.isna().sum().sum()) == 0

    written = write_synthetic_dataset(ds_a, tmp_path)
    assert (tmp_path / "sector_returns.csv").exists()
    assert len(written) == 19

    disk_panel = build_pit_panel_from_files(
        macro_source=tmp_path / "macro",
        sector_returns_path=tmp_path / "sector_returns.csv",
        release_lags_path=RELEASE_LAGS_PATH,
        experiment_config_path=EXPERIMENT_CONFIG_PATH,
    )
    pd.testing.assert_frame_equal(in_memory_panel.panel, disk_panel.panel, check_exact=True)
    pd.testing.assert_frame_equal(in_memory_panel.pit_levels, disk_panel.pit_levels, check_exact=True)
