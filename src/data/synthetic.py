"""Synthetic realistic Vietnam & Global macro + HOSE sector return generator.

Generates 10+ years of deterministic, regime-switching macro and equity data
at native publication frequencies (daily, monthly, quarterly) for end-to-end
pipeline verification prior to plugging in real scraped datasets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schemas import ReleaseLagSpec, ReleaseLagsConfig

DEFAULT_SECTORS: tuple[str, ...] = (
    "VNFIN",
    "VNREAL",
    "VNMAT",
    "VNIND",
    "VNCONS",
    "VNCOND",
    "VNIT",
    "VNENE",
)

_SECTOR_ARCHETYPES: dict[str, dict[str, float]] = {
    "VNFIN": {"mu_on": 0.014, "mu_off": -0.015, "vol_on": 0.048, "vol_off": 0.082, "beta": 1.15, "pmi_b": 0.004, "rate_b": -0.005},
    "VNREAL": {"mu_on": 0.013, "mu_off": -0.022, "vol_on": 0.056, "vol_off": 0.095, "beta": 1.25, "pmi_b": 0.003, "rate_b": -0.008},
    "VNMAT": {"mu_on": 0.015, "mu_off": -0.018, "vol_on": 0.058, "vol_off": 0.090, "beta": 1.20, "pmi_b": 0.006, "rate_b": -0.003},
    "VNIND": {"mu_on": 0.012, "mu_off": -0.012, "vol_on": 0.045, "vol_off": 0.072, "beta": 1.00, "pmi_b": 0.005, "rate_b": -0.003},
    "VNCONS": {"mu_on": 0.010, "mu_off": 0.001, "vol_on": 0.032, "vol_off": 0.045, "beta": 0.65, "pmi_b": 0.002, "rate_b": -0.001},
    "VNCOND": {"mu_on": 0.013, "mu_off": -0.014, "vol_on": 0.048, "vol_off": 0.078, "beta": 1.05, "pmi_b": 0.004, "rate_b": -0.004},
    "VNIT": {"mu_on": 0.018, "mu_off": -0.005, "vol_on": 0.046, "vol_off": 0.068, "beta": 0.90, "pmi_b": 0.004, "rate_b": -0.002},
    "VNENE": {"mu_on": 0.011, "mu_off": -0.008, "vol_on": 0.044, "vol_off": 0.068, "beta": 0.85, "pmi_b": 0.002, "rate_b": -0.002},
}

_SECTOR_CAP_WEIGHTS: dict[str, float] = {
    "VNFIN": 0.28,
    "VNREAL": 0.18,
    "VNMAT": 0.11,
    "VNIND": 0.10,
    "VNCONS": 0.11,
    "VNCOND": 0.07,
    "VNIT": 0.08,
    "VNENE": 0.07,
}


@dataclass(frozen=True)
class SyntheticDataset:
    """Container for generated raw macro series, sector returns, and latent regimes."""

    macro_raw: dict[str, pd.DataFrame]
    sector_returns: pd.DataFrame
    true_regimes: pd.Series
    rebalance_dates: pd.DatetimeIndex


def _simulate_markov_regimes(n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate a 2-state Markov chain (0=Risk-On, 1=Risk-Off) guaranteed to visit both states."""
    transition = np.array([[0.93, 0.07], [0.16, 0.84]], dtype="float64")
    for _ in range(25):
        states = np.zeros(n_steps, dtype=np.int64)
        state = 0
        for t in range(n_steps):
            states[t] = state
            state = int(rng.choice([0, 1], p=transition[state]))
        if np.any(states == 0) and np.any(states == 1):
            return states
    # Deterministic fallback if extreme draws stayed in one state
    states = np.zeros(n_steps, dtype=np.int64)
    states[n_steps // 3 : n_steps // 3 + max(6, n_steps // 6)] = 1
    return states


def _daily_regime_map(
    business_days: pd.DatetimeIndex,
    monthly_dates: pd.DatetimeIndex,
    monthly_regimes: np.ndarray,
) -> np.ndarray:
    """Map monthly latent regime states onto daily business dates causally."""
    month_series = pd.DataFrame(
        {
            "date": monthly_dates.astype("datetime64[ns]"),
            "regime": monthly_regimes.astype("int64"),
        }
    ).sort_values("date")
    daily_df = pd.DataFrame({"date": business_days.astype("datetime64[ns]")}).sort_values("date")
    merged = pd.merge_asof(daily_df, month_series, on="date", direction="backward")
    return merged["regime"].bfill().to_numpy(dtype=np.int64)


def _simulate_index_level(
    n_steps: int,
    regimes: np.ndarray,
    rng: np.random.Generator,
    base_level: float,
    drift_on: float,
    drift_off: float,
    vol: float,
    seasonal_amp: float = 0.0,
) -> np.ndarray:
    """Simulate a strictly positive macro index (CPI, IIP, Retail Sales, GDP)."""
    levels = np.empty(n_steps, dtype="float64")
    val = float(base_level)
    for t in range(n_steps):
        drift = drift_on if regimes[t] == 0 else drift_off
        seasonal = seasonal_amp * np.sin(2.0 * np.pi * (t % 12) / 12.0)
        growth = drift + seasonal + rng.normal(0.0, vol)
        val = max(1.0, val * float(np.exp(growth)))
        levels[t] = val
    return levels


def _simulate_ar1(
    n_steps: int,
    regimes: np.ndarray,
    rng: np.random.Generator,
    mean_on: float,
    mean_off: float,
    phi: float,
    vol: float,
    low: float | None = None,
    high: float | None = None,
    step_quantize: float | None = None,
) -> np.ndarray:
    """Simulate a regime-switching stationary AR(1) series."""
    out = np.empty(n_steps, dtype="float64")
    curr = mean_on
    for t in range(n_steps):
        target_mean = mean_on if regimes[t] == 0 else mean_off
        curr = target_mean + phi * (curr - target_mean) + rng.normal(0.0, vol)
        clipped = curr
        if low is not None:
            clipped = max(low, clipped)
        if high is not None:
            clipped = min(high, clipped)
        if step_quantize is not None:
            clipped = round(clipped / step_quantize) * step_quantize
        out[t] = float(clipped)
    return out


def _generate_single_macro_series(
    spec: ReleaseLagSpec,
    monthly_dates: pd.DatetimeIndex,
    monthly_regimes: np.ndarray,
    daily_dates: pd.DatetimeIndex,
    daily_regimes: np.ndarray,
    quarterly_dates: pd.DatetimeIndex,
    quarterly_regimes: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate realistic synthetic observations for one macro specification."""
    sid = spec.series_id
    if spec.frequency == "daily":
        dates = daily_dates
        regimes = daily_regimes
    elif spec.frequency == "monthly":
        dates = monthly_dates
        regimes = monthly_regimes
    else:
        dates = quarterly_dates
        regimes = quarterly_regimes

    n = len(dates)
    if sid == "vn_cpi":
        vals = _simulate_index_level(n, regimes, rng, 100.0, 0.0028, 0.0042, 0.0025, 0.0015)
    elif sid == "vn_core_cpi":
        vals = _simulate_index_level(n, regimes, rng, 100.0, 0.0022, 0.0032, 0.0018, 0.0008)
    elif sid == "vn_iip":
        vals = _simulate_index_level(n, regimes, rng, 100.0, 0.0075, -0.0015, 0.0120, 0.0100)
    elif sid == "vn_pmi":
        vals = _simulate_ar1(n, regimes, rng, 52.2, 47.2, 0.72, 1.35, low=32.0, high=65.0)
    elif sid == "vn_retail_sales":
        vals = _simulate_index_level(n, regimes, rng, 100.0, 0.0085, 0.0005, 0.0090, 0.0120)
    elif sid == "vn_trade_balance":
        vals = _simulate_ar1(n, regimes, rng, 1.6, -0.4, 0.55, 0.95, low=-4.0, high=6.0)
    elif sid == "vn_credit_growth":
        vals = _simulate_ar1(n, regimes, rng, 13.8, 9.2, 0.85, 0.65, low=4.0, high=22.0)
    elif sid == "vn_m2":
        vals = _simulate_index_level(n, regimes, rng, 5000.0, 0.0105, 0.0065, 0.0040)
    elif sid == "vn_interbank_rate":
        vals = _simulate_ar1(n, regimes, rng, 2.8, 5.4, 0.96, 0.18, low=0.2, high=12.0)
    elif sid == "vn_policy_rate":
        vals = _simulate_ar1(n, regimes, rng, 4.5, 6.25, 0.995, 0.04, low=3.0, high=9.0, step_quantize=0.25)
    elif sid == "vn_usd_vnd":
        vals = _simulate_index_level(n, regimes, rng, 21200.0, 0.00004, 0.00018, 0.0009)
    elif sid == "vn_gdp":
        vals = _simulate_index_level(n, regimes, rng, 100.0, 0.0165, 0.0045, 0.0055)
    elif sid == "us_ism_pmi":
        vals = _simulate_ar1(n, regimes, rng, 54.0, 46.5, 0.78, 1.50, low=35.0, high=68.0)
    elif sid == "us_fed_funds":
        vals = _simulate_ar1(n, regimes, rng, 1.75, 4.25, 0.996, 0.03, low=0.05, high=6.0, step_quantize=0.05)
    elif sid == "us_dxy":
        vals = _simulate_index_level(n, regimes, rng, 84.0, -0.00005, 0.00025, 0.0038)
    elif sid == "us_10y_yield":
        vals = _simulate_ar1(n, regimes, rng, 2.4, 4.1, 0.985, 0.05, low=0.5, high=6.0)
    elif sid == "brent_oil":
        vals = _simulate_index_level(n, regimes, rng, 75.0, 0.0002, -0.0005, 0.0180)
    elif sid == "vix":
        vals = _simulate_ar1(n, regimes, rng, 14.5, 28.0, 0.92, 1.85, low=9.5, high=75.0)
    else:
        if spec.transform in {"yoy", "mom", "log_diff"}:
            vals = _simulate_index_level(n, regimes, rng, 100.0, 0.003, 0.001, 0.01)
        else:
            vals = _simulate_ar1(n, regimes, rng, 50.0, 45.0, 0.85, 1.0)

    return pd.DataFrame(
        {
            "reference_period": dates.strftime("%Y-%m-%d"),
            "value": np.round(vals, 6),
        }
    )


def generate_synthetic_dataset(
    release_lags: ReleaseLagsConfig,
    sectors: Sequence[str] = DEFAULT_SECTORS,
    start_date: str = "2014-01-31",
    end_date: str = "2025-12-31",
    warmup_months: int = 18,
    seed: int = 42,
    benchmark_col: str = "VNINDEX",
    risk_free_col: str = "rf_monthly",
) -> SyntheticDataset:
    """Generate deterministic, regime-switching Vietnam + Global macro & sector dataset."""
    if warmup_months < 0:
        raise ValueError(f"warmup_months must be >= 0, got {warmup_months}")

    rng = np.random.default_rng(seed)

    rebal_start = pd.Timestamp(start_date).to_period("M").end_time.normalize()
    rebal_end = pd.Timestamp(end_date).to_period("M").end_time.normalize()
    rebalance_dates = pd.date_range(start=rebal_start, end=rebal_end, freq="ME")
    if len(rebalance_dates) == 0:
        raise ValueError("start_date..end_date produced zero monthly rebalance dates")

    macro_start = (rebal_start - pd.DateOffset(months=warmup_months)).to_period("M").end_time.normalize()
    monthly_dates = pd.date_range(start=macro_start, end=rebal_end, freq="ME")
    quarterly_dates = pd.date_range(start=macro_start, end=rebal_end, freq="QE")
    daily_start = macro_start.to_period("M").start_time.normalize()
    daily_dates = pd.bdate_range(start=daily_start, end=rebal_end)

    monthly_regimes = _simulate_markov_regimes(len(monthly_dates), rng)
    daily_regimes = _daily_regime_map(daily_dates, monthly_dates, monthly_regimes)

    q_df = pd.merge_asof(
        pd.DataFrame({"date": quarterly_dates.astype("datetime64[ns]")}),
        pd.DataFrame({"date": monthly_dates.astype("datetime64[ns]"), "regime": monthly_regimes}),
        on="date",
        direction="backward",
    )
    quarterly_regimes = q_df["regime"].bfill().to_numpy(dtype=np.int64)

    macro_raw: dict[str, pd.DataFrame] = {}
    for series_id, spec in release_lags.series.items():
        macro_raw[series_id] = _generate_single_macro_series(
            spec=spec,
            monthly_dates=monthly_dates,
            monthly_regimes=monthly_regimes,
            daily_dates=daily_dates,
            daily_regimes=daily_regimes,
            quarterly_dates=quarterly_dates,
            quarterly_regimes=quarterly_regimes,
            rng=rng,
        )

    # Extract monthly snapshots of PMI and interbank rate for realistic sector return linkage
    pmi_signal = np.zeros(len(monthly_dates), dtype="float64")
    if "vn_pmi" in macro_raw:
        pmi_vals = macro_raw["vn_pmi"]["value"].to_numpy(dtype="float64")
        pmi_signal = (pmi_vals - 50.0) / 5.0

    rate_chg = np.zeros(len(monthly_dates), dtype="float64")
    if "vn_interbank_rate" in macro_raw:
        ib_df = macro_raw["vn_interbank_rate"].copy()
        ib_df["date"] = pd.to_datetime(ib_df["reference_period"]).astype("datetime64[ns]")
        ib_m = pd.merge_asof(
            pd.DataFrame({"date": monthly_dates.astype("datetime64[ns]")}),
            ib_df[["date", "value"]].sort_values("date"),
            on="date",
            direction="backward",
        )
        ib_vals = ib_m["value"].ffill().bfill().to_numpy(dtype="float64")
        rate_chg = np.diff(ib_vals, prepend=ib_vals[0])
    else:
        ib_vals = np.full(len(monthly_dates), 3.5, dtype="float64")

    # Simulate sector returns across the rebalance window (using lagged macro drivers)
    eval_mask = monthly_dates >= rebal_start
    eval_indices = np.flatnonzero(eval_mask)

    sector_list = list(sectors)
    n_eval = len(eval_indices)
    n_sec = len(sector_list)
    sec_returns = np.empty((n_eval, n_sec), dtype="float64")

    for row_i, m_idx in enumerate(eval_indices):
        state = int(monthly_regimes[m_idx])
        lag_idx = max(0, m_idx - 1)
        mkt_shock = rng.normal(0.0, 0.032 if state == 0 else 0.058)
        for col_j, sec_name in enumerate(sector_list):
            arch = _SECTOR_ARCHETYPES.get(
                sec_name,
                {"mu_on": 0.011, "mu_off": -0.010, "vol_on": 0.045, "vol_off": 0.072, "beta": 1.0, "pmi_b": 0.003, "rate_b": -0.003},
            )
            mu = arch["mu_on"] if state == 0 else arch["mu_off"]
            idio_vol = arch["vol_on"] if state == 0 else arch["vol_off"]
            macro_tilt = arch["pmi_b"] * pmi_signal[lag_idx] + arch["rate_b"] * rate_chg[lag_idx]
            r = mu + macro_tilt + arch["beta"] * mkt_shock + rng.normal(0.0, idio_vol * 0.65)
            sec_returns[row_i, col_j] = float(np.clip(r, -0.35, 0.35))

    raw_weights = np.array([_SECTOR_ARCHETYPES and _SECTOR_CAP_WEIGHTS.get(s, 1.0 / n_sec) for s in sector_list], dtype="float64")
    raw_weights = raw_weights / raw_weights.sum()
    vnindex_ret = sec_returns @ raw_weights + rng.normal(0.0, 0.004, size=n_eval)
    rf_annual = np.clip(ib_vals[eval_indices] / 100.0, 0.015, 0.09)
    rf_monthly = rf_annual / 12.0

    sector_df = pd.DataFrame({"date": rebalance_dates.strftime("%Y-%m-%d")})
    for col_j, sec_name in enumerate(sector_list):
        sector_df[sec_name] = np.round(sec_returns[:, col_j], 6)
    sector_df[benchmark_col] = np.round(vnindex_ret, 6)
    sector_df[risk_free_col] = np.round(rf_monthly, 6)

    true_regimes = pd.Series(
        monthly_regimes[eval_indices],
        index=rebalance_dates,
        name="true_regime",
    )
    return SyntheticDataset(
        macro_raw=macro_raw,
        sector_returns=sector_df,
        true_regimes=true_regimes,
        rebalance_dates=rebalance_dates,
    )


def write_synthetic_dataset(dataset: SyntheticDataset, raw_dir: Path | str) -> dict[str, Path]:
    """Persist generated macro CSVs (`raw_dir/macro/*.csv`) and `sector_returns.csv`."""
    base = Path(raw_dir)
    macro_dir = base / "macro"
    macro_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for series_id, df in dataset.macro_raw.items():
        path = macro_dir / f"{series_id}.csv"
        df.to_csv(path, index=False)
        written[series_id] = path

    sector_path = base / "sector_returns.csv"
    dataset.sector_returns.to_csv(sector_path, index=False)
    written["sector_returns"] = sector_path
    return written
