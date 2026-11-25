"""Point-in-Time (PIT) macro and sector data alignment pipeline.

Enforces strict F_t information-set causality:
  - Every raw macro observation is stamped with its exact `available_date`
    derived from its reference period end plus publication lag rules.
  - As-of alignment (`merge_asof(..., direction="backward")`) ensures that at
    rebalance date `t`, only observations with `available_date <= t` are visible.
  - Stationarity transforms are strictly backward-looking along the monthly grid;
    no global scaling, backward-filling, or future imputation is ever performed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schemas import (
    PITPanel,
    ReleaseLagSpec,
    ReleaseLagsConfig,
    load_experiment_config,
    load_release_lags_config,
)


def _to_datetime_ns(series_or_values: pd.Series | pd.DatetimeIndex | Sequence[object]) -> pd.Series:
    """Parse dates to normalized midnight `datetime64[ns]` Series."""
    dt = pd.to_datetime(series_or_values, errors="raise")
    if isinstance(dt, pd.DatetimeIndex):
        return pd.Series(dt.normalize().astype("datetime64[ns]"))
    return dt.dt.normalize().astype("datetime64[ns]")


def normalize_period_end(dates: pd.Series, frequency: str) -> pd.Series:
    """Normalize reference dates to the end of their reporting period (`datetime64[ns]`)."""
    parsed = _to_datetime_ns(dates)
    if frequency == "daily":
        return parsed
    if frequency == "monthly":
        return parsed.dt.to_period("M").dt.end_time.dt.normalize().astype("datetime64[ns]")
    if frequency == "quarterly":
        return parsed.dt.to_period("Q").dt.end_time.dt.normalize().astype("datetime64[ns]")
    raise ValueError(f"Unsupported frequency: {frequency!r}")


def _add_lag_days(period_end: pd.Series, lag_days: int, lag_unit: str) -> pd.Series:
    """Apply calendar or business day publication lag to normalized period-end dates."""
    if lag_days == 0:
        return period_end.astype("datetime64[ns]")
    if lag_unit == "calendar":
        return (period_end + pd.to_timedelta(lag_days, unit="D")).astype("datetime64[ns]")
    if lag_unit == "business":
        if period_end.empty:
            return pd.Series([], index=period_end.index, dtype="datetime64[ns]")
        offset = pd.offsets.BDay(lag_days)
        shifted = [d + offset if pd.notna(d) else pd.NaT for d in period_end]
        return pd.Series(shifted, index=period_end.index, dtype="datetime64[ns]")
    raise ValueError(f"Unsupported lag_unit: {lag_unit!r}")


def compute_available_dates(raw_df: pd.DataFrame, spec: ReleaseLagSpec) -> pd.DataFrame:
    """Compute exact `period_end` and `available_date` for a raw macro series.

    If `raw_df` includes an `available_date` column, any non-null timestamps are
    preserved after validating `available_date >= period_end`; null entries fall
    back to the rule-based `period_end + lag`.
    """
    required = {"reference_period", "value"}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(
            f"{spec.series_id}: raw DataFrame missing required columns {sorted(missing)}"
        )

    df = raw_df.copy()
    ref_dates = _to_datetime_ns(df["reference_period"])
    period_end = normalize_period_end(ref_dates, spec.frequency)
    rule_avail = _add_lag_days(period_end, spec.lag_days, spec.lag_unit)

    if "available_date" in df.columns:
        explicit_avail = pd.to_datetime(df["available_date"], errors="coerce")
        if hasattr(explicit_avail, "dt"):
            explicit_avail = explicit_avail.dt.normalize().astype("datetime64[ns]")
        else:
            explicit_avail = pd.Series(explicit_avail, index=df.index, dtype="datetime64[ns]")
        available_date = explicit_avail.fillna(rule_avail).astype("datetime64[ns]")
    else:
        available_date = rule_avail

    invalid_mask = available_date.notna() & period_end.notna() & (available_date < period_end)
    if bool(invalid_mask.any()):
        bad_rows = df.loc[invalid_mask, ["reference_period"]].assign(
            period_end=period_end[invalid_mask],
            available_date=available_date[invalid_mask],
        )
        raise ValueError(
            f"{spec.series_id}: detected available_date < period_end:\n{bad_rows.head(5)}"
        )

    out = pd.DataFrame(
        {
            "reference_period": ref_dates,
            "period_end": period_end,
            "available_date": available_date,
            "value": pd.to_numeric(df["value"], errors="coerce").astype("float64"),
        }
    )
    out = out.dropna(subset=["available_date", "value"]).copy()
    # Deterministic tie-breaking: latest reference period published on the same day wins.
    out = out.sort_values(["available_date", "period_end"], kind="mergesort")
    out = out.drop_duplicates(subset=["available_date"], keep="last").reset_index(drop=True)
    return out


def align_macro_pit(
    macro_raw: Mapping[str, pd.DataFrame],
    rebalance_dates: pd.DatetimeIndex | Sequence[pd.Timestamp] | pd.Series,
    release_lags: ReleaseLagsConfig,
) -> pd.DataFrame:
    """As-of join all macro series against `rebalance_dates` with zero look-ahead."""
    missing_series = [sid for sid in release_lags.series_ids if sid not in macro_raw]
    if missing_series:
        raise KeyError(f"Missing raw macro DataFrames for series: {missing_series}")

    grid_dates = pd.DatetimeIndex(pd.to_datetime(rebalance_dates)).normalize().sort_values()
    if grid_dates.duplicated().any():
        raise ValueError("rebalance_dates must not contain duplicate timestamps")

    left = pd.DataFrame({"rebalance_date": grid_dates.astype("datetime64[ns]")})
    result = left.copy()

    for series_id, spec in release_lags.series.items():
        dated = compute_available_dates(macro_raw[series_id], spec)
        if dated.empty:
            result[series_id] = np.nan
            continue
        right = dated[["available_date", "value"]].sort_values("available_date", kind="mergesort")
        merged = pd.merge_asof(
            left,
            right,
            left_on="rebalance_date",
            right_on="available_date",
            direction="backward",
            allow_exact_matches=True,
        )
        result[series_id] = merged["value"].to_numpy(dtype="float64")

    return result


def _transform_series(series: pd.Series, transform: str, series_id: str) -> pd.Series:
    """Apply a strictly causal backward-only stationarity transform."""
    s = series.astype("float64")
    if transform == "level":
        return s.copy()
    if transform == "diff":
        return s - s.shift(1)
    if transform == "mom":
        prev = s.shift(1)
        return (s / prev.where(prev != 0.0)) - 1.0
    if transform == "yoy":
        prev = s.shift(12)
        return (s / prev.where(prev != 0.0)) - 1.0
    if transform == "log_diff":
        curr_pos = s.where(s > 0.0)
        prev_pos = s.shift(1).where(s.shift(1) > 0.0)
        return np.log(curr_pos) - np.log(prev_pos)
    raise ValueError(f"{series_id}: unsupported transform {transform!r}")


def apply_stationarity_transforms(
    pit_levels: pd.DataFrame,
    release_lags: ReleaseLagsConfig,
) -> pd.DataFrame:
    """Transform PIT-aligned monthly macro levels into stationary features."""
    if "rebalance_date" not in pit_levels.columns:
        raise ValueError("pit_levels must include 'rebalance_date' column")

    df = pit_levels.sort_values("rebalance_date", kind="mergesort").reset_index(drop=True)
    out = pd.DataFrame({"rebalance_date": df["rebalance_date"].astype("datetime64[ns]")})
    for series_id, spec in release_lags.series.items():
        if series_id not in df.columns:
            raise KeyError(f"pit_levels missing column {series_id!r}")
        out[series_id] = _transform_series(df[series_id], spec.transform, series_id)
    return out


def prepare_sector_returns(
    sector_df: pd.DataFrame,
    sector_cols: Sequence[str],
    benchmark_col: str = "VNINDEX",
    risk_free_col: str = "rf_monthly",
    returns_format: str = "returns",
) -> pd.DataFrame:
    """Validate and normalize monthly sector total-return data to month-end timestamps."""
    date_col = "rebalance_date" if "rebalance_date" in sector_df.columns else "date"
    required = [date_col, *sector_cols, benchmark_col, risk_free_col]
    missing = [col for col in required if col not in sector_df.columns]
    if missing:
        raise ValueError(f"sector_df missing required columns: {missing}")
    if returns_format not in {"returns", "levels"}:
        raise ValueError(f"returns_format must be 'returns' or 'levels', got {returns_format!r}")

    df = sector_df[required].copy()
    df["rebalance_date"] = normalize_period_end(df[date_col], "monthly")
    if date_col != "rebalance_date":
        df = df.drop(columns=[date_col])
    df = df.sort_values("rebalance_date", kind="mergesort").reset_index(drop=True)

    if df["rebalance_date"].duplicated().any():
        raise ValueError("sector_df contains duplicate month-end dates")

    value_cols = [*sector_cols, benchmark_col, risk_free_col]
    for col in value_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    if returns_format == "levels":
        for col in [*sector_cols, benchmark_col]:
            s = df[col]
            prev = s.shift(1)
            df[col] = (s / prev.where(prev != 0.0)) - 1.0

    ordered_cols = ["rebalance_date", *sector_cols, benchmark_col, risk_free_col]
    return df[ordered_cols]


def _build_causal_monthly_grid(
    macro_raw: Mapping[str, pd.DataFrame],
    rebalance_dates: pd.DatetimeIndex,
    release_lags: ReleaseLagsConfig,
) -> pd.DatetimeIndex:
    """Build a monthly grid extending backwards into macro warmup history if present.

    Using pre-start month-ends allows causal YoY (12-month) transforms to populate
    without look-ahead on early rebalance dates when warmup macro data exists.
    """
    first_rebalance = rebalance_dates.min()
    earliest_avail: list[pd.Timestamp] = []
    for series_id, spec in release_lags.series.items():
        dated = compute_available_dates(macro_raw[series_id], spec)
        if not dated.empty:
            earliest_avail.append(pd.Timestamp(dated["available_date"].min()))

    if not earliest_avail:
        return rebalance_dates

    min_avail = min(earliest_avail)
    min_month_end = pd.Timestamp(min_avail).to_period("M").end_time.normalize()
    if min_month_end >= first_rebalance:
        return rebalance_dates

    warmup_months = pd.date_range(start=min_month_end, end=first_rebalance, freq="ME")
    prior_months = warmup_months[warmup_months < first_rebalance]
    combined = pd.DatetimeIndex(prior_months).union(rebalance_dates).sort_values()
    return combined


def build_pit_panel(
    macro_raw: Mapping[str, pd.DataFrame],
    sector_returns: pd.DataFrame,
    release_lags: ReleaseLagsConfig,
    sector_cols: Sequence[str],
    benchmark_col: str = "VNINDEX",
    risk_free_col: str = "rf_monthly",
    returns_format: str = "returns",
    apply_transforms: bool = True,
    drop_last_without_target: bool = True,
) -> PITPanel:
    """Construct the complete F_t -> R_{t+1} Point-in-Time monthly modeling panel."""
    sector_clean = prepare_sector_returns(
        sector_df=sector_returns,
        sector_cols=sector_cols,
        benchmark_col=benchmark_col,
        risk_free_col=risk_free_col,
        returns_format=returns_format,
    )
    rebalance_dates = pd.DatetimeIndex(sector_clean["rebalance_date"])

    if apply_transforms:
        grid_dates = _build_causal_monthly_grid(macro_raw, rebalance_dates, release_lags)
        pit_levels_full = align_macro_pit(macro_raw, grid_dates, release_lags)
        features_full = apply_stationarity_transforms(pit_levels_full, release_lags)
        rebal_set = set(rebalance_dates)
        mask = features_full["rebalance_date"].isin(rebal_set)
        pit_levels = pit_levels_full.loc[mask].reset_index(drop=True)
        features = features_full.loc[mask].reset_index(drop=True)
    else:
        pit_levels = align_macro_pit(macro_raw, rebalance_dates, release_lags)
        features = pit_levels.copy()

    # Contemporaneous market state observed at t (strictly inside F_t)
    state_df = pd.DataFrame(
        {
            "rebalance_date": sector_clean["rebalance_date"],
            "vnindex_ret_t": sector_clean[benchmark_col].to_numpy(dtype="float64"),
            "rf_monthly_t": sector_clean[risk_free_col].to_numpy(dtype="float64"),
        }
    )

    # Forward next-month realized returns for (t, t+1]
    target_cols_list: list[str] = []
    targets_data: dict[str, np.ndarray] = {}
    for col in [*sector_cols, benchmark_col, risk_free_col]:
        target_name = f"target_{col}"
        target_cols_list.append(target_name)
        targets_data[target_name] = sector_clean[col].shift(-1).to_numpy(dtype="float64")
    targets_df = pd.DataFrame(targets_data)

    panel = pd.concat(
        [
            features,
            state_df.drop(columns=["rebalance_date"]),
            targets_df,
        ],
        axis=1,
    )

    sector_target_cols = [f"target_{col}" for col in sector_cols]
    if drop_last_without_target:
        keep_mask = ~panel[sector_target_cols].isna().all(axis=1)
        panel = panel.loc[keep_mask].reset_index(drop=True)
        pit_levels = pit_levels.loc[keep_mask].reset_index(drop=True)

    macro_feature_cols = tuple(release_lags.series_ids)
    feature_cols = (*macro_feature_cols, "vnindex_ret_t", "rf_monthly_t")
    return PITPanel(
        panel=panel,
        pit_levels=pit_levels,
        feature_cols=feature_cols,
        target_cols=tuple(target_cols_list),
        sector_cols=tuple(sector_cols),
    )


def load_raw_macro_dir(
    macro_dir: Path | str,
    release_lags: ReleaseLagsConfig,
) -> dict[str, pd.DataFrame]:
    """Load per-series raw macro CSV files (`<series_id>.csv`) from a directory."""
    base = Path(macro_dir)
    loaded: dict[str, pd.DataFrame] = {}
    for series_id in release_lags.series_ids:
        csv_path = base / f"{series_id}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing raw macro CSV for {series_id!r}: {csv_path}")
        loaded[series_id] = pd.read_csv(csv_path)
    return loaded


def load_raw_macro_long_csv(csv_path: Path | str) -> dict[str, pd.DataFrame]:
    """Load a long-format macro CSV (`series_id, reference_period, value[, available_date]`)."""
    df = pd.read_csv(csv_path)
    required = {"series_id", "reference_period", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path}: missing required columns {sorted(missing)}")

    grouped: dict[str, pd.DataFrame] = {}
    keep_cols = ["reference_period", "value"]
    if "available_date" in df.columns:
        keep_cols.append("available_date")

    for series_id, sub in df.groupby("series_id", sort=False):
        grouped[str(series_id)] = sub[keep_cols].reset_index(drop=True)
    return grouped


def build_pit_panel_from_files(
    macro_source: Path | str,
    sector_returns_path: Path | str,
    release_lags_path: Path | str,
    experiment_config_path: Path | str | None = None,
    sector_cols: Sequence[str] | None = None,
    benchmark_col: str = "VNINDEX",
    risk_free_col: str = "rf_monthly",
    returns_format: str = "returns",
    apply_transforms: bool = True,
    drop_last_without_target: bool = True,
) -> PITPanel:
    """End-to-end file loader building a PITPanel from raw CSVs and YAML configs."""
    release_lags = load_release_lags_config(release_lags_path)

    if experiment_config_path is not None:
        exp_cfg = load_experiment_config(experiment_config_path)
        resolved_sectors = tuple(sector_cols) if sector_cols is not None else exp_cfg.data.sectors
        resolved_bench = exp_cfg.data.benchmark_col
        resolved_rf = exp_cfg.data.risk_free_col
    else:
        if sector_cols is None:
            raise ValueError("Must provide either experiment_config_path or sector_cols")
        resolved_sectors = tuple(sector_cols)
        resolved_bench = benchmark_col
        resolved_rf = risk_free_col

    source_path = Path(macro_source)
    if source_path.is_dir():
        macro_raw = load_raw_macro_dir(source_path, release_lags)
    elif source_path.is_file():
        macro_raw = load_raw_macro_long_csv(source_path)
    else:
        raise FileNotFoundError(f"macro_source not found: {source_path}")

    sector_df = pd.read_csv(sector_returns_path)
    return build_pit_panel(
        macro_raw=macro_raw,
        sector_returns=sector_df,
        release_lags=release_lags,
        sector_cols=resolved_sectors,
        benchmark_col=resolved_bench,
        risk_free_col=resolved_rf,
        returns_format=returns_format,
        apply_transforms=apply_transforms,
        drop_last_without_target=drop_last_without_target,
    )
