"""Typed schemas and YAML configuration loaders for the PIT data pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

VALID_FREQUENCIES: frozenset[str] = frozenset({"daily", "monthly", "quarterly"})
VALID_LAG_UNITS: frozenset[str] = frozenset({"calendar", "business"})
VALID_TRANSFORMS: frozenset[str] = frozenset({"yoy", "mom", "diff", "log_diff", "level"})

_PANDAS_FREQ_MAP: dict[str, str] = {
    "M": "ME",
    "Q": "QE",
    "Y": "YE",
    "A": "YE",
}


def normalize_pandas_freq(freq: str) -> str:
    """Map legacy pandas offset aliases ('M', 'Q', 'Y', 'A') to pandas 3.0 aliases."""
    key = str(freq).strip().upper()
    return _PANDAS_FREQ_MAP.get(key, str(freq).strip())


@dataclass(frozen=True)
class ReleaseLagSpec:
    """Publication lag and stationarity specification for a single macro series."""

    series_id: str
    region: str
    frequency: str
    lag_days: int
    lag_unit: str
    transform: str
    source: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.series_id:
            raise ValueError("series_id must be a non-empty string")
        if self.frequency not in VALID_FREQUENCIES:
            raise ValueError(
                f"{self.series_id}: invalid frequency {self.frequency!r}; "
                f"expected one of {sorted(VALID_FREQUENCIES)}"
            )
        if self.lag_unit not in VALID_LAG_UNITS:
            raise ValueError(
                f"{self.series_id}: invalid lag_unit {self.lag_unit!r}; "
                f"expected one of {sorted(VALID_LAG_UNITS)}"
            )
        if self.transform not in VALID_TRANSFORMS:
            raise ValueError(
                f"{self.series_id}: invalid transform {self.transform!r}; "
                f"expected one of {sorted(VALID_TRANSFORMS)}"
            )
        if int(self.lag_days) < 0:
            raise ValueError(f"{self.series_id}: lag_days must be >= 0, got {self.lag_days}")


@dataclass(frozen=True)
class ReleaseLagsConfig:
    """Collection of PIT release lag specifications indexed by series_id."""

    series: dict[str, ReleaseLagSpec]

    def __post_init__(self) -> None:
        if not self.series:
            raise ValueError("ReleaseLagsConfig must define at least one series")

    @property
    def series_ids(self) -> tuple[str, ...]:
        """Ordered tuple of configured macro series IDs."""
        return tuple(self.series.keys())


@dataclass(frozen=True)
class DataConfig:
    """Data paths and universe settings from experiment.yaml."""

    release_lags_config: str
    raw_macro_dir: str
    sector_returns_path: str
    processed_panel_path: str
    rebalance_freq: str
    benchmark_col: str
    risk_free_col: str
    sectors: tuple[str, ...]


@dataclass(frozen=True)
class WalkForwardConfig:
    """Walk-forward backtest window settings."""

    min_train_months: int
    rolling_window: int
    window_type: str
    rebalance_freq: str
    prediction_horizon_months: int


@dataclass(frozen=True)
class FeatureSelectionConfig:
    """Stage-1 RFE feature selection settings."""

    method: str
    top_k_features: int
    rf_n_estimators: int
    rf_max_depth: int


@dataclass(frozen=True)
class PortfolioConfig:
    """Constrained portfolio optimization and transaction cost settings."""

    long_only: bool
    max_sector_weight: float
    min_cash_weight: float
    max_cash_weight: float
    risk_aversion: float
    turnover_penalty_l1: float
    covariance_estimator: str
    tc_bps: int
    tc_sensitivity_bps: tuple[int, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level typed experiment configuration."""

    name: str
    seed: int
    start_date: str
    end_date: str
    data: DataConfig
    walk_forward: WalkForwardConfig
    feature_selection: FeatureSelectionConfig
    portfolio: PortfolioConfig
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class PITPanel:
    """Point-in-time aligned monthly modeling panel and metadata."""

    panel: pd.DataFrame
    pit_levels: pd.DataFrame
    feature_cols: tuple[str, ...]
    target_cols: tuple[str, ...]
    sector_cols: tuple[str, ...]


def load_release_lags_config(path: Path | str) -> ReleaseLagsConfig:
    """Load and validate `configs/release_lags.yaml`."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    raw_series = payload.get("series")
    if not isinstance(raw_series, dict) or not raw_series:
        raise ValueError(f"{config_path}: expected non-empty mapping under 'series'")

    specs: dict[str, ReleaseLagSpec] = {}
    for series_id, entry in raw_series.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{config_path}: entry for {series_id!r} must be a mapping")
        specs[str(series_id)] = ReleaseLagSpec(
            series_id=str(series_id),
            region=str(entry.get("region", "")),
            frequency=str(entry["frequency"]),
            lag_days=int(entry["lag_days"]),
            lag_unit=str(entry["lag_unit"]),
            transform=str(entry["transform"]),
            source=str(entry.get("source", "")),
            description=str(entry.get("description", "")),
        )
    return ReleaseLagsConfig(series=specs)


def load_experiment_config(path: Path | str) -> ExperimentConfig:
    """Load and validate `configs/experiment.yaml`."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    exp = payload["experiment"]
    data = payload["data"]
    wf = payload["walk_forward"]
    fs = payload["feature_selection"]
    port = payload["portfolio"]

    return ExperimentConfig(
        name=str(exp["name"]),
        seed=int(exp["seed"]),
        start_date=str(exp["start_date"]),
        end_date=str(exp["end_date"]),
        data=DataConfig(
            release_lags_config=str(data["release_lags_config"]),
            raw_macro_dir=str(data["raw_macro_dir"]),
            sector_returns_path=str(data["sector_returns_path"]),
            processed_panel_path=str(data["processed_panel_path"]),
            rebalance_freq=str(data["rebalance_freq"]),
            benchmark_col=str(data["benchmark_col"]),
            risk_free_col=str(data["risk_free_col"]),
            sectors=tuple(str(s) for s in data["sectors"]),
        ),
        walk_forward=WalkForwardConfig(
            min_train_months=int(wf["min_train_months"]),
            rolling_window=int(wf["rolling_window"]),
            window_type=str(wf["window_type"]),
            rebalance_freq=str(wf["rebalance_freq"]),
            prediction_horizon_months=int(wf["prediction_horizon_months"]),
        ),
        feature_selection=FeatureSelectionConfig(
            method=str(fs["method"]),
            top_k_features=int(fs["top_k_features"]),
            rf_n_estimators=int(fs["rf_n_estimators"]),
            rf_max_depth=int(fs["rf_max_depth"]),
        ),
        portfolio=PortfolioConfig(
            long_only=bool(port["long_only"]),
            max_sector_weight=float(port["max_sector_weight"]),
            min_cash_weight=float(port["min_cash_weight"]),
            max_cash_weight=float(port["max_cash_weight"]),
            risk_aversion=float(port["risk_aversion"]),
            turnover_penalty_l1=float(port["turnover_penalty_l1"]),
            covariance_estimator=str(port["covariance_estimator"]),
            tc_bps=int(port["tc_bps"]),
            tc_sensitivity_bps=tuple(int(x) for x in port.get("tc_sensitivity_bps", ())),
        ),
        raw=payload,
    )
