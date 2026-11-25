"""Data ingestion and processing layer for VNQuant."""

from src.data.data_loader import (
    FundamentalData,
    MarketData,
    RealisticSyntheticMarketGenerator,
    load_dataset,
)
from src.data.pit_builder import (
    align_macro_pit,
    apply_stationarity_transforms,
    build_pit_panel,
    build_pit_panel_from_files,
    compute_available_dates,
    load_raw_macro_dir,
    load_raw_macro_long_csv,
    normalize_period_end,
    prepare_sector_returns,
)
from src.data.provider import load_price_matrix, split_train_test
from src.data.schemas import (
    DataConfig,
    ExperimentConfig,
    FeatureSelectionConfig,
    PITPanel,
    PortfolioConfig,
    ReleaseLagSpec,
    ReleaseLagsConfig,
    WalkForwardConfig,
    load_experiment_config,
    load_release_lags_config,
    normalize_pandas_freq,
)
from src.data.synthetic import (
    DEFAULT_SECTORS,
    SyntheticDataset,
    generate_synthetic_dataset,
    write_synthetic_dataset,
)

__all__ = [
    "load_price_matrix",
    "split_train_test",
    "FundamentalData",
    "MarketData",
    "RealisticSyntheticMarketGenerator",
    "load_dataset",
    "ReleaseLagSpec",
    "ReleaseLagsConfig",
    "DataConfig",
    "WalkForwardConfig",
    "FeatureSelectionConfig",
    "PortfolioConfig",
    "ExperimentConfig",
    "PITPanel",
    "normalize_pandas_freq",
    "load_release_lags_config",
    "load_experiment_config",
    "normalize_period_end",
    "compute_available_dates",
    "align_macro_pit",
    "apply_stationarity_transforms",
    "prepare_sector_returns",
    "build_pit_panel",
    "load_raw_macro_dir",
    "load_raw_macro_long_csv",
    "build_pit_panel_from_files",
    "DEFAULT_SECTORS",
    "SyntheticDataset",
    "generate_synthetic_dataset",
    "write_synthetic_dataset",
]
