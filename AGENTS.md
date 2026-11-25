# Project: Regime-Aware Two-Stage Sector Rotation & Constrained Portfolio Optimization (Vietnam)

## Objective

Build a reproducible, publication-grade quantitative finance research codebase extending Karatas & Hirsa (2021, arXiv:2108.02838) for the Vietnamese equity market (HOSE/ICB sector indices + VN-Index). The pipeline combines:

1. Point-in-Time (PIT) Vietnam + Global macro dataset with strict publication lag alignment.
2. Stage 1: Rolling sector-specific feature selection via RFE + Random Forest.
3. Stage 2: Out-of-sample next-month sector return forecasting (Ridge, LightGBM, LSTM, GRU, Echo State Network).
4. Market Regime Layer: Expanding/rolling Hidden Markov Model (HMM) on VN-Index to modulate risk-on/risk-off exposure.
5. Constrained Portfolio Optimization: Long-only allocation with Ledoit-Wolf covariance shrinkage, L1 turnover penalty, CVaR/weight caps, and realistic Vietnam transaction costs.
6. Validation: Walk-forward backtest, Deflated Sharpe Ratio (DSR), Probability of Backtest Overfitting (PBO), Jobson-Korkie-Memmel test, and ablation studies.

## Non-Negotiable Quant Engineering Rules

1. **ZERO LOOK-AHEAD BIAS**:
   - Every macro series must be indexed by `available_date` (release date), NEVER `reference_period`. Enforce via `configs/release_lags.yaml`.
   - Stationarity transforms (diffs/pct_change), imputation, scalers, RFE, and hyperparameter tuning MUST be fit strictly inside each training window `[:t]`.
   - HMM state probabilities at time `t` MUST use **filtered probabilities** $P(S_t \mid \mathcal{F}_t)$ via the forward algorithm on data `[:t]`. NEVER use smoothed probabilities $P(S_t \mid \mathcal{F}_T)$ or full-sample Viterbi decoding.
2. **MANDATORY ANTI-LEAKAGE UNIT TEST**:
   - Every modeling/backtest module must pass a perturbation test: mutating all data for dates `> t` must yield bit-identical features, predictions, regime probabilities, and portfolio weights at date `t`.
3. **REPRODUCIBILITY & MODULARITY**:
   - All parameters (window sizes, transaction costs, model hyperparameters, seed) live in `configs/experiment.yaml`.
   - Pure functions + typed dataclasses; no business logic inside notebooks.
   - Deterministic seeds across `numpy`, `random`, `torch`, `sklearn`.
4. **VIETNAM MARKET MICROSTRUCTURE CONSTRAINTS**:
   - Long-only ($w_i \ge 0$), $\sum_{i} w_i + w_{\text{cash}} = 1$.
   - Explicit one-way transaction cost + slippage (default 25 bps, configurable for sensitivity analysis: 0, 15, 25, 40 bps).
   - Risk-free cash rate applied to $w_{\text{cash}}$.

## Directory Structure

- `configs/`: `release_lags.yaml`, `experiment.yaml`
- `src/data/`: loaders, schema validation, PIT alignment (`pit_builder.py`)
- `src/features/`: stationarity transforms, rolling RFE (`rfe_selector.py`)
- `src/models/`: `base.py`, `ridge.py`, `gbdt.py`, `deep.py` (LSTM/GRU), `esn.py`
- `src/regime/`: `hmm_regime.py` (expanding/rolling Gaussian HMM with forward-only filtering)
- `src/portfolio/`: `optimizer.py` (CVXPY Mean-Variance + L1 turnover + Ledoit-Wolf, CVaR option)
- `src/backtest/`: `engine.py`, `metrics.py` (Sharpe, Sortino, Calmar, MaxDD, Turnover, Fitness)
- `src/validation/`: `dsr.py` (Deflated Sharpe Ratio), `pbo.py` (CSCV), `stat_tests.py`, `ablation.py`
- `tests/`: unit tests + strict look-ahead invariance tests
