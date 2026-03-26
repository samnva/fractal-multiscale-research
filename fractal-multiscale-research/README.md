# fractal-multiscale-research

A GitHub-ready research repository for developing, validating, and productionizing a multi-horizon / scale-structure trading stack.

## Purpose

This repo is designed to answer one question:

> Do multi-scale structure features materially improve signal routing, risk control, and execution after transaction costs?

## Repository map

```text
src/
  data_pipeline.py
  features.py
  labels.py
  backtest.py
  evaluation.py
  config.py
config/
  research_config.yaml
notebooks/
  01_data_audit.ipynb
  02_feature_validation.ipynb
  03_baseline_backtests.ipynb
  04_regime_router.ipynb
  05_robustness_checks.ipynb
tests/
  test_features.py
  test_backtest.py
.github/workflows/
  ci.yml
docs/
  roadmap.md
  experiment_log_template.md
scripts/
  run_backtest.py
```

## Research process

1. Audit raw data quality.
2. Build multi-horizon features.
3. Validate feature stationarity / drift.
4. Run baseline unconditional strategy.
5. Add regime routing.
6. Add noise filters.
7. Add risk overlays.
8. Run walk-forward OOS and parameter stability checks.
9. Port only surviving logic into QuantConnect Lean.
