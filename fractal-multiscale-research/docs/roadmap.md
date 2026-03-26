# Research roadmap translation

This repository operationalizes the uploaded roadmap into a practical research flow:
- Multi-horizon decomposition → `src/features.py`
- Regime detection from scale structure → `src/backtest.py`
- Multifractal risk placeholders / roughness proxies → `src/features.py`
- Wavelet-scale signal engineering proxy → `noise_intensity` feature and future notebook extension

## Immediate milestones
1. Replace CSV loader with futures data connector.
2. Add true wavelet decomposition notebook.
3. Add walk-forward optimizer.
4. Add state-conditioned performance attribution by symbol.
5. Port proven logic into Lean strategy branch.
