# AIxTech Crypto Trading System v200-Enhanced

> Enhanced paper-only automated cryptocurrency trading information system with advanced multi-factor adaptive strategies per asset class, refined indicators (TRIX proxy, DPO proxy, enhanced MFI, VWAP proxy, better multi-horizon confluence with EMA, adaptive asset-class weighting), advanced anomaly detection, and strengthened zero-trust cyber/data security architecture. Research and educational purposes only. Builds on v199 and prior + modular patterns from zeekiankok92.

**Disclaimer:** No live order execution, no withdrawal permissions, no financial advice. Cryptocurrency trading involves substantial risk of loss. This is a paper-only information and signal system.

## Overview
Further enhancements over v199:

- Added TRIX (Triple Exponential Average) proxy for smoothed momentum
- Added Detrended Price Oscillator (DPO) proxy for cycle detection
- Enhanced Money Flow Index (MFI) integration for volume-weighted momentum
- Added VWAP (Volume Weighted Average Price) proxy for fair value reference
- Refined multi-horizon trend confluence with EMA overlays and adaptive weighting per asset class
- Improved anomaly detection incorporating new indicators (TRIX, DPO, MFI, VWAP divergence)
- Strengthened zero-trust security: expanded secret redaction (more AI models, wallet formats, L2s, perps, modular chains), refined AuditLog key rotation (every 4 events) with version tracking, enhanced input validation and sanitization
- Synthetic data mode by default for CI and safe development
- Modular structure for extensibility

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m crypto_trading demo
PYTHONPATH=src python -m crypto_trading demo --asset-class defi
PYTHONPATH=src python -m crypto_trading demo --asset-class perp
PYTHONPATH=src python -m crypto_trading demo --asset-class layer2
PYTHONPATH=src python -m crypto_trading demo --asset-class meme
PYTHONPATH=src python -m crypto_trading demo --asset-class high_vol
```

## Architecture
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Strategies
See [docs/trading-strategies.md](docs/trading-strategies.md).

## Security
See [SECURITY.md](SECURITY.md).

## Licence
MIT
