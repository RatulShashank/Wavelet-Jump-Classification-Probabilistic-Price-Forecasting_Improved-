# Wavelet Jump Classification & Probabilistic Price Forecasting
### BTCUSDT Perpetual Futures — Research Notebook v2 (Improved)

---

## Background & Motivation

This project is the second iteration of a research pipeline for predicting short-term price direction on BTCUSDT perpetual futures after large price jumps. The first pipeline (`01_research_pipeline.ipynb`) established the foundational stack — jump detection, wavelet scattering, HMM regimes, CVD features, and a LightGBM classifier — but produced poor predictive results. The core problem with the earlier version was that it treated all price jumps the same, feeding a generic feature set into a 5-class outcome classifier without distinguishing *why* the jump happened. This led to a noisy, underpowered model with no meaningful edge.

This improved version addresses that root cause directly: **before predicting where price goes, it first classifies what kind of jump occurred**, using wavelet shape analysis to separate endogenous, exogenous, and anticipatory events. The hypothesis is that jump type strongly constrains the likely outcome — exogenous jumps tend to continue, endogenous jumps tend to mean-revert — and that a model built on top of this classification layer will have a cleaner, more exploitable signal.

---

## What This Notebook Does

The notebook is a self-contained research pipeline that:

1. Loads 1-minute BTCUSDT kline data and funding rates from Binance CSVs
2. Detects statistically unusual price jumps using a seasonality-adjusted z-score
3. Classifies each jump as endogenous, exogenous, or anticipatory using wavelet shape features
4. Builds an HMM-based macro regime label on daily data
5. Engineers a 47-feature matrix per jump combining wavelet coefficients, CVD slope, volume profile, and funding rate
6. Trains a LightGBM classifier to predict the 60-bar forward return bucket
7. Adds a Random Forest uncertainty layer that gates signals based on regime and confidence agreement
8. Reports calibration and Brier scores on a held-out 2025 validation set

---

## The Jump Classification Framework

The central idea is that not all price jumps are the same event:

| Jump Type | What It Means | Expected Outcome |
|---|---|---|
| **Endogenous** (58%) | Volatility built up internally before the jump — price was coiling | Mean reversion or mild continuation |
| **Exogenous** (39%) | Sudden external shock — news, liquidation cascade | Stronger directional continuation |
| **Anticipatory** (3%) | Smart money pre-positioning before the event | Trend confirmation, rare |

Classification is done by rules applied to wavelet features extracted from the 30 bars before the jump:

- `pre_post_vol_ratio < 1.5` and `scat_asym < 0.15` → **endogenous** (volatility front-loaded, wavelet asymmetry absent)
- `vol_buildup_ratio < 0.8` and `trend_alignment > 0.55` → **anticipatory** (low buildup, strong prior trend)
- Everything else → **exogenous**

---

## Data

| Field | Value |
|---|---|
| Symbol | BTCUSDT Perpetual Futures |
| Bar size | 1 minute |
| Training period | 2022-01-01 to 2024-12-31 |
| Validation period | 2025-01-01 to 2025-12-31 |
| Total bars loaded | 2,103,840 |
| Funding rate entries | 4,383 |
| Source | Binance CSV exports |

**Data paths (Colab/Kaggle):**
- Klines: `/content/Market Data/*.csv`
- Funding: `/content/Funding Rate/**/*.csv`

---

## Jump Detection

- Method: Rolling z-score of log returns, scaled by intraday seasonality factor per hour
- Threshold: `2.0σ` above the hour-adjusted baseline
- Cluster filter: Jumps within 10 bars of each other are collapsed to one event
- Result: **63,949 jumps detected** across the full dataset (~43/day)

> Note: The detection rate is relatively high. The 2σ threshold is permissive by design to avoid missing real events, but downstream gating (regime filter + confidence gate) removes the majority of these before any signal is acted on.

---

## Feature Engineering

47 features are built per jump from the 30-bar pre-jump window and 2-bar post-jump window:

**Wavelet features (29)**
- Complex Morlet wavelet (`cmor1.5-1.0`) CWT real and imaginary coefficients at scales j=1..6
- Scattering asymmetry (`scat_asym`): mean imaginary part across scales — negative when pre-jump volatility dominates (endogenous), positive when post-jump dominates (exogenous)
- Volatility shape: quarter-by-quarter std ratios (`vol_q1_q4_ratio`, `vol_accel_midpoint`, `vol_convexity`)
- `pre_post_vol_ratio`: raw volatility before vs after the jump bar
- `vol_buildup_ratio`: whether volatility was accelerating into the jump
- `trend_alignment`: proportion of bars trending in jump direction

**Microstructure features**
- CVD slope (cumulative volume delta trend)
- CVD divergence from price (sign disagreement)
- Funding rate at jump time
- Volume relative to rolling mean
- Delta ratio (buy vs sell pressure)
- Micro regime score (Efficiency Ratio-based: trending / exhaustion / balanced)

**Macro regime**
- HMM state (0 = quiet, 1 = elevated/trending) mapped from daily data

---

## Market Regime (HMM)

A 2-state Gaussian HMM is fitted on daily data using 4 features: realized volatility (20-day), log return, 5-day momentum, and funding rate.

| State | Days | Interpretation |
|---|---|---|
| 0 | 1,097 | Low volatility, balanced market |
| 1 | 344 | Elevated volatility, trending/stressed |

HMM converged in 46 iterations. State 1 covers roughly 24% of days — consistent with BTC's historical regime distribution.

---

## Model Stack

### Layer 1 — LightGBM Outcome Classifier
Predicts 5-bucket 60-bar forward return:

| Bucket | Return Threshold |
|---|---|
| `strong_up` | ≥ +0.493% |
| `mild_up` | ≥ +0.112% |
| `flat` | ≥ −0.131% |
| `mild_down` | ≥ −0.512% |
| `strong_down` | below −0.512% |

Train: 47,440 jumps (2022–2024) | Validation: 16,445 jumps (2025)

### Layer 2 — Random Forest Jump Type Classifier
3-class RF (endogenous / exogenous / anticipatory) trained on the same feature set. Used as a consistency gate: signal is only kept when the RF's predicted jump type is *consistent* with LightGBM's predicted outcome direction:

- RF predicts **exogenous** + LightGBM predicts `strong_up` or `strong_down` → consistent → keep
- RF predicts **endogenous** + LightGBM predicts `mild_up`, `mild_down`, or `flat` → consistent → keep
- Disagreement → discard

---

## Validation Results

### Overall Performance

| Metric | Value |
|---|---|
| Validation Brier Score (all signals) | **0.1462** |
| Validation Brier Score (filtered signals) | **0.1333** |
| Signals passing final gate | **5.2%** (≈855 of 16,445) |

Random guess baseline on 5 classes ≈ 0.16. The model beats this baseline on all signals and improves further after gating.

### Per-Class Calibration

| Class | Brier Score | ECE | Result |
|---|---|---|---|
| `flat` | 0.2211 | 0.0397 | ❌ FAIL |
| `mild_down` | 0.1771 | 0.1240 | ✅ PASS |
| `mild_up` | 0.1932 | 0.1140 | ✅ PASS |
| `strong_down` | 0.0686 | 0.1154 | ✅ PASS |
| `strong_up` | 0.0710 | 0.1039 | ✅ PASS |

**Strong directional classes are well-predicted.** The `flat` class fails consistently — the model has no ability to identify when nothing will happen.

### Confidence Calibration

| Confidence Band | Predicted | Actual | Deviation |
|---|---|---|---|
| 40–50% | 45.5% | 47.1% | 1.6% ✅ |
| 50–60% | 52.2% | 52.9% | 0.7% ✅ |
| 60–70% | 65.5% | 63.9% | 1.6% ✅ |

All bands pass. When the model says it's 52% confident, it's right ~53% of the time. **The probability estimates are honest**, which is a prerequisite for Kelly-style position sizing. Note: the model never exceeds ~70% confidence, so no high-conviction bucket exists yet.

---

## Key Findings vs Previous Version

| Dimension | Previous (`01_research_pipeline`) | This Version |
|---|---|---|
| Jump treatment | All jumps treated uniformly | Classified by type before modelling |
| Jump type labels | None | Endogenous / Exogenous / Anticipatory |
| Feature count | 43 | 47 |
| Calibration | Not evaluated | Honest across all confidence bands |
| Strong directional Brier | Not isolated | 0.069–0.071 (best-in-class) |
| Signal gate | Regime only | Regime + RF/LightGBM consistency check |
| Signals passing gate | ~20% | 5.2% (tighter, higher quality) |
| Flat class | Not separated | Still fails — known limitation |

**The core improvement is structural, not incremental.** By inserting a jump classification layer before outcome prediction, the model gains a meaningful prior that constrains predictions toward plausible outcomes per jump type. The calibration improvement and strong directional class performance are direct consequences of this.

---

## Known Limitations & Next Steps

**Limitations**
- `flat` class is unpredictable (Brier 0.22) — model should probably abstain on flat predictions entirely rather than output them
- Anticipatory class is only 3% of jumps — too rare to be a reliable signal category
- 63,949 detected jumps (~43/day) feels high — tightening the detection threshold or adding a minimum body size filter may improve precision
- Model confidence caps at ~70% — no high-conviction signals exist in current form
- No transaction cost modelling — the 5.2% pass rate gives ~855 signals in validation; actual tradeable subset after spread/slippage modelling will be smaller

**Suggested next steps**
1. Restrict live signals to `strong_up` / `strong_down` predictions only, discard `flat` entirely
2. Tighten jump detection threshold to 2.5–3σ and add minimum candle body size filter
3. Backtest the 855 filtered signals end-to-end with commission and slippage to find true realized RR
4. Investigate whether exogenous jumps in HMM State 1 outperform endogenous jumps — the regime × type interaction may be the cleanest sub-segment
5. Add liquidation data and OI delta as features — these are the most direct signal of exogenous shocks

---

## Setup & Dependencies

```bash
pip install hmmlearn lightgbm scipy pywavelets scikit-learn tqdm pandas numpy matplotlib seaborn
```

```
Python 3.10+
Google Colab / Kaggle (GPU not required)
```

**Data required before running:**
- `/content/Market Data/` — BTCUSDT 1-minute kline CSVs from Binance
- `/content/Funding Rate/` — BTCUSDT funding rate CSVs from Binance

---

## File Structure

```
Wavelet_Jump_Research_improved.ipynb   # Main research notebook (this file)
README.md        # This document
```
