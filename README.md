# Strategic Asset Allocation with LSTM Deep Learning

MScFE 642 – Deep Learning for Finance · Group Work Project 2

An end-to-end project that uses LSTM neural networks to forecast 25-day returns for three ETFs (**SPY** equities, **GLD** gold, **DBO** crude oil), turns the forecasts into portfolio weights, backtests the result out-of-sample, and serves everything through a **FastAPI** service and a **Streamlit** dashboard with an automated data/model refresh pipeline.

> **Headline finding.** Daily and monthly ETF returns are very hard to predict. The improved model brings prediction error close to the "predict the average" benchmark, but it does **not** show reliable predictive skill, and the LSTM-tilted portfolio does not beat a plain risk-parity portfolio. The gains over the original long/short strategy come from sensible portfolio construction, not from forecasting power. This is a research prototype, not investment advice.

---

## Table of contents
1. [Project overview](#1-project-overview)
2. [Repository structure](#2-repository-structure)
3. [Data](#3-data)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Issues found in the original notebook](#6-issues-found-in-the-original-notebook)
7. [Installation and running](#7-installation-and-running)
8. [FastAPI reference](#8-fastapi-reference)
9. [Streamlit dashboard](#9-streamlit-dashboard)
10. [Automating the data flow](#10-automating-the-data-flow)
11. [Deployment options](#11-deployment-options)
12. [Limitations and next steps](#12-limitations-and-next-steps)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Project overview

**Question.** Can a deep-learning model identify the best mix of asset classes (equity, gold, oil) to hold over the next 25 trading days?

**Pipeline.**

```
Yahoo Finance prices ──> features ──> LSTM ensemble ──> 25-day return forecasts
                                                              │
                              risk-parity base weights ───────┤
                                                              ▼
                              tilted long-only allocation ──> backtest + KPIs
                                                              │
                                        FastAPI  ◄────────────┴────────►  Streamlit
```

**Original work (notebook).** One LSTM(50) per ETF, trained on that ETF's daily returns only, predicting the return on the single day t+25. Strategy: long the asset with the highest forecast, short the lowest.

**This version.** Richer features, a more suitable target, a regularised multi-seed ensemble, leakage-safe validation, a long-only risk-aware allocation rule, transaction costs, and a deployable service.

## 2. Repository structure

```
alloc/
├── core.py                 # data loading, features, targets, LSTM, ensemble, allocation, backtest, KPIs
├── train.py                # honest 2018-22 evaluation + production refit; writes artifacts/
├── api.py                  # FastAPI service
├── app.py                  # Streamlit dashboard
├── pipeline/
│   └── refresh.py          # download -> validate -> merge -> retrain-if-stale
├── data/
│   └── prices.csv          # OHLCV for SPY, GLD, DBO (2007-05-01 to 2022-12-29 in this repo)
├── artifacts/
│   ├── model_0..4.keras    # production ensemble (trained on all data in prices.csv)
│   ├── meta.json           # scaler, target scaling, shrinkage, training date
│   ├── metrics.json        # out-of-sample regression metrics and strategy KPIs
│   ├── test_predictions.csv, backtest.csv, weights_history.csv
├── .github/workflows/refresh.yml   # scheduled refresh
├── Dockerfile, docker-compose.yml
└── requirements.txt
```

Suggested additions when you publish: put the original notebook in `notebooks/` and the report in `docs/`.

## 3. Data

- **Source:** Yahoo Finance via `yfinance`. Daily open, high, low, close, volume.
- **Assets:** SPY (SPDR S&P 500 ETF), GLD (SPDR Gold Shares), DBO (Invesco DB Oil Fund).
- **Training sample:** 2007-05-01 to 2017-12-31 (DBO began trading in May 2007).
- **Test sample:** 2018-01-01 to 2022-12-30. It is used **only** for final evaluation, never for tuning.
- **Storage format:** `data/prices.csv` with flat columns such as `Close_SPY`, `High_GLD`, `Volume_DBO`.
- The loader `core.read_yahoo_csv` reads the original multi-header yfinance CSV files if you want to rebuild `prices.csv`.

## 4. Methodology

### 4.1 Features (18 per day)
For each asset: daily log return, 5-day and 20-day cumulative return (momentum), 20-day return volatility, intraday range `(high - low) / close`, and a 60-day volume z-score. Each sample is a **60-trading-day window** of these features. Features are standardised using statistics from the training period only.

### 4.2 Targets
Two targets were evaluated:

| Target | Definition | Why |
|---|---|---|
| `day25` | Return on the single day t+25 | Matches the original notebook, used for like-for-like comparison |
| `cum25` | Simple return from t to t+25 | What an allocator actually earns by holding for the rebalance period; used in the deployed model |

### 4.3 Model
- Input `(60, 18)` → `LSTM(32, dropout 0.2, L2 1e-4)` → `Dropout(0.2)` → `Dense(16, ReLU)` → `Dense(3)` (one output per asset).
- Adam optimiser (learning rate 1e-3, gradient clipping), MSE loss, batch 64, up to 80 epochs with early stopping (patience 8) on a validation block.
- **Ensemble of 5 models** with different random seeds, averaged. This reduces variance, which is the main source of excess MSE for weak-signal problems.
- **Shrinkage:** predictions are pulled toward the training mean by a per-asset factor in [0, 1] fitted on the validation block. When the signal is weak, shrinking lowers MSE.

### 4.4 Leakage control
- Chronological split: train, then validation (last 20% of training samples), then test.
- **Purge gap:** training samples whose 25-day target window would extend past the split date are removed, and a 25-day gap separates train from validation. Without this, overlapping targets leak future information.
- Scalers, target statistics and shrinkage are fitted on training/validation data only.

### 4.5 Allocation rule
Long-only weights, fully invested:

```
score_i  = predicted_25d_return_i / (daily_vol_i * sqrt(25))
weight_i ∝ (1 / daily_vol_i) * exp(beta * clip(score_i, -3, 3))
```

- `beta = 0` gives pure **risk parity** (inverse-volatility).
- Higher `beta` leans harder on the LSTM forecasts. The dashboard exposes it as a slider; the default is 1.0 and was not tuned on the test set.

### 4.6 Backtest
- Rebalance every 25 trading days using forecasts available at the rebalance date.
- Daily returns use constant weights within each period; **5 bps one-way transaction cost** on turnover.
- Benchmarks: equal weight, risk parity, and the original long-short rule (long highest forecast, short lowest, 50% each).

### 4.7 Metrics
- **MSE / RMSE** of forecasts.
- **Skill vs mean** = `1 - MSE / MSE(train-mean predictor)`. This is an out-of-sample R² against a fixed benchmark. Positive means better than predicting the average.
- **IC** (correlation between forecast and outcome) and **directional accuracy** versus the base rate of up-moves.
- Strategy KPIs: annualised return and volatility, Sharpe (risk-free = 0), Sortino, maximum drawdown, Calmar, cumulative return, hit rate.

## 5. Results

All numbers below are out-of-sample on 2018-2022 (1,233 daily forecast dates). The original model was re-run inside the same split so the comparison is like-for-like; it reproduces the notebook's MSE values.

### 5.1 Original target (return on day t+25)

| | SPY | GLD | DBO |
|---|---|---|---|
| MSE, original LSTM | 0.00019 | 0.00009 | 0.00049 |
| MSE, improved ensemble | 0.00019 | 0.00008 | 0.00047 |
| R² (sklearn), original | -0.007 | -0.034 | -0.032 |
| R² (sklearn), improved | ≈ 0.000 | -0.002 | +0.003 |

The improvement is small because this target is almost pure noise: even the original model was within about 1-3% of the best possible (predict-the-mean) error.

### 5.2 Deployed target (25-day return)

| | SPY | GLD | DBO |
|---|---|---|---|
| MSE, original-style univariate LSTM | 0.00367 | 0.00173 | 0.01127 |
| MSE, improved ensemble | 0.00355 | 0.00175 | 0.01143 |
| MSE of "predict the mean" | 0.00355 | 0.00168 | 0.01162 |
| Skill vs mean, improved | 0.0% | -4.0% | +1.6% |
| Correlation (IC), improved | 0.00 | -0.02 | +0.26 |

Honest reading: the improved ensemble is better than the original-style model for SPY, slightly worse for GLD and DBO on MSE, and never meaningfully better than predicting the mean. DBO shows the only hint of signal (IC ≈ 0.26), but 25-day windows overlap heavily, so the 2018-22 test contains only about 49 independent periods and this should not be over-interpreted.

### 5.3 Strategy backtest (with 5 bps costs)

| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown | Cumulative |
|---|---|---|---|---|---|
| LSTM tilt, long-only (β=1) | 9.8% | 13.7% | 0.72 | -22.5% | 53.9% |
| Risk parity | 10.2% | 14.0% | 0.73 | -22.0% | 56.5% |
| Equal weight | 12.1% | 16.8% | 0.72 | -28.7% | 67.8% |
| Original long/short rule | -3.5% | 16.9% | -0.21 | -45.6% | -21.4% |

Takeaways: the LSTM tilt adds nothing over risk parity; the long-only, volatility-aware construction is what removes most of the original strategy's losses and drawdown.

## 6. Issues found in the original notebook

1. `prediction_dates` is built with `pd.date_range`, which produces calendar days (including weekends), so forecasts are misaligned with trading-day returns; the start index is also off by one.
2. The strategy applies the first-day forecast of a day-t+25 return to the *next* 25 days (a timing mismatch).
3. Cell 117 labels single-output `mse_test` as the multi-output out-of-sample result.
4. The markdown summaries contradict each other (22.5% return / Sharpe 1.09 in one cell; 1.18% / 0.067 in others).
5. The report states a 2001 training start, but the data begin on 2007-05-01.
6. MSE is called "MAE" in one description.

## 7. Installation and running

Requirements: **Python 3.10-3.12 (64-bit)**. TensorFlow does not yet support newer versions.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv venv
# macOS/Linux:   source venv/bin/activate
# Windows (PS):  venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, if `tensorflow-cpu` cannot be found, change the first line of `requirements.txt` to `tensorflow>=2.16`.

**Train (optional; trained models are already in `artifacts/`):**
```bash
python train.py            # ~5 min on CPU: evaluation + production refit
python train.py --skip-eval  # production refit only
```

**Run the API:**
```bash
uvicorn api:app --port 8000
# docs: http://localhost:8000/docs
```

**Run the dashboard (second terminal):**
```bash
streamlit run app.py
# set API_URL=http://localhost:8000 (or use the sidebar toggle) to call the API
```

**Docker (both services):**
```bash
docker compose up --build   # API :8000, dashboard :8501
```

Use `localhost` or `127.0.0.1` in the browser, not `0.0.0.0`.

## 8. FastAPI reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Status, latest data date, model training time |
| GET / POST | `/predict` | Forecasts, volatility and recommended weights. Parameters: `beta` (0-5, default 1), `asof` (YYYY-MM-DD, default latest) |
| GET | `/kpis` | Out-of-sample regression metrics and strategy KPIs |
| GET | `/backtest` | Daily return series for each strategy |
| POST | `/refresh` | Pull new prices and reload. Requires header `X-API-Key` (set the `API_KEY` environment variable) |

Example:
```bash
curl "http://localhost:8000/predict?beta=1"
```
```json
{
  "asof": "2022-12-29",
  "horizon_days": 25,
  "predicted_return": {"SPY": 0.0092, "GLD": 0.0065, "DBO": 0.0127},
  "weights": {"SPY": 0.315, "GLD": 0.464, "DBO": 0.220}
}
```

Invalid inputs return clear errors (`422` for out-of-range `beta`, `400` for dates without enough history, `401` for a bad API key).

## 9. Streamlit dashboard

- **Sidebar:** as-of date, tilt strength (β), option to use the FastAPI backend, data freshness.
- **Recommendation:** weight and predicted 25-day return per asset, portfolio expected return, allocation donut, forecast bar chart.
- **Backtest KPIs:** annualised return, volatility, Sharpe, maximum drawdown, cumulative return, each compared with the equal-weight benchmark.
- **Charts:** cumulative return, drawdown, weight history for all strategies.
- **Model quality:** MSE vs the predict-the-mean benchmark, skill, IC, directional accuracy, and a predicted-vs-actual chart per asset.

## 10. Automating the data flow

**Implemented**
1. `pipeline/refresh.py` downloads recent prices, then **validates** them (rejects non-positive prices and single-day moves above 35%), merges and de-duplicates into `data/prices.csv`.
2. If the production model is older than 25 days (one rebalance period), it runs `train.py --skip-eval` to refit.
3. `.github/workflows/refresh.yml` runs this every weekday at 22:30 UTC (after the US close), commits updated `data/` and `artifacts/`, and can also be triggered manually. Enable Actions write permission under Settings → Actions → General → Workflow permissions.
4. `POST /refresh` allows an on-demand data pull.

**Recommended for production**
- Log every forecast and its realised outcome 25 days later; alert when rolling error exceeds the mean-predictor benchmark (model drift).
- Store prices in a database (Postgres or DuckDB) instead of CSV, and track models with MLflow or similar.
- Use a managed scheduler (Airflow, Prefect, cloud cron) and add monitoring/alerting for failed downloads.
- Use a more robust data provider if Yahoo rate-limits or changes its schema.

## 11. Deployment options

- **Streamlit Community Cloud:** connect the GitHub repo, set the main file to `app.py`. Keep `data/` and `artifacts/` committed.
- **FastAPI on Render, Railway, Fly.io or a VPS:** use the Dockerfile, or the start command `uvicorn api:app --host 0.0.0.0 --port $PORT`. Set `API_KEY`.
- **Connecting them:** set `API_URL` on the dashboard to the public API address.
- Models are small (about 120 KB each), so the repository stays lightweight, but TensorFlow itself is a large dependency (hundreds of MB).

## 12. Limitations and next steps

- Three assets and one test window (2018-2022, including the COVID crash and 2022 rate shock) is a narrow basis for conclusions.
- Returns are close to unpredictable; do not expect high R². A very high score usually signals leakage.
- Possible improvements: macro and cross-asset features (yields, VIX, dollar index), walk-forward retraining, alternative models (GRU, Transformer, gradient boosting), probabilistic or volatility forecasting, covariance-aware optimisation, and statistical significance tests (e.g. Diebold-Mariano) on forecast improvements.
- Backtests ignore slippage, taxes and capacity.

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `Python was not found` (Windows) | Install Python 3.12 (64-bit) from python.org with "Add to PATH"; disable the Store alias |
| `Could not find a version ... tensorflow-cpu` | Use 64-bit Python 3.10-3.12, upgrade pip, or change to `tensorflow>=2.16` |
| `Got unexpected extra argument (app)` | Write `api:app` with no spaces |
| oneDNN / GPU warnings | Harmless; set `TF_ENABLE_ONEDNN_OPTS=0` to hide the first |
| `ERR_ADDRESS_INVALID` | Browse to `http://localhost:8000/docs`, not `0.0.0.0` |
| Dashboard cannot reach API | Start the API first and check `/health` |

## Disclaimer
Educational research project. Nothing here is investment advice; past performance, including backtests, does not guarantee future results.
