"""Streamlit dashboard.  Run:  streamlit run app.py   (set API_URL to use the FastAPI backend)"""
import os, json
import numpy as np, pandas as pd, requests
import plotly.express as px_
import plotly.graph_objects as go
import streamlit as st
import core
from core import TICKERS

st.set_page_config(page_title="Strategic Asset Allocation · LSTM", layout="wide")
COL = {"SPY": "#2E6FBA", "GLD": "#D9A441", "DBO": "#4B4B4B"}


@st.cache_resource
def get_predictor():
    return core.Predictor()


@st.cache_data(ttl=3600)
def get_prices():
    return core.load_prices()


@st.cache_data
def get_art():
    m = json.loads((core.ART / "metrics.json").read_text())
    tp = pd.read_csv(core.ART / "test_predictions.csv", index_col=0, parse_dates=True)
    return m, tp


prices, (metrics, tp) = get_prices(), get_art()
api = os.environ.get("API_URL", "")

with st.sidebar:
    st.header("Controls")
    asof = st.date_input("As-of date", prices.index.max().date(),
                         min_value=prices.index[core.WINDOW + 70].date(),
                         max_value=prices.index.max().date())
    beta = st.slider("Tilt strength (β)", 0.0, 3.0, 1.0, 0.25,
                     help="0 = risk-parity. Higher = lean harder on the LSTM forecasts.")
    use_api = st.toggle("Use FastAPI backend", bool(api), help="Set API_URL env var, e.g. http://localhost:8000")
    api_url = st.text_input("API URL", api or "http://localhost:8000") if use_api else ""
    st.caption(f"Data through **{prices.index.max().date()}**")

# ---------------------------------------------------------------- forecast
if use_api:
    out = requests.get(f"{api_url}/predict", params=dict(beta=beta, asof=str(asof)), timeout=60).json()
else:
    out = get_predictor().forecast(prices, asof=str(asof), beta=beta)
pred = pd.Series(out["predicted_return"]); w = pd.Series(out["weights"])

st.title("Strategic Asset Allocation with LSTM")
st.caption(f"Forecast horizon **{out['horizon_days']} trading days** · as of **{out['asof']}** · "
           f"model trained {out['model_trained_at'][:10]} · source: {'FastAPI' if use_api else 'local model'}")

# ---- recommended allocation + predictions
c = st.columns(4)
for i, t in enumerate(TICKERS):
    c[i].metric(f"{t} · weight", f"{w[t]:.1%}", f"{pred[t]:+.2%} predicted 25d return")
c[3].metric("Portfolio expected 25d return", f"{(w * pred).sum():+.2%}")

L, R = st.columns([1, 2])
fig = go.Figure(go.Pie(labels=w.index, values=w.values, hole=.55, sort=False,
                       marker_colors=[COL[t] for t in w.index], textinfo="label+percent"))
fig.update_layout(title="Recommended allocation", height=330, margin=dict(t=50, b=0), showlegend=False)
L.plotly_chart(fig, width="stretch")
fig = go.Figure(go.Bar(x=pred.index, y=pred.values * 100, marker_color=[COL[t] for t in pred.index]))
fig.update_layout(title="LSTM predicted 25-day return (%)", height=330, margin=dict(t=50, b=0),
                  yaxis_title="%")
R.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- backtest KPIs
st.subheader("Out-of-sample backtest · 2018–2022 (model never saw this period)")
dates = tp.index
P = tp[[f"pred_{t}" for t in TICKERS]].values
curves, kp = {}, {}
for name, strat in [("LSTM tilt (long-only)", "tilt"), ("Risk parity", "riskparity"),
                    ("Equal weight", "equal"), ("Original long/short", "longshort")]:
    r, _ = core.backtest(prices, dates, P, beta, strat)
    curves[name], kp[name] = r, core.kpis(r)
me, bm = kp["LSTM tilt (long-only)"], kp["Equal weight"]
k = st.columns(5)
k[0].metric("Annualised return", f"{me['ann_return']:.1%}", f"{(me['ann_return']-bm['ann_return'])*100:+.1f} pp vs equal wt")
k[1].metric("Annualised volatility", f"{me['ann_vol']:.1%}", f"{(me['ann_vol']-bm['ann_vol'])*100:+.1f} pp", delta_color="inverse")
k[2].metric("Sharpe (rf=0)", f"{me['sharpe']:.2f}", f"{me['sharpe']-bm['sharpe']:+.2f}")
k[3].metric("Max drawdown", f"{me['max_drawdown']:.1%}", f"{(me['max_drawdown']-bm['max_drawdown'])*100:+.1f} pp")
k[4].metric("Cumulative return", f"{me['cum_return']:.1%}")

cum = pd.DataFrame({n: (1 + r).cumprod() - 1 for n, r in curves.items()})
fig = px_.line(cum * 100, title="Cumulative return (%)")
fig.update_layout(height=380, legend_title=None, yaxis_title="%")
st.plotly_chart(fig, width="stretch")
a, b = st.columns(2)
dd = pd.DataFrame({n: ((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1) * 100 for n, r in curves.items()})
a.plotly_chart(px_.line(dd, title="Drawdown (%)").update_layout(height=320, legend_title=None, showlegend=False), width="stretch")
_, W = core.backtest(prices, dates, P, beta, "tilt")
b.plotly_chart(px_.area(W * 100, title="Weight history (%)", color_discrete_map=COL).update_layout(height=320, legend_title=None), width="stretch")
st.dataframe(pd.DataFrame(kp).T.style.format({"ann_return": "{:.1%}", "ann_vol": "{:.1%}", "sharpe": "{:.2f}",
             "sortino": "{:.2f}", "max_drawdown": "{:.1%}", "cum_return": "{:.1%}", "calmar": "{:.2f}", "hit_rate": "{:.1%}"}),
             width="stretch")

# ---------------------------------------------------------------- model quality
st.subheader("Model quality · out-of-sample")
rm = pd.DataFrame(metrics["regression"]).T
st.dataframe(rm[["MSE", "MSE_mean_baseline", "skill_vs_mean", "IC", "directional_acc", "base_rate_up"]].rename(columns={
    "MSE_mean_baseline": "MSE of 'predict the mean'", "skill_vs_mean": "Skill vs mean (R²-style)",
    "IC": "Correlation (IC)", "directional_acc": "Direction hit-rate", "base_rate_up": "Base rate (% up)"}
    ).style.format("{:.5f}", subset=["MSE", "MSE of 'predict the mean'"]).format("{:.3f}", subset=["Skill vs mean (R²-style)", "Correlation (IC)"]).format("{:.1%}", subset=["Direction hit-rate", "Base rate (% up)"]),
    width="stretch")
t = st.selectbox("Predicted vs actual 25-day return", TICKERS)
fig = go.Figure([go.Scatter(x=tp.index, y=tp[f"actual_{t}"] * 100, name="Actual", line=dict(color="#999")),
                 go.Scatter(x=tp.index, y=tp[f"pred_{t}"] * 100, name="Predicted", line=dict(color=COL[t], width=2))])
fig.update_layout(height=320, yaxis_title="%", margin=dict(t=20))
st.plotly_chart(fig, width="stretch")
st.caption("Research prototype, not investment advice. Backtest uses 5 bps one-way costs and 25-day rebalancing.")
