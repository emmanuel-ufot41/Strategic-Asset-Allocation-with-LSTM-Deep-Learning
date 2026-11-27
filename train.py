"""Train + evaluate. `python train.py` (full) or `python train.py --skip-eval` (production refit only)."""
import argparse, json, datetime as dt
import numpy as np, pandas as pd
import core
from core import TICKERS, ART

ap = argparse.ArgumentParser()
ap.add_argument("--models", type=int, default=5)
ap.add_argument("--skip-eval", action="store_true")
ap.add_argument("--beta", type=float, default=1.0)
a = ap.parse_args()
px = core.load_prices()
ART.mkdir(exist_ok=True)
metrics = {}

if not a.skip_eval:
    # ---- honest evaluation: fit on <=2017, test on 2018-2022 (never used for tuning)
    ds = core.build_dataset(px, "cum25")
    models = core.train_ensemble(ds, n_models=a.models)
    pva = core.ens_predict(models, ds["X"][ds["va"]], ds)
    shrink = core.fit_shrinkage(pva, ds["y"][ds["va"]], ds["y_mu"])
    raw = core.ens_predict(models, ds["X"][ds["te"]], ds)
    pred = ds["y_mu"] + shrink * (raw - ds["y_mu"])
    yte, dates = ds["y"][ds["te"]], ds["dates"][ds["te"]]
    metrics["regression"] = core.reg_metrics(yte, pred, ds["y_mu"])
    metrics["shrinkage"] = dict(zip(TICKERS, shrink.tolist()))
    pd.DataFrame(np.hstack([pred, yte]), index=dates,
                 columns=[f"pred_{t}" for t in TICKERS] + [f"actual_{t}" for t in TICKERS]
                 ).to_csv(ART / "test_predictions.csv")
    curves, kp = {}, {}
    for name, strat in [("LSTM tilt (long-only)", "tilt"), ("Risk parity", "riskparity"),
                        ("Equal weight", "equal"), ("Original long/short", "longshort")]:
        r, W = core.backtest(px, dates, pred, a.beta, strat)
        curves[name] = r; kp[name] = core.kpis(r)
        if strat == "tilt": W.to_csv(ART / "weights_history.csv")
    pd.DataFrame(curves).to_csv(ART / "backtest.csv")
    metrics["kpis"] = kp

# ---- production refit on all data up to the latest date
ds = core.build_dataset(px, "cum25", train_end=px.index[-1])
models = core.train_ensemble(ds, n_models=a.models)
pva = core.ens_predict(models, ds["X"][ds["va"]], ds)
shrink_p = core.fit_shrinkage(pva, ds["y"][ds["va"]], ds["y_mu"])
for old in ART.glob("model_*.keras"): old.unlink()
for i, m in enumerate(models): m.save(ART / f"model_{i}.keras")
meta = dict(scaler_mean=ds["scaler"].mean_.tolist(), scaler_scale=ds["scaler"].scale_.tolist(),
            y_mu=ds["y_mu"].tolist(), y_sd=ds["y_sd"].tolist(), shrink=shrink_p.tolist(),
            features=list(ds["F"].columns), data_end=str(px.index[-1].date()),
            trained_at=dt.datetime.utcnow().isoformat(timespec="seconds") + "Z", n_models=a.models)
(ART / "meta.json").write_text(json.dumps(meta, indent=1))
if metrics:
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=1))
print("saved artifacts ->", ART)
