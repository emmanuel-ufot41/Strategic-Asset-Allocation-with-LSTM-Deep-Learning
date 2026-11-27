"""Shared logic: data, features, LSTM ensemble, allocation, backtest, KPIs."""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"
TICKERS = ["SPY", "GLD", "DBO"]
WINDOW = 60          # look-back (trading days)
HORIZON = 25         # forecast / rebalance horizon (trading days)
TRAIN_END = pd.Timestamp("2017-12-31")
COST_BPS = 5         # one-way transaction cost, basis points


# ----------------------------------------------------------------- data
def read_yahoo_csv(path) -> pd.DataFrame:
    """Read a yfinance multi-header CSV (like Train_dataset.csv) into flat columns."""
    df = pd.read_csv(path, header=[0, 1], index_col=0, skiprows=[2])
    df.index = pd.to_datetime(df.index)
    df.columns = [f"{f}_{t}" for f, t in df.columns]
    keep = [f"{f}_{t}" for f in ("Close", "High", "Low", "Volume") for t in TICKERS]
    return df[keep].sort_index()


def load_prices() -> pd.DataFrame:
    return pd.read_csv(DATA / "prices.csv", index_col=0, parse_dates=True).sort_index()


def download_prices(start="2007-05-01", end=None) -> pd.DataFrame:
    """Pull fresh OHLCV from Yahoo Finance (needs internet)."""
    import yfinance as yf
    raw = yf.download(TICKERS, start=start, end=end, auto_adjust=True, progress=False)
    raw.columns = [f"{f}_{t}" for f, t in raw.columns]
    keep = [f"{f}_{t}" for f in ("Close", "High", "Low", "Volume") for t in TICKERS]
    return raw[keep].dropna().sort_index()


# ------------------------------------------------------------- features
def make_features(px: pd.DataFrame) -> pd.DataFrame:
    cols = {}
    for t in TICKERS:
        c, h, l, v = px[f"Close_{t}"], px[f"High_{t}"], px[f"Low_{t}"], px[f"Volume_{t}"]
        r = np.log(c).diff()
        cols[f"ret1_{t}"] = r
        cols[f"mom5_{t}"] = r.rolling(5).sum()
        cols[f"mom20_{t}"] = r.rolling(20).sum()
        cols[f"vol20_{t}"] = r.rolling(20).std()
        cols[f"range_{t}"] = (h - l) / c
        lv = np.log1p(v)
        cols[f"volz_{t}"] = (lv - lv.rolling(60).mean()) / (lv.rolling(60).std() + 1e-9)
    return pd.DataFrame(cols).dropna()


def make_targets(px: pd.DataFrame, kind: str = "cum25") -> pd.DataFrame:
    """cum25: simple return from t to t+25 (what an allocator needs).
       day25: single-day return on day t+25 (the original notebook's target)."""
    out = {}
    for t in TICKERS:
        c = px[f"Close_{t}"]
        out[t] = (c.shift(-HORIZON) / c - 1) if kind == "cum25" else c.pct_change().shift(-HORIZON)
    return pd.DataFrame(out)


def windows(F: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """(n, f) -> (n-window+1, window, f); row i ends at position i+window-1."""
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(F, window, axis=0).transpose(0, 2, 1)


def build_dataset(px, kind="cum25", train_end=TRAIN_END):
    """Chronological, leakage-safe split. Returns dict with scaled X/y arrays + dates."""
    from sklearn.preprocessing import StandardScaler
    F = make_features(px)
    Y = make_targets(px, kind).reindex(F.index)
    dates = F.index[WINDOW - 1:]
    X = windows(F.values)
    y = Y.loc[dates].values
    ok = ~np.isnan(y).any(axis=1)
    pos = np.arange(len(dates))
    # purge: a training sample's target window must finish on/before train_end
    end_pos = np.searchsorted(F.index, F.index[pos + WINDOW - 1], side="left") + HORIZON
    tgt_date = np.array([F.index[min(p + HORIZON, len(F) - 1)] for p in pos + WINDOW - 1])
    is_train = ok & (tgt_date <= train_end) & (dates <= train_end)
    is_test = ok & (dates > train_end)
    tr_idx = np.where(is_train)[0]
    n_val = int(len(tr_idx) * 0.2)
    va_idx = tr_idx[-n_val:]
    tr_idx = tr_idx[: -n_val - HORIZON]          # gap so val targets don't overlap train
    te_idx = np.where(is_test)[0]
    sc = StandardScaler().fit(F.loc[F.index <= train_end].values)
    Xs = sc.transform(F.values)
    Xs = windows(Xs)
    y_mu, y_sd = y[tr_idx].mean(0), y[tr_idx].std(0)
    return dict(F=F, X=Xs, y=y, dates=dates, tr=tr_idx, va=va_idx, te=te_idx,
                scaler=sc, y_mu=y_mu, y_sd=y_sd)


# ---------------------------------------------------------------- model
def build_model(n_feat, n_out=len(TICKERS), units=32, dropout=0.2, lr=1e-3):
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers
    inp = keras.Input((WINDOW, n_feat))
    x = layers.LSTM(units, dropout=dropout, kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(16, activation="relu")(x)
    out = layers.Dense(n_out)(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(lr, clipnorm=1.0), loss="mse")
    return m


def train_ensemble(ds, n_models=5, epochs=80, batch=64, units=32, dropout=0.2, verbose=0):
    from tensorflow import keras
    Xtr, Xva = ds["X"][ds["tr"]], ds["X"][ds["va"]]
    ytr = (ds["y"][ds["tr"]] - ds["y_mu"]) / ds["y_sd"]
    yva = (ds["y"][ds["va"]] - ds["y_mu"]) / ds["y_sd"]
    models = []
    for s in range(n_models):
        keras.utils.set_random_seed(100 + s)
        m = build_model(Xtr.shape[2], units=units, dropout=dropout)
        m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch,
              verbose=verbose, callbacks=[keras.callbacks.EarlyStopping(
                  patience=8, restore_best_weights=True, monitor="val_loss")])
        models.append(m)
    return models


def ens_predict(models, X, ds):
    p = np.mean([m.predict(X, verbose=0) for m in models], axis=0)
    return p * ds["y_sd"] + ds["y_mu"]           # back to return units


def fit_shrinkage(pred_va, y_va, mu):
    """Per-asset slope in [0,1] that minimises validation MSE of mu + a*(pred-mu)."""
    a = []
    for j in range(pred_va.shape[1]):
        d = pred_va[:, j] - mu[j]
        a.append(float(np.clip(np.dot(d, y_va[:, j] - mu[j]) / (np.dot(d, d) + 1e-12), 0, 1)))
    return np.array(a)


# -------------------------------------------------------------- metrics
def reg_metrics(y, p, mu_train):
    out = {}
    for j, t in enumerate(TICKERS):
        mse = float(np.mean((y[:, j] - p[:, j]) ** 2))
        mse_mean = float(np.mean((y[:, j] - mu_train[j]) ** 2))
        out[t] = dict(MSE=mse, RMSE=mse ** .5, MSE_mean_baseline=mse_mean,
                      skill_vs_mean=1 - mse / mse_mean,
                      IC=float(np.corrcoef(y[:, j], p[:, j])[0, 1]) if np.std(p[:, j]) > 0 else 0.0,
                      directional_acc=float(np.mean(np.sign(p[:, j]) == np.sign(y[:, j]))),
                      base_rate_up=float(np.mean(y[:, j] > 0)))
    return out


# ----------------------------------------------------------- allocation
def allocation(pred, vol_daily, beta=1.0):
    """Long-only weights: inverse-vol (risk parity) base, tilted by predicted
    return per unit of 25d risk. beta=0 -> pure risk parity."""
    pred, vol = np.asarray(pred, float), np.asarray(vol_daily, float)
    s = pred / (vol * np.sqrt(HORIZON) + 1e-9)
    w = (1 / vol) * np.exp(beta * np.clip(s, -3, 3))
    return w / w.sum()


def kpis(r: pd.Series, rf=0.0):
    r = r.dropna()
    ann_r = r.mean() * 252
    ann_v = r.std() * np.sqrt(252)
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    dn = r[r < 0].std() * np.sqrt(252)
    return dict(ann_return=float(ann_r), ann_vol=float(ann_v),
                sharpe=float(ann_r / ann_v) if ann_v else 0.0,
                sortino=float(ann_r / dn) if dn else 0.0,
                max_drawdown=float(dd.min()), cum_return=float(eq.iloc[-1] - 1),
                calmar=float(ann_r / abs(dd.min())) if dd.min() else 0.0,
                hit_rate=float((r > 0).mean()))


def backtest(px, dates, preds, beta=1.0, strategy="tilt"):
    """Rebalance every HORIZON days. preds: (n, 3) aligned with `dates`.
    Returns (daily return Series, weights DataFrame)."""
    rets = px[[f"Close_{t}" for t in TICKERS]].pct_change()
    rets.columns = TICKERS
    vol = np.log(px[[f"Close_{t}" for t in TICKERS]]).diff().rolling(60).std()
    vol.columns = TICKERS
    out, W, prev = [], [], np.ones(3) / 3
    for k in range(0, len(dates) - HORIZON + 1, HORIZON):
        d = dates[k]
        p = preds[k]
        if strategy == "equal":
            w = np.ones(3) / 3
        elif strategy == "riskparity":
            w = allocation(np.zeros(3), vol.loc[d].values, 0)
        elif strategy == "longshort":       # original notebook logic
            w = np.zeros(3); w[np.argmax(p)] += .5; w[np.argmin(p)] -= .5
        else:
            w = allocation(p, vol.loc[d].values, beta)
        loc = rets.index.get_loc(d)
        seg = rets.iloc[loc + 1: loc + 1 + HORIZON]
        dr = seg.values @ w
        dr[0] -= COST_BPS / 1e4 * np.abs(w - prev).sum()
        out.append(pd.Series(dr, index=seg.index)); W.append(pd.Series(w, index=TICKERS, name=d))
        prev = w
    return pd.concat(out), pd.DataFrame(W)


# ------------------------------------------------------------ inference
class Predictor:
    """Loads the saved ensemble and produces forecasts + allocation for the latest data."""

    def __init__(self, art: Path = ART):
        from tensorflow import keras
        self.art = Path(art)
        self.meta = json.loads((self.art / "meta.json").read_text())
        self.models = [keras.models.load_model(p) for p in sorted(self.art.glob("model_*.keras"))]
        self.mean = np.array(self.meta["scaler_mean"]); self.scale = np.array(self.meta["scaler_scale"])
        self.y_mu = np.array(self.meta["y_mu"]); self.y_sd = np.array(self.meta["y_sd"])
        self.shrink = np.array(self.meta["shrink"])

    def forecast(self, px: pd.DataFrame, asof=None, beta: float = 1.0) -> dict:
        if asof is not None:
            px = px.loc[:pd.Timestamp(asof)]
        F = make_features(px)
        if len(F) < WINDOW:
            raise ValueError("Not enough history for a 60-day window")
        X = ((F.values[-WINDOW:] - self.mean) / self.scale)[None]
        raw = np.mean([m.predict(X, verbose=0) for m in self.models], axis=0)[0] * self.y_sd + self.y_mu
        pred = self.y_mu + self.shrink * (raw - self.y_mu)
        vol = np.log(px[[f"Close_{t}" for t in TICKERS]]).diff().rolling(60).std().iloc[-1].values
        w = allocation(pred, vol, beta)
        return dict(asof=str(F.index[-1].date()), horizon_days=HORIZON, beta=beta,
                    predicted_return={t: float(p) for t, p in zip(TICKERS, pred)},
                    daily_vol={t: float(v) for t, v in zip(TICKERS, vol)},
                    weights={t: float(x) for t, x in zip(TICKERS, w)},
                    model_trained_at=self.meta["trained_at"])
