"""Automated data flow: pull new prices -> validate -> (optionally) retrain.
Run by cron / GitHub Actions / the API's /refresh endpoint."""
import argparse, datetime as dt, json, subprocess, sys
import pandas as pd
import core


def update_prices() -> int:
    old = core.load_prices()
    new = core.download_prices(start=(old.index.max() - pd.Timedelta(days=7)).strftime("%Y-%m-%d"))
    # ---- validation gates: fail loudly rather than feed bad data to the model
    if new.empty:
        return 0
    if (new[[c for c in new if c.startswith("Close")]] <= 0).any().any():
        raise ValueError("Non-positive prices in download")
    jump = new[[c for c in new if c.startswith("Close")]].pct_change().abs().max().max()
    if jump > 0.35:
        raise ValueError(f"Suspicious single-day move ({jump:.0%}); check for split/bad tick")
    merged = pd.concat([old, new]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    added = len(merged) - len(old)
    merged.to_csv(core.DATA / "prices.csv")
    return added


def model_age_days() -> int:
    meta = json.loads((core.ART / "meta.json").read_text())
    return (dt.datetime.utcnow() - dt.datetime.fromisoformat(meta["trained_at"].rstrip("Z"))).days


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain-after-days", type=int, default=25, help="refit when model is older than this")
    a = ap.parse_args()
    n = update_prices()
    print(f"new rows: {n}")
    if model_age_days() >= a.retrain_after_days:
        print("model stale -> retraining")
        subprocess.run([sys.executable, "train.py", "--skip-eval"], check=True)
