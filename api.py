"""FastAPI service.  Run:  uvicorn api:app --host 0.0.0.0 --port 8000"""
import json, os
from contextlib import asynccontextmanager
from typing import Optional
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
import core

S = {}


@asynccontextmanager
async def lifespan(app):
    S["px"] = core.load_prices()
    S["pred"] = core.Predictor()
    yield


app = FastAPI(title="Strategic Asset Allocation API", version="1.0", lifespan=lifespan)


class Req(BaseModel):
    beta: float = Field(1.0, ge=0, le=5, description="Tilt strength; 0 = risk parity")
    asof: Optional[str] = Field(None, description="YYYY-MM-DD; default = latest data")


@app.get("/health")
def health():
    return dict(status="ok", data_end=str(S["px"].index.max().date()),
                model_trained_at=S["pred"].meta["trained_at"], n_models=len(S["pred"].models))


def _run(beta, asof):
    try:
        return S["pred"].forecast(S["px"], asof=asof, beta=beta)
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/predict")
def predict_get(beta: float = Query(1.0, ge=0, le=5), asof: Optional[str] = None):
    return _run(beta, asof)


@app.post("/predict")
def predict_post(r: Req):
    return _run(r.beta, r.asof)


@app.get("/kpis")
def kpis():
    p = core.ART / "metrics.json"
    if not p.exists():
        raise HTTPException(404, "Run train.py first")
    return json.loads(p.read_text())


@app.get("/backtest")
def backtest():
    df = pd.read_csv(core.ART / "backtest.csv", index_col=0)
    return dict(dates=list(df.index), series={c: df[c].round(6).tolist() for c in df})


@app.post("/refresh")
def refresh(x_api_key: str = Header(None)):
    """Pull new prices and reload. Protect with API_KEY env var."""
    if x_api_key != os.environ.get("API_KEY", "change-me"):
        raise HTTPException(401, "bad key")
    from pipeline.refresh import update_prices
    n = update_prices()
    S["px"] = core.load_prices()
    return dict(new_rows=n, data_end=str(S["px"].index.max().date()))
