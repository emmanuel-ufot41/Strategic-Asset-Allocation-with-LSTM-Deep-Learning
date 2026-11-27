# Strategic Asset Allocation with LSTM — SPY / GLD / DBO

Deployed version of the MScFE 642 GWP2 project: improved LSTM ensemble, FastAPI service, Streamlit dashboard, automated data/model refresh.

## Run
```bash
pip install -r requirements.txt
python train.py                      # ~5 min on CPU: honest 2018-22 evaluation + production refit
uvicorn api:app --port 8000          # API docs at http://localhost:8000/docs
streamlit run app.py                 # dashboard (set API_URL=http://localhost:8000 to use the API)
docker compose up --build            # both services
```

## What changed vs. the notebook
| Area | Notebook | Here |
|---|---|---|
| Target | return on the single day t+25 | 25-day forward return (what an allocator holds) |
| Inputs | one asset's daily return | 18 features: return, 5/20d momentum, 20d vol, range, volume z-score × 3 assets |
| Model | 1 LSTM(50), 50 fixed epochs | 5-seed LSTM(32)+dropout+L2 ensemble, early stopping on a held-out validation block |
| Overfit control | none | chronological split, 25-day purge gap (no target leakage), validation-fitted shrinkage toward the mean |
| Decision rule | long argmax / short argmin | long-only risk-parity base, tilted by forecast per unit of risk (β slider) |
| Costs | none | 5 bps one-way |

## Automation
`pipeline/refresh.py` pulls new prices, validates them, merges, and refits when the model is older than 25 days.
Scheduled by `.github/workflows/refresh.yml` (weekdays after US close). `POST /refresh` (header `X-API-Key`) triggers a data pull on demand.
