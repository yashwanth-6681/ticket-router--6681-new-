# TicketRouter — FDE + MLOps Project

End-to-end support-ticket classification and routing system built inside **my own GitHub repository**:
`https://github.com/yashwanth-6681/ticket-router--6681-new-`

## Architecture Overview

- **ML Pipeline (`src/`)**: Data preparation (`prepare.py`), TF-IDF + Logistic Regression baseline (`baseline.py`), PyTorch FastText `EmbeddingBag` classifier (`features.py`, `model.py`, `train.py`), MLflow experiment tracking (`tracking.py`), and Evidently drift monitoring (`monitor.py`).
- **Backend API (`app/`)**: FastAPI service with SQLite persistence (`database.py`), CPU model loader (`predictor.py`), confidence-gated routing (`CONFIDENCE_THRESHOLD = 0.60` → `Manual Review`), and interactive Swagger docs (`/docs`).
- **Frontend (`frontend/`)**: React + Vite dashboard (`ManagerDashboard.jsx`, `CreateTicket.jsx`, `AllTickets.jsx`) connected via `VITE_API_BASE_URL`.
- **Testing & CI/CD**: 11 `pytest` tests (5 unit + 6 API integration), GitHub Actions validation (`ci.yml`), Docker image publishing to GHCR, and scheduled Evidently monitoring (`monitor.yml`).

## The 4 Submission URLs

1. **GitHub Repository:** `https://github.com/yashwanth-6681/ticket-router--6681-new-`
2. **Backend Health Endpoint:** `https://<your-api-service>.onrender.com/health`
3. **Interactive Swagger Docs:** `https://<your-api-service>.onrender.com/docs`
4. **Live Frontend Dashboard:** `https://<your-frontend-site>.onrender.com`

## Quick Start (Local / Colab)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare data, train baseline, and train FastText model
python -m src.prepare
python -m src.baseline
python -m src.train

# 3. Run automated tests (11 tests)
python -m pytest -v

# 4. Run backend API
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 5. Run frontend (in a separate terminal)
cd frontend
npm ci
npm run dev -- --host 0.0.0.0 --port 5173
```

## Deploy to Render

### Backend (Web Service)
- Connect Render to `yashwanth-6681/ticket-router--6681-new-`
- Runtime: **Docker** (`Dockerfile`)
- Environment variable: `TICKETROUTER_CORS_ORIGINS=https://<your-frontend>.onrender.com`
- Verify: `/health` returns `{"status": "healthy", "service": "TicketRouter", "model_loaded": true}` and `/docs` loads Swagger UI.

### Frontend (Static Site)
- Root directory: `frontend`
- Build command: `npm ci && npm run build`
- Publish directory: `dist`
- Environment variable: `VITE_API_BASE_URL=https://<your-api>.onrender.com`

### Enable Drift Monitoring
1. In GitHub repo: **Settings → Secrets and variables → Actions → Variables**.
2. Add variable `TICKETROUTER_API_URL` = `https://<your-api>.onrender.com`.
3. Open **Actions → TicketRouter Drift Monitoring → Run workflow**.
