# Student Performance Analysis — End-to-End MLOps

An end-to-end MLOps workflow for **Student Performance & At-Risk Early Warning** (`G3 < 10`), featuring deterministic data cleaning, leak-free feature engineering, MLflow experiment tracking & model registry, quality-gated releases with atomic rollback, FastAPI serving with an offline dashboard, Docker containerization, DVC verification, and GitHub Actions CI/CD.

## Quick Start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Execute the notebooks (EDA, modeling, Git provenance, MLflow tracking & deployment)
python scripts/run_all.py

# 2. (Optional) Connect to a remote MLflow server on the web (e.g. DagsHub):
#    set MLFLOW_TRACKING_URI=https://dagshub.com/mohdfaisalsorathia/StudentPerformanceAnalysis.mlflow
#    set MLFLOW_TRACKING_USERNAME=<your_dagshub_username>
#    set MLFLOW_TRACKING_PASSWORD=<your_dagshub_token>
#    and re-run: python scripts/run_all.py

# 3. Start FastAPI + Dashboard on http://127.0.0.1:8765
python scripts/run_demo.py
```

## MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Docker Serving

```bash
python scripts/prepare_container.py --directory models/deployed --data data/student_performance.csv
docker compose up --build -d --wait
python scripts/smoke_container.py
```

## Local CI

```bash
python scripts/run_ci_local.py
```

## Project Structure

- `config.yaml`: Seed, split ratios, intervention cost matrix, and quality gate thresholds.
- `data/student_performance.csv`: Cleaned and engineered student performance dataset (649 rows).
- `src/student_perf/`: Modular ML, MLflow registry, quality gate, deployment, and FastAPI code.
- `scripts/`: Training, gating, deployment, container staging, smoke tests, and local CI runner.
- `web/`: Buildless offline HTML/CSS/JS dashboard.
- `tests/`: Unit, pipeline, gate, API, and container-staging tests.
- `.github/workflows/`: Hosted CI (`ci.yml`) and GHCR image publishing (`publish-image.yml`).
