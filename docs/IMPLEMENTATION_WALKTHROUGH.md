# Step-by-Step MLOps Implementation Walkthrough

This guide explains **what each MLOps requirement means conceptually**, whether it can run inside **Jupyter**, and **the exact files in this repository** where we implemented it for **Student Performance Analysis (At-Risk Early Warning: `G3 < 10`)**.

---

## Summary Table

| Requirement | Can we use Jupyter? | How We Implemented It |
| :--- | :--- | :--- |
| **1. MLflow Experiment Tracking** | Yes | Log parameters, metrics, signatures, and artifacts (`config.yaml`, `threshold.json`, fitted pipelines) from notebook cells and `registry.py` |
| **2. MLflow Model Versioning** | Yes | Register models in MLflow Model Registry (`student-performance-risk`) with `champion` and `challenger` aliases |
| **3. Model Comparison** | Yes | Train and compare 4 classifiers (`Always pass`, `Logistic Regression`, `Random Forest`, `LightGBM`) on identical stratified splits |
| **4. Classification Quality Gate** | Yes | Evaluate Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC, cost per student, and optimal threshold against `config.yaml` limits |
| **5. Automated Testing** | Yes | Write `pytest` tests in `tests/` covering data, metrics, quality gate, pipeline, API, and project structure |
| **6. GitHub Integration** | Yes | Version-control notebooks, source code, config, tests, and workflows in Git and push to GitHub |
| **7. GitHub Actions CI/CD** | Partially | Triggered automatically by separate YAML workflows in `.github/workflows/` |
| **8. Docker Image Creation** | Partially | Defined in a separate `Dockerfile` + `compose.yaml` and built/tested in CI |

---

## Step-by-Step Breakdown

### 1. MLflow Experiment Tracking (`Can we use Jupyter? Yes`)

- **Concept**: Experiment tracking records every training run in a reproducible ledger—storing hyperparameters, dataset version, random seed, evaluation metrics, Git commit hash, and saved artifacts (model binaries, config files, plots) so you can compare runs in the MLflow UI (`http://127.0.0.1:5000`) instead of losing track of results in ad-hoc cells.
- **Exact Files**:
  - `src/student_perf/registry.py` (`setup_tracking()`, `track_models()`): Configures local SQLite tracking (`sqlite:///mlflow.db`) and artifact storage (`mlartifacts/`), logs estimator parameters, `seed`, `data_version`, `threshold`, `config_hash`, `git_commit` tag, validation metrics, `mlflow.models.infer_signature`, `threshold.json`, `config.yaml`, and the fitted scikit-learn pipeline (`mlflow.sklearn.log_model`).
  - `notebooks/02_mlops_mlflow_and_deployment.ipynb`: Calls `track_models(train, validation, config)` directly from notebook cells.
  - `scripts/train_pipeline.py`: CLI entry point calling `track_models(...)`.

---

### 2. MLflow Model Versioning (`Can we use Jupyter? Yes`)

- **Concept**: Once models are logged, a **Model Registry** assigns each promoted model a sequential version number (`v1`, `v2`, ...) under a single registered model name and attaches mutable aliases (like `champion` for the active winner and `challenger` for the runner-up). Downstream serving or inspection code can load `champion` without hardcoding run IDs.
- **Exact Files**:
  - `src/student_perf/registry.py` (`register_candidates()`, `alias_table()`, `load_champion()`): Registers the winning and runner-up models under `student-performance-risk`, sets version tags (`threshold`, `estimator`, `data_version`), and assigns `champion` and `challenger` aliases.
  - `notebooks/02_mlops_mlflow_and_deployment.ipynb`: Calls `register_candidates(records, best)` and displays `alias_table(client)` in the notebook.
  - `src/student_perf/deployment.py` (`deploy()`, `rollback()`): Also maintains local atomic releases (`models/deployed/release-001.joblib`, `active.json` with SHA-256 checksums) for FastAPI serving.

---

### 3. Model Comparison (`Can we use Jupyter? Yes`)

- **Concept**: Rather than guessing which algorithm works best, you train a simple baseline alongside multiple distinct model families on the **exact same** stratified train/validation splits and preprocessing pipeline, then compare them side by side.
- **Exact Files**:
  - `src/student_perf/cleaning.py` (`clean_data()`, `stratified_split()`): Strips whitespace, creates `at_risk = 1 - Pass_Flag` (`G3 < 10`), and builds a deterministic 60% train / 20% validation / 20% test split (`seed=42`).
  - `src/student_perf/features.py` (`add_features()`, `FEATURES`, `LEAKAGE_COLUMNS`): Engineers leak-free features while excluding `G3`, `Pass_Fail`, `Pass_Flag`, `Risk_Tier`, and `at_risk`.
  - `src/student_perf/models.py` (`make_pipeline()`, `fit_models()`, `select_model()`): Builds and fits 4 classifiers:
    1. **Always pass** (`DummyClassifier`) — baseline
    2. **Logistic Regression** (`LogisticRegression` with `StandardScaler`)
    3. **Random Forest** (`RandomForestClassifier`)
    4. **Gradient Boosting / LightGBM** (`LGBMClassifier`)
  - `src/student_perf/plots.py` (`save_evaluation_plots()`): Generates Precision-Recall curves, ROC curves, and top-10 feature importance plots.
  - `notebooks/01_student_performance_eda_and_modeling.ipynb`: Executes EDA, runs `fit_models(...)`, displays the comparison table, and plots test curves.

---

### 4. Classification Quality Gate (`Can we use Jupyter? Yes`)

- **Concept**: A quality gate is an automated pass/fail rule that blocks weak or regression-prone models from being deployed. Instead of relying on raw accuracy (which can be misleading on imbalanced classes—84.6% pass vs. 15.4% at-risk), it evaluates **PR-AUC, Precision, Recall, F1, threshold tuning, and cost per student** on the validation split.
- **Exact Files**:
  - `config.yaml`: Defines the intervention cost matrix (`missed_at_risk: 3000`, `false_alarm: 100`), cohort alert budget (`alert_budget_per_cohort: 0.35`), threshold search grid (`0.05`–`0.95`), and gate limits (`min_pr_auc: 0.75`, `min_precision: 0.70`, `min_recall: 0.70`, `max_cost: 250.0`).
  - `src/student_perf/evaluate.py` (`metrics()`, `threshold_table()`, `best_threshold()`): Sweeps thresholds to minimize intervention cost per student while respecting `min_precision` and the alert budget.
  - `src/student_perf/gate.py` (`check_gate()`, `evaluate_bundle()`): Approves a candidate only if all thresholds pass and its cost is no higher than the current champion/baseline.
  - `scripts/run_gate.py`: CLI gate runner outputting `models/metrics_summary.json` (exits with code `1` if rejected).
  - `notebooks/02_mlops_mlflow_and_deployment.ipynb`: Demonstrates quality-gate evaluation before deployment.

---

### 5. Automated Testing (`Can we use Jupyter? Yes`)

- **Concept**: `pytest` automates verification of every component—data cleaning, leakage prevention, metric calculations, quality-gate rejection, model training, FastAPI endpoints, and required project files—so regressions are caught immediately in seconds. You can run `pytest` from the terminal or via `!pytest` / `subprocess` inside a notebook.
- **Exact Files**:
  - `pyproject.toml`: Configures `pythonpath = ['src']`, `testpaths = ['tests']`, and Ruff lint rules.
  - `tests/test_data.py`: Verifies whitespace stripping, `at_risk` creation, no leakage columns in `FEATURES`, and 60/20/20 split sizes.
  - `tests/test_metrics.py`: Verifies threshold optimization and metric calculation.
  - `tests/test_gate.py`: Verifies `check_gate()` approves qualified candidates and blocks failing ones.
  - `tests/test_pipeline.py`: Verifies `fit_models()` and `select_model()` end-to-end.
  - `tests/test_api.py`: Verifies `/health`, `/api/samples`, `/predict`, and `422` rejection of leakage fields (e.g., `G3`).
  - `tests/test_project.py`: Verifies all required config, Docker, workflow, web, and data files exist.

---

### 6. GitHub Integration (`Can we use Jupyter? Yes`)

- **Concept**: Version control tracks code, notebooks, configurations, and tests over time via Git commits, branches, and remote pushes to GitHub (`mohdfaisalsorathia/StudentPerformanceAnalysis`), while `.gitignore` keeps large/generated files (`.venv/`, `models/`, `mlflow.db`, `mlartifacts/`) out of Git.
- **Exact Files**:
  - `.gitignore`: Excludes generated runtime/artifact directories and virtual environments.
  - `data/student_performance.csv` & `docs/data_dictionary.md`: Versioned dataset and schema documentation.
  - `.dvc/config`, `.dvcignore`, `requirements-dvc.txt`, `scripts/dvc_demo.py`: Optional DVC dataset versioning/restoration verification.
  - `src/student_perf/registry.py`: Captures `git rev-parse HEAD` and tags every MLflow run with `git_commit` for full code-to-model traceability.

---

### 7. GitHub Actions CI/CD (`Can we use Jupyter? Partially`)

- **Concept**: Continuous Integration / Continuous Delivery (CI/CD) runs automatically on GitHub's cloud runners whenever code is pushed or a pull request is opened. Because GitHub Actions is an event-driven YAML runner outside Jupyter, it requires dedicated `.yml` workflow files (though those workflows can execute Python scripts, tests, and notebooks).
- **Exact Files**:
  - `.github/workflows/ci.yml`: Runs on `ubuntu-latest` and `windows-latest` on every `push` and `pull_request`:
    1. `ruff check .` (static linting)
    2. `pytest -q` (automated test suite)
    3. `scripts/train_quick.py` (fast training)
    4. `scripts/run_gate.py` (quality gate)
    5. `scripts/deploy_model.py` (checksummed release)
    6. `scripts/smoke_api.py` (FastAPI `TestClient` check)
    7. Linux Docker build + `scripts/smoke_container.py` (real HTTP check)
    8. Isolated DVC verification (`scripts/dvc_demo.py`)
  - `.github/workflows/publish-image.yml`: Runs after CI succeeds on `main`, builds the Docker image, tests it over HTTP, and pushes it to GitHub Container Registry (`ghcr.io`).
  - `scripts/run_ci_local.py`: Mirrors the core CI checks locally in one command.

---

### 8. Docker Image Creation (`Can we use Jupyter? Partially`)

- **Concept**: Docker packages the FastAPI serving code, web dashboard, Python runtime, OS libraries (`libgomp1` for LightGBM), pinned serving dependencies, and the quality-gated model release into a portable, reproducible container image. Defining the image requires a `Dockerfile` outside Jupyter, though notebook/CI steps can stage artifacts and trigger builds.
- **Exact Files**:
  - `Dockerfile`: Uses `python:3.11-slim-bookworm`, installs `libgomp1` and `requirements-serving.txt`, copies `src/`, `web/`, `config.yaml`, and `.container/`, runs as non-root `appuser`, defines a `HEALTHCHECK` on `/health`, and starts Uvicorn (`student_perf.api:create_app`) on port `8765`.
  - `compose.yaml`: Defines the `student-perf-api` service mapping `127.0.0.1:8765:8765`.
  - `.dockerignore`: Keeps `.git`, `.venv`, `tests/`, `notebooks/`, and local caches out of the build context.
  - `requirements-serving.txt`: Minimal pinned dependencies for serving only.
  - `scripts/prepare_container.py`: Stages `models/deployed` and `data/student_performance.csv` into `.container/` before building.
  - `scripts/smoke_container.py`: Polls `/health` and verifies `/predict` over real HTTP against the running container.
  - `src/student_perf/api.py`, `src/student_perf/serving.py`, and `web/`: The FastAPI prediction service and offline dashboard packaged inside the container.
