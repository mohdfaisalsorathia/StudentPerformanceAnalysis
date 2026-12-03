"""Build and execute Jupyter notebooks with visible outputs for the repository."""
import pathlib
import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _nb(cells):
    nb = nbf.v4.new_notebook()
    nb['cells'] = cells
    nb['metadata']['kernelspec'] = {
        'display_name': 'Python 3',
        'language': 'python',
        'name': 'python3',
    }
    return nb


def build_nb1():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    return _nb([
        md(
            '# 01 — Student Performance EDA & At-Risk Modeling\n\n'
            'Exploratory data analysis, leak-free feature engineering, stratified splitting, '
            'and model comparison (`Always pass`, `Logistic Regression`, `Random Forest`, `LightGBM`) '
            'for predicting **At-Risk Students (`G3 < 10`)**.'
        ),
        code(
            "import sys\n"
            "from pathlib import Path\n\n"
            "ROOT = Path.cwd().resolve()\n"
            "if not (ROOT / 'src').exists():\n"
            "    ROOT = ROOT.parent\n"
            "if str(ROOT / 'src') not in sys.path:\n"
            "    sys.path.insert(0, str(ROOT / 'src'))\n\n"
            "import matplotlib.pyplot as plt\n"
            "import pandas as pd\n"
            "import seaborn as sns\n"
            "from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay\n\n"
            "from student_perf.cleaning import clean_data, stratified_split\n"
            "from student_perf.config import load_config\n"
            "from student_perf.evaluate import metrics\n"
            "from student_perf.features import FEATURES, TARGET, add_features\n"
            "from student_perf.models import fit_models, importance, select_model\n\n"
            "sns.set_theme(style='whitegrid')\n"
            "config = load_config(ROOT / 'config.yaml')\n"
            "raw = pd.read_csv(ROOT / config['data']['path'])\n"
            "df = add_features(clean_data(raw), config)\n"
            "print(f'Cleaned shape: {df.shape} | At-risk rate: {df[TARGET].mean():.2%}')\n"
            "df[['school', 'sex', 'age', 'failures', 'absences', 'G1', 'G2', 'G3', 'Pass_Fail', 'at_risk']].head()"
        ),
        md('## 1. Exploratory Data Analysis'),
        code(
            "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n"
            "sns.histplot(data=df, x='G3', hue='Pass_Fail', bins=20, ax=axes[0], palette='Set1')\n"
            "axes[0].set_title('Final Grade (G3) Distribution')\n\n"
            "sns.boxplot(data=df, x='Pass_Fail', y='G2', ax=axes[1], palette='Set2')\n"
            "axes[1].set_title('Second Period Grade (G2) vs Pass/Fail')\n\n"
            "sns.barplot(data=df, x='failures', y='at_risk', ax=axes[2], color='#e11d48', errorbar=None)\n"
            "axes[2].set_title('At-Risk Rate by Prior Failures')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        md('## 2. Stratified Split & Model Training'),
        code(
            "train, validation, test = stratified_split(df, config)\n"
            "print(f'Train: {len(train)} | Validation: {len(validation)} | Test: {len(test)}')\n"
            "bundles, comparison = fit_models(train, validation, config)\n"
            "comparison.round(4)"
        ),
        md('## 3. Validation Curves, Feature Importance & Held-Out Test Evaluation'),
        code(
            "winner = select_model(bundles, comparison, config)\n"
            "print(f'Selected winner: {winner[\"name\"]} (threshold={winner[\"threshold\"]:.2f})')\n\n"
            "fig, axes = plt.subplots(1, 3, figsize=(16, 4))\n"
            "for name, bundle in bundles.items():\n"
            "    if name == 'Always pass':\n"
            "        continue\n"
            "    probs = bundle['pipeline'].predict_proba(test[FEATURES])[:, 1]\n"
            "    PrecisionRecallDisplay.from_predictions(test[TARGET], probs, name=name, ax=axes[0])\n"
            "    RocCurveDisplay.from_predictions(test[TARGET], probs, name=name, ax=axes[1])\n"
            "axes[0].set_title('Test Precision-Recall Curve')\n"
            "axes[1].set_title('Test ROC Curve')\n\n"
            "importance(winner).plot(kind='barh', ax=axes[2], color='#2563eb')\n"
            "axes[2].set_title(f'Top 10 Features ({winner[\"name\"]})')\n"
            "plt.tight_layout()\n"
            "plt.show()\n\n"
            "test_probs = winner['pipeline'].predict_proba(test[FEATURES])[:, 1]\n"
            "test_scores = metrics(test[TARGET], test_probs, winner['threshold'], config)\n"
            "pd.Series(test_scores, name='Test Metrics')"
        ),
    ])


def build_nb2():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    return _nb([
        md(
            '# 02 — MLOps Workflow: Git Provenance, Remote MLflow, Quality Gate & Serving\n\n'
            'All model training, Git provenance, MLflow experiment tracking, and model registry '
            'operations are driven from this notebook (no duplicate standalone training script):\n'
            '1. **Git Provisioning & Provenance**: tie every run to `git_commit`, `git_branch`, `config_hash`, and `data_version`\n'
            '2. **MLflow Tracking & Registry**: connect to a remote MLflow server via `MLFLOW_TRACKING_URI` '
            '(e.g. DagsHub `https://dagshub.com/mohdfaisalsorathia/StudentPerformanceAnalysis.mlflow`) or fall back to local `sqlite:///mlflow.db`\n'
            '3. **Quality Gate & Atomic Deployment**: verify validation limits and promote `models/deployed/`\n'
            '4. **FastAPI Inference Check**: test `/health`, `/api/samples`, and `/predict`'
        ),
        md('## 1. Git Provenance & MLflow Server Connection'),
        code(
            "import json\n"
            "import subprocess\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "ROOT = Path.cwd().resolve()\n"
            "if not (ROOT / 'src').exists():\n"
            "    ROOT = ROOT.parent\n"
            "if str(ROOT / 'src') not in sys.path:\n"
            "    sys.path.insert(0, str(ROOT / 'src'))\n\n"
            "import pandas as pd\n"
            "from student_perf.cleaning import clean_data, stratified_split\n"
            "from student_perf.config import config_hash, load_config\n"
            "from student_perf.features import add_features\n"
            "from student_perf.models import save_bundle\n"
            "from student_perf.registry import (\n"
            "    alias_table,\n"
            "    register_candidates,\n"
            "    resolve_tracking_uri,\n"
            "    track_models,\n"
            ")\n\n"
            "config = load_config(ROOT / 'config.yaml')\n"
            "git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()\n"
            "git_branch = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=ROOT, text=True).strip()\n"
            "tracking_uri = resolve_tracking_uri(config)\n"
            "print(f'Git Branch: {git_branch} | Commit: {git_commit[:10]} | Config Hash: {config_hash()}')\n"
            "print(f'Data Version: {config[\"data\"][\"version\"]} | MLflow Tracking URI: {tracking_uri}')"
        ),
        md('## 2. Train Models, Log to MLflow & Register Champion / Challenger'),
        code(
            "raw = pd.read_csv(ROOT / config['data']['path'])\n"
            "df = add_features(clean_data(raw), config)\n"
            "train, validation, test = stratified_split(df, config)\n\n"
            "bundles, records, best, runs, comparison = track_models(train, validation, config)\n"
            "client, champ_v, chall_v = register_candidates(records, best)\n"
            "print(f'Best model: {best} | Champion v{champ_v} | Challenger v{chall_v}')\n"
            "alias_table(client)"
        ),
        md('## 3. Quality Gate & Atomic Local Deployment'),
        code(
            "from student_perf.deployment import deploy\n"
            "from student_perf.gate import check_gate, evaluate_bundle\n\n"
            "cand_path = ROOT / 'models/candidate.joblib'\n"
            "base_path = ROOT / 'models/baseline.joblib'\n"
            "save_bundle(bundles[best], cand_path)\n"
            "save_bundle(bundles['Always pass'], base_path)\n\n"
            "cand_scores = evaluate_bundle(bundles[best], validation, config)\n"
            "base_scores = evaluate_bundle(bundles['Always pass'], validation, config)\n"
            "passed, reasons = check_gate(cand_scores, base_scores, config)\n"
            "print('Gate passed:', passed, reasons)\n\n"
            "manifest = deploy(cand_path, ROOT / config['data']['path'], ROOT / 'models/deployed', base_path)\n"
            "print(json.dumps(manifest, indent=2))"
        ),
        md('## FastAPI Serving Smoke Check'),
        code(
            "from fastapi.testclient import TestClient\n"
            "from student_perf.api import create_app\n\n"
            "app = create_app(ROOT / 'models/deployed', ROOT / config['data']['path'])\n"
            "with TestClient(app) as api_client:\n"
            "    health = api_client.get('/health').json()\n"
            "    sample = api_client.get('/api/samples?mode=at_risk&count=1').json()['samples'][0]\n"
            "    prediction = api_client.post('/predict', json=sample['student']).json()\n\n"
            "print('Health:', json.dumps(health, indent=2))\n"
            "print('Prediction:', json.dumps(prediction, indent=2))"
        ),
    ])


def main():
    nb_dir = ROOT / 'notebooks'
    nb_dir.mkdir(exist_ok=True)
    specs = [
        (nb_dir / '01_student_performance_eda_and_modeling.ipynb', build_nb1()),
        (nb_dir / '02_mlops_mlflow_and_deployment.ipynb', build_nb2()),
    ]
    for path, nb in specs:
        nbf.write(nb, path)
        print(f'Wrote {path.name}, executing...', flush=True)
        client = NotebookClient(nb, timeout=120, kernel_name='python3', resources={'metadata': {'path': str(nb_dir)}})
        client.execute()
        nbf.write(nb, path)
        print(f'Executed and saved {path.name}', flush=True)


if __name__ == '__main__':
    main()
