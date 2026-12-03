"""Local MLflow tracking and alias-based model registry."""
import importlib.metadata
import os
import subprocess

os.environ.setdefault('MLFLOW_ENABLE_TELEMETRY', 'false')
os.environ.setdefault('DO_NOT_TRACK', 'true')
os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from student_perf.config import ROOT, config_hash, load_config
from student_perf.features import FEATURES, NUMERIC
from student_perf.models import fit_models, select_model

MODEL_NAME = 'student-performance-risk'


def resolve_tracking_uri(config=None):
    """Use MLFLOW_TRACKING_URI env var or config.yaml remote URI; fallback to local SQLite."""
    env_uri = os.environ.get('MLFLOW_TRACKING_URI', '').strip()
    if env_uri:
        return env_uri
    cfg = config or load_config()
    cfg_uri = str(cfg.get('mlflow', {}).get('tracking_uri', '')).strip()
    if cfg_uri:
        return cfg_uri
    return 'sqlite:///mlflow.db'


def setup_tracking(config=None):
    """Configure remote or local MLflow tracking and return (client, experiment_id)."""
    os.chdir(ROOT)
    cfg = config or load_config()
    uri = resolve_tracking_uri(cfg)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    exp_name = cfg.get('mlflow', {}).get('experiment_name', 'student-performance-local')
    experiment = client.get_experiment_by_name(exp_name)
    if experiment is None:
        kwargs = {}
        if uri.startswith('sqlite:///') or uri.startswith('file:'):
            kwargs['artifact_location'] = (ROOT / 'mlartifacts').as_uri()
        experiment_id = client.create_experiment(exp_name, **kwargs)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return client, experiment_id


def _git_provenance():
    def _git(args):
        try:
            return subprocess.check_output(
                ['git', *args],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return 'unknown'

    return {
        'git_commit': _git(['rev-parse', 'HEAD']),
        'git_branch': _git(['rev-parse', '--abbrev-ref', 'HEAD']),
        'git_dirty': str(bool(_git(['status', '--porcelain']))),
    }


def track_models(train, validation, config):
    """Train candidate models and log parameters, metrics, provenance, and artifacts to MLflow."""
    client, experiment_id = setup_tracking(config)
    bundles, comparison = fit_models(train, validation, config)
    provenance = _git_provenance()
    commit = provenance['git_commit']
    requirements = [
        f'{name}=={importlib.metadata.version(name)}'
        for name in [
            'mlflow', 'scikit-learn', 'lightgbm', 'numpy',
            'pandas', 'scipy', 'cloudpickle', 'joblib',
        ]
    ]
    records = {}
    for name, bundle in bundles.items():
        if name == 'Always pass':
            continue
        with mlflow.start_run(run_name=name) as run:
            estimator = bundle['pipeline'].named_steps['model']
            parameters = {
                key: value
                for key, value in estimator.get_params().items()
                if isinstance(value, (str, int, float, bool)) or value is None
            }
            mlflow.log_params({
                **parameters,
                'seed': config['seed'],
                'data_version': config['data']['version'],
                'threshold': bundle['threshold'],
                'config_hash': config_hash(),
                'missed_at_risk_cost': config['costs']['missed_at_risk'],
                'false_alarm_cost': config['costs']['false_alarm'],
            })
            mlflow.set_tags({**provenance, 'config_hash': config_hash()})
            mlflow.log_metrics(bundle['validation_metrics'])
            mlflow.log_metric('train_seconds', float(comparison.loc[name, 'train_seconds']))

            example = validation[FEATURES].head(3).copy()
            for col in NUMERIC:
                example[col] = example[col].astype(float)
            signature = infer_signature(example, bundle['pipeline'].predict_proba(example))
            info = mlflow.sklearn.log_model(
                bundle['pipeline'],
                name='pipeline',
                signature=signature,
                pip_requirements=requirements,
                pyfunc_predict_fn='predict_proba',
                serialization_format='cloudpickle',
            )
            mlflow.log_dict(
                {'threshold': bundle['threshold'], 'model': name},
                'threshold.json',
            )
            mlflow.log_artifact(str(ROOT / 'config.yaml'))
            records[name] = {
                'run_id': run.info.run_id,
                'uri': info.model_uri,
                'threshold': bundle['threshold'],
                'data_version': config['data']['version'],
            }

    best = select_model(bundles, comparison, config)['name']
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.git_commit = '{commit}'",
    )
    return bundles, records, best, runs, comparison


def register_candidates(records, best):
    """Register the winning model as 'champion' and a runner-up as 'challenger'."""
    client, _ = setup_tracking()
    candidate = next(name for name in records if name != best)
    winner = mlflow.register_model(records[best]['uri'], MODEL_NAME)
    other = mlflow.register_model(records[candidate]['uri'], MODEL_NAME)
    for version, name in [(winner, best), (other, candidate)]:
        client.set_model_version_tag(
            MODEL_NAME, version.version, 'threshold', str(records[name]['threshold'])
        )
        client.set_model_version_tag(MODEL_NAME, version.version, 'estimator', name)
        client.set_model_version_tag(
            MODEL_NAME, version.version, 'data_version', records[name]['data_version']
        )
    client.set_registered_model_alias(MODEL_NAME, 'champion', winner.version)
    client.set_registered_model_alias(MODEL_NAME, 'challenger', other.version)
    return client, winner.version, other.version


def alias_table(client):
    """Return a DataFrame of current champion and challenger aliases."""
    rows = []
    for alias in ['champion', 'challenger']:
        version = client.get_model_version_by_alias(MODEL_NAME, alias)
        rows.append({'alias': alias, 'version': version.version, 'run_id': version.run_id})
    return pd.DataFrame(rows)


def load_champion():
    """Load the current champion model from the local MLflow registry."""
    client, _ = setup_tracking()
    version = client.get_model_version_by_alias(MODEL_NAME, 'champion')
    pipeline = mlflow.sklearn.load_model(f'models:/{MODEL_NAME}/{version.version}')
    return {
        'pipeline': pipeline,
        'threshold': float(version.tags['threshold']),
        'name': version.tags['estimator'],
        'registry_version': version.version,
        'data_version': version.tags.get('data_version'),
    }
