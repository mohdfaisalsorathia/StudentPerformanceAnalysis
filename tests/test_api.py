from fastapi.testclient import TestClient
import pandas as pd

from student_perf.api import create_app
from student_perf.cleaning import clean_data, stratified_split
from student_perf.config import ROOT, load_config
from student_perf.deployment import deploy
from student_perf.features import add_features
from student_perf.models import fit_models, save_bundle, select_model


def test_api_endpoints(tmp_path):
    config = load_config()
    raw = pd.read_csv(ROOT / config['data']['path'])
    frame = add_features(clean_data(raw), config)
    train, val, _ = stratified_split(frame, config)
    bundles, table = fit_models(train, val, config)
    winner = select_model(bundles, table, config)

    cand_path = tmp_path / 'candidate.joblib'
    base_path = tmp_path / 'baseline.joblib'
    deploy_dir = tmp_path / 'deployed'
    save_bundle(winner, cand_path)
    save_bundle(bundles['Always pass'], base_path)
    deploy(cand_path, ROOT / config['data']['path'], deploy_dir, base_path)

    app = create_app(release_directory=deploy_dir, data_path=ROOT / config['data']['path'])
    with TestClient(app) as client:
        assert client.get('/health').status_code == 200
        samples = client.get('/api/samples?mode=balanced&count=1').json()
        student = samples['samples'][0]['student']
        pred = client.post('/predict', json=student)
        assert pred.status_code == 200
        body = pred.json()
        assert body['decision'] in ('at_risk', 'on_track')
        assert 0.0 <= body['risk_score'] <= 1.0

        # Reject leakage/extra fields
        bad_payload = {**student, 'G3': 15}
        assert client.post('/predict', json=bad_payload).status_code == 422
