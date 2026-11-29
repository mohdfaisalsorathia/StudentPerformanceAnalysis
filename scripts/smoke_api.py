"""Exercise the FastAPI service in-process via TestClient against a deployed release."""
import argparse
import json
from fastapi.testclient import TestClient

from student_perf.api import create_app
from student_perf.config import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', default='models/deployed')
    parser.add_argument('--data', default='data/student_performance.csv')
    parser.add_argument('--output', default='models/api_smoke.json')
    args = parser.parse_args()

    app = create_app(
        release_directory=ROOT / args.directory,
        data_path=ROOT / args.data,
    )
    with TestClient(app) as client:
        health = client.get('/health')
        assert health.status_code == 200, health.text
        samples = client.get('/api/samples?mode=balanced&count=2')
        assert samples.status_code == 200, samples.text
        predictions = []
        for item in samples.json()['samples']:
            resp = client.post('/predict', json=item['student'])
            assert resp.status_code == 200, resp.text
            predictions.append(resp.json())

    report = {'health': health.json(), 'predictions': predictions}
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'API smoke test passed ({len(predictions)} predictions).')


if __name__ == '__main__':
    main()
