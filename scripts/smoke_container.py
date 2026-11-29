"""Verify a running Docker container over real HTTP."""
import argparse
import json
import time
import urllib.request

from student_perf.config import ROOT


def _get_json(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _post_json(url, payload):
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode('utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    parser.add_argument('--output', default='models/container_smoke.json')
    args = parser.parse_args()

    deadline = time.time() + 45
    health = None
    while time.time() < deadline:
        try:
            health = _get_json(f'{args.url}/health')
            break
        except Exception:
            time.sleep(1)
    if health is None:
        raise RuntimeError('Container did not become healthy within 45s.')

    samples = _get_json(f'{args.url}/api/samples?mode=balanced&count=2')
    preds = [_post_json(f'{args.url}/predict', s['student']) for s in samples['samples']]

    report = {'health': health, 'predictions': preds}
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Container HTTP smoke check passed.')


if __name__ == '__main__':
    main()
