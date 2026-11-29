"""Manual quality-gated local releases and atomic rollback."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

import joblib
import pandas as pd

from student_perf.cleaning import clean_data, stratified_split
from student_perf.config import ROOT, load_config
from student_perf.features import add_features
from student_perf.gate import check_gate, evaluate_bundle


def deploy(candidate_path=None, data_path=None, directory=None, baseline_path=None):
    """Validate candidate against active/baseline model on validation split and promote."""
    config = load_config()
    candidate_path = Path(candidate_path or ROOT / 'models/candidate.joblib')
    directory = Path(directory or ROOT / 'models/deployed')
    baseline_path = Path(baseline_path or ROOT / 'models/baseline.joblib')
    directory.mkdir(parents=True, exist_ok=True)
    active_path = directory / 'active.json'

    previous = json.loads(active_path.read_text(encoding='utf-8')) if active_path.exists() else None
    reference_path = directory / previous['artifact'] if previous else baseline_path
    candidate = joblib.load(candidate_path)
    reference = joblib.load(reference_path)

    for bundle in [candidate, reference]:
        if bundle.get('data_version') != config['data']['version']:
            raise ValueError('Model and dataset versions differ; retrain models.')

    raw = pd.read_csv(data_path or ROOT / config['data']['path'])
    frame = add_features(clean_data(raw), config)
    _, validation, _ = stratified_split(frame, config)

    scores = evaluate_bundle(candidate, validation, config)
    reference_scores = evaluate_bundle(reference, validation, config)
    passed, reasons = check_gate(scores, reference_scores, config)
    if not passed:
        raise ValueError('Quality gate blocked release: ' + '; '.join(reasons))

    number = max([int(p.stem.split('-')[1]) for p in directory.glob('release-*.joblib')] or [0]) + 1
    release = f'release-{number:03d}'
    artifact = directory / f'{release}.joblib'
    shutil.copyfile(candidate_path, artifact)

    manifest = {
        'release': release,
        'artifact': artifact.name,
        'sha256': hashlib.sha256(artifact.read_bytes()).hexdigest(),
        'model': candidate['name'],
        'threshold': candidate['threshold'],
        'data_version': candidate['data_version'],
        'created_at': datetime.now(timezone.utc).isoformat(),
        'validation': scores,
        'gate_passed': True,
        'reference': previous['release'] if previous else 'always-pass bootstrap',
        'previous': previous['release'] if previous else None,
    }
    (directory / f'{release}.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    temporary = directory / 'active.tmp'
    temporary.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    os.replace(temporary, active_path)
    return manifest


def rollback(directory=None):
    """Restore the previous active release atomically."""
    directory = Path(directory or ROOT / 'models/deployed')
    active = json.loads((directory / 'active.json').read_text(encoding='utf-8'))
    if not active['previous']:
        raise ValueError('There is no previous local release to restore.')
    previous = json.loads((directory / f"{active['previous']}.json").read_text(encoding='utf-8'))
    temporary = directory / 'active.tmp'
    temporary.write_text(json.dumps(previous, indent=2), encoding='utf-8')
    os.replace(temporary, directory / 'active.json')
    return previous
