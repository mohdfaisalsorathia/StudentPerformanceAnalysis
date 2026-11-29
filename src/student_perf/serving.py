"""Load one local release and reuse the exact training feature pipeline."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from student_perf.cleaning import clean_data, stratified_split
from student_perf.config import ROOT, load_config
from student_perf.features import FEATURES, add_features

RAW_FEATURES = [
    'school', 'sex', 'age', 'address', 'famsize', 'Pstatus',
    'Medu', 'Fedu', 'Mjob', 'Fjob', 'reason', 'guardian',
    'traveltime', 'studytime', 'failures', 'schoolsup', 'famsup',
    'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic',
    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
    'absences', 'G1', 'G2',
]


class Predictor:
    """Immutable model snapshot: one request always uses one release."""

    def __init__(self, bundle, manifest, config):
        if bundle.get('data_version') != config['data']['version']:
            raise ValueError('Model and configured dataset versions differ.')
        self.bundle = bundle
        self.manifest = manifest
        self.config = config

    def predict(self, student):
        start = perf_counter()
        frame = add_features(clean_data(pd.DataFrame([student])), self.config)
        score = float(self.bundle['pipeline'].predict_proba(frame[FEATURES])[0, 1])
        threshold = float(self.bundle['threshold'])
        return {
            'risk_score': round(score, 6),
            'threshold': threshold,
            'decision': 'at_risk' if score >= threshold else 'on_track',
            'model': self.bundle['name'],
            'release': self.manifest['release'],
            'data_version': self.bundle['data_version'],
            'latency_ms': round((perf_counter() - start) * 1000, 2),
        }


def load_release(directory=None, config=None):
    """Load and SHA-256 verify the active release from disk."""
    directory = Path(directory or ROOT / 'models/deployed')
    config = config or load_config()
    manifest = json.loads((directory / 'active.json').read_text(encoding='utf-8'))
    path = directory / manifest['artifact']
    if path.resolve().parent != directory.resolve():
        raise ValueError('Release artifact must be inside its release directory.')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest['sha256']:
        raise ValueError('Release checksum does not match the model file.')
    return Predictor(joblib.load(path), manifest, config)


class Replay:
    """Deterministic validation-only replay; target labels never enter the predictor."""

    def __init__(self, data_path=None, config=None):
        self.config = config or load_config()
        raw = pd.read_csv(data_path or ROOT / self.config['data']['path'])
        _, validation, _ = stratified_split(clean_data(raw), self.config)
        order = np.random.default_rng(self.config['seed']).permutation(len(validation))
        self.frame = validation.iloc[order].reset_index(drop=True)
        self.on_track = self.frame.loc[self.frame.at_risk == 0].reset_index(drop=True)
        self.at_risk = self.frame.loc[self.frame.at_risk == 1].reset_index(drop=True)
        if self.on_track.empty or self.at_risk.empty:
            raise ValueError('Replay requires both classes in the validation split.')

    def sample(self, mode, offset):
        if mode == 'natural':
            row = self.frame.iloc[offset % len(self.frame)]
        else:
            use_risk = mode == 'at_risk' or (mode == 'balanced' and offset % 2 == 1)
            pool = self.at_risk if use_risk else self.on_track
            index = offset // 2 if mode == 'balanced' else offset
            row = pool.iloc[index % len(pool)]
        values = json.loads(row[RAW_FEATURES].to_json())
        return {
            'student': values,
            'actual_at_risk': bool(row.at_risk),
            'actual_g3': int(row.G3) if 'G3' in row else None,
            'source': 'validation split replay',
            'position': offset,
        }

    def info(self):
        return {
            'rows': len(self.frame),
            'at_risk_rate': float(self.frame.at_risk.mean()),
        }
