"""Single configuration loader and hash helper."""
import hashlib
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    target = Path(path) if path else ROOT / 'config.yaml'
    with open(target, 'r', encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def config_hash(path=None):
    target = Path(path) if path else ROOT / 'config.yaml'
    return hashlib.sha256(target.read_bytes()).hexdigest()[:12]
