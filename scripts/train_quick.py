"""Fast deterministic CI training producing candidate and baseline bundles."""
import pandas as pd

from student_perf.cleaning import clean_data, stratified_split
from student_perf.config import ROOT, load_config
from student_perf.features import add_features
from student_perf.models import fit_models, save_bundle, select_model


def main():
    config = load_config()
    raw = pd.read_csv(ROOT / config['data']['path'])
    frame = add_features(clean_data(raw), config)
    train, validation, _ = stratified_split(frame, config)

    bundles, comparison = fit_models(train, validation, config)
    winner = select_model(bundles, comparison, config)
    out_dir = ROOT / 'models/ci'
    save_bundle(winner, out_dir / 'candidate.joblib')
    save_bundle(bundles['Always pass'], out_dir / 'reference.joblib')
    print(f'CI trained {winner["name"]} (threshold={winner["threshold"]:.2f})')


if __name__ == '__main__':
    main()
