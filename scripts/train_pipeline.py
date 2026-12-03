"""Train all models, track with MLflow, register aliases, and save candidate/baseline."""
import json
import pandas as pd

from student_perf.cleaning import clean_data, stratified_split
from student_perf.config import ROOT, load_config
from student_perf.evaluate import metrics
from student_perf.features import FEATURES, TARGET, add_features
from student_perf.models import save_bundle
from student_perf.plots import save_evaluation_plots
from student_perf.registry import register_candidates, track_models


def main():
    config = load_config()
    raw = pd.read_csv(ROOT / config['data']['path'])
    frame = add_features(clean_data(raw), config)
    train, validation, test = stratified_split(frame, config)

    bundles, records, best, _, comparison = track_models(train, validation, config)
    _, champion_ver, challenger_ver = register_candidates(records, best)

    save_bundle(bundles[best], ROOT / 'models/candidate.joblib')
    save_bundle(bundles['Always pass'], ROOT / 'models/baseline.joblib')
    save_evaluation_plots(bundles, test, ROOT / 'models/plots')

    test_probs = bundles[best]['pipeline'].predict_proba(test[FEATURES])[:, 1]
    test_scores = metrics(test[TARGET], test_probs, bundles[best]['threshold'], config)

    summary = {
        'best_model': best,
        'champion_version': champion_ver,
        'challenger_version': challenger_ver,
        'validation_comparison': comparison.round(4).to_dict(orient='index'),
        'test_metrics': test_scores,
    }
    (ROOT / 'models/training_summary.json').write_text(
        json.dumps(summary, indent=2),
        encoding='utf-8',
    )
    print(f'Best model: {best} (MLflow champion v{champion_ver}, challenger v{challenger_ver})')
    print('Test metrics:', json.dumps(test_scores, indent=2))


if __name__ == '__main__':
    main()
