import pandas as pd
from student_perf.cleaning import clean_data, stratified_split
from student_perf.config import ROOT, load_config
from student_perf.features import add_features
from student_perf.models import fit_models, select_model


def test_fit_and_select_model():
    config = load_config()
    raw = pd.read_csv(ROOT / config['data']['path'])
    frame = add_features(clean_data(raw), config)
    train, val, _ = stratified_split(frame, config)
    bundles, table = fit_models(train, val, config)
    assert 'Always pass' in bundles
    assert 'LightGBM' in bundles
    winner = select_model(bundles, table, config)
    assert winner['name'] != 'Always pass'
    assert winner['validation_metrics']['pr_auc'] >= config['gate']['min_pr_auc']
