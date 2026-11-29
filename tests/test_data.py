import pandas as pd
from student_perf.cleaning import clean_data, stratified_split
from student_perf.config import ROOT, load_config
from student_perf.features import FEATURES, LEAKAGE_COLUMNS, add_features


def test_clean_and_split():
    config = load_config()
    raw = pd.read_csv(ROOT / config['data']['path'])
    cleaned = clean_data(raw)
    assert all(col == col.strip() for col in cleaned.columns)
    assert 'at_risk' in cleaned.columns
    assert set(cleaned['at_risk'].unique()).issubset({0, 1})

    featured = add_features(cleaned, config)
    for col in FEATURES:
        assert col in featured.columns
        assert col not in LEAKAGE_COLUMNS

    train, val, test = stratified_split(featured, config)
    assert len(train) + len(val) + len(test) == len(featured)
    assert len(train) > len(val) and len(val) > 0 and len(test) > 0
