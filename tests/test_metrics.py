import numpy as np
from student_perf.config import load_config
from student_perf.evaluate import best_threshold, metrics


def test_metrics_and_threshold():
    config = load_config()
    y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 0])
    probs = np.array([0.1, 0.2, 0.15, 0.85, 0.9, 0.75, 0.3, 0.25, 0.8, 0.05])
    threshold, table = best_threshold(y, probs, config)
    assert 0.05 <= threshold <= 0.95
    assert not table.empty
    scores = metrics(y, probs, threshold, config)
    assert scores['pr_auc'] > 0.8
    assert scores['cost_per_student'] >= 0.0
