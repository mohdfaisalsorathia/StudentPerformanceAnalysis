from student_perf.config import load_config
from student_perf.gate import check_gate


def test_gate_accepts_good_and_blocks_bad():
    config = load_config()
    champion = {'pr_auc': 0.85, 'precision': 0.80, 'recall': 0.80, 'cost_per_student': 120.0}
    good = {'pr_auc': 0.88, 'precision': 0.82, 'recall': 0.85, 'cost_per_student': 100.0}
    passed, _ = check_gate(good, champion, config)
    assert passed

    bad = {'pr_auc': 0.50, 'precision': 0.50, 'recall': 0.50, 'cost_per_student': 400.0}
    passed_bad, reasons = check_gate(bad, champion, config)
    assert not passed_bad
    assert len(reasons) >= 3
