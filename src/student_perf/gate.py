"""Candidate acceptance rules; never evaluates on the held-out test split."""
import math
from student_perf.evaluate import metrics
from student_perf.features import FEATURES, TARGET


def check_gate(candidate, champion, config):
    """Verify candidate meets minimum quality thresholds and does not worsen cost."""
    limits = config['gate']
    reasons = []
    for key in ['pr_auc', 'precision', 'recall', 'cost_per_student']:
        if not math.isfinite(candidate[key]):
            reasons.append(f'{key} is not finite')
    if candidate['pr_auc'] < limits['min_pr_auc']:
        reasons.append(f'PR-AUC {candidate["pr_auc"]:.3f} < {limits["min_pr_auc"]:.3f}')
    if candidate['precision'] < limits['min_precision']:
        reasons.append(f'precision {candidate["precision"]:.3f} < {limits["min_precision"]:.3f}')
    if candidate['recall'] < limits['min_recall']:
        reasons.append(f'recall {candidate["recall"]:.3f} < {limits["min_recall"]:.3f}')
    if candidate['cost_per_student'] > limits['max_cost']:
        reasons.append(
            f'cost {candidate["cost_per_student"]:.2f} > {limits["max_cost"]:.2f}'
        )
    if not math.isfinite(champion['cost_per_student']):
        reasons.append('champion cost is not finite')
    elif candidate['cost_per_student'] > champion['cost_per_student'] + 1e-9:
        reasons.append(
            f'cost {candidate["cost_per_student"]:.2f} exceeds champion '
            f'{champion["cost_per_student"]:.2f}'
        )
    return not reasons, reasons or [
        'All limits passed; candidate cost is no higher than champion.'
    ]


def evaluate_bundle(bundle, validation, config):
    """Evaluate a saved model bundle on the validation split."""
    probability = bundle['pipeline'].predict_proba(validation[FEATURES])[:, 1]
    return metrics(validation[TARGET], probability, bundle['threshold'], config)
