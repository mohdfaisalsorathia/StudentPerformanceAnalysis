"""Shared metric definitions for training, MLflow tracking, and quality gates."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics(y, probability, threshold, config):
    """Compute classification, ranking, and cost metrics for at-risk student detection."""
    y_arr = np.asarray(y).astype(int)
    prob_arr = np.asarray(probability, dtype=float)
    predicted = prob_arr >= threshold
    tn, fp, fn, tp = confusion_matrix(y_arr, predicted, labels=[0, 1]).ravel()
    cost = (
        fn * config['costs']['missed_at_risk']
        + fp * config['costs']['false_alarm']
    ) / max(len(y_arr), 1)
    return {
        'accuracy': float(accuracy_score(y_arr, predicted)),
        'precision': float(precision_score(y_arr, predicted, zero_division=0)),
        'recall': float(recall_score(y_arr, predicted, zero_division=0)),
        'f1': float(f1_score(y_arr, predicted, zero_division=0)),
        'pr_auc': float(average_precision_score(y_arr, prob_arr)),
        'roc_auc': float(roc_auc_score(y_arr, prob_arr)),
        'cost_per_student': float(cost),
        'alerts': int(tp + fp),
    }


def threshold_table(y, probability, config):
    """Evaluate a fixed grid of thresholds on validation probabilities."""
    settings = config['thresholds']
    thresholds = np.linspace(settings['min'], settings['max'], settings['count'])
    y_bool = np.asarray(y).astype(bool)
    predicted = np.asarray(probability)[:, None] >= thresholds
    tp = (predicted & y_bool[:, None]).sum(axis=0)
    fp = (predicted & ~y_bool[:, None]).sum(axis=0)
    fn = ((~predicted) & y_bool[:, None]).sum(axis=0)
    alert_rate = predicted.mean(axis=0)
    cost = (
        fn * config['costs']['missed_at_risk']
        + fp * config['costs']['false_alarm']
    ) / max(len(y_bool), 1)
    table = pd.DataFrame({
        'threshold': thresholds,
        'precision': tp / np.maximum(tp + fp, 1),
        'recall': tp / max(y_bool.sum(), 1),
        'cost_per_student': cost,
        'alert_rate': alert_rate,
    })
    table['within_budget'] = alert_rate <= config['alert_budget_per_cohort']
    return table


def best_threshold(y, probability, config):
    """Select the lowest-cost threshold within the intervention alert budget."""
    table = threshold_table(y, probability, config)
    eligible = table.loc[table.within_budget]
    if eligible.empty:
        raise ValueError('No threshold satisfies the cohort alert budget.')
    high_precision = eligible.loc[eligible.precision >= config['thresholds']['min_precision']]
    if not high_precision.empty:
        eligible = high_precision
    best = eligible.sort_values(['cost_per_student', 'threshold']).iloc[0]
    return float(best.threshold), table
