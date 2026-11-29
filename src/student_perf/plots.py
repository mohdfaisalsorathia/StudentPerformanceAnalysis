"""Diagnostic and evaluation plots for student performance modeling."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

from student_perf.features import FEATURES, TARGET
from student_perf.models import importance


def save_evaluation_plots(bundles, test_df, output_dir):
    """Save PR curve, ROC curve, and top feature importance plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_test = test_df[TARGET]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, bundle in bundles.items():
        if name == 'Always pass':
            continue
        probs = bundle['pipeline'].predict_proba(test_df[FEATURES])[:, 1]
        PrecisionRecallDisplay.from_predictions(y_test, probs, name=name, ax=axes[0])
        RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=axes[1])
    axes[0].set_title('Precision-Recall Curve (Test)')
    axes[1].set_title('ROC Curve (Test)')
    fig.tight_layout()
    fig.savefig(output_dir / 'curves.png', dpi=150)
    plt.close(fig)

    learned = [b for n, b in bundles.items() if n != 'Always pass']
    if learned:
        best = min(learned, key=lambda b: b['validation_metrics']['cost_per_student'])
        imp = importance(best)
        fig, ax = plt.subplots(figsize=(8, 5))
        imp.plot(kind='barh', ax=ax, color='#2563eb')
        ax.set_title(f'Top 10 Features - {best["name"]}')
        fig.tight_layout()
        fig.savefig(output_dir / 'feature_importance.png', dpi=150)
        plt.close(fig)
