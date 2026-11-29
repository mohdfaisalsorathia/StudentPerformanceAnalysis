"""Deterministic scikit-learn & LightGBM pipelines plus baseline."""
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from student_perf.evaluate import best_threshold, metrics
from student_perf.features import CATEGORICAL, FEATURES, NUMERIC, TARGET
from student_perf.gate import check_gate


def make_pipeline(name, config, positive_weight=1.0):
    """Build a preprocessing + estimator pipeline for the given model name."""
    seed = config['seed']
    estimators = {
        'Always pass': DummyClassifier(strategy='constant', constant=0),
        'Logistic Regression': LogisticRegression(
            class_weight='balanced',
            max_iter=500,
            random_state=seed,
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=4,
            class_weight='balanced',
            n_jobs=1,
            random_state=seed,
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=100,
            num_leaves=15,
            max_depth=5,
            learning_rate=0.05,
            min_child_samples=15,
            scale_pos_weight=positive_weight,
            n_jobs=1,
            random_state=seed,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        ),
    }
    if name not in estimators:
        raise ValueError(f'Unknown model name: {name}')

    numeric_steps = [('impute', SimpleImputer(strategy='median'))]
    if name == 'Logistic Regression':
        numeric_steps.append(('scale', StandardScaler()))

    categorical_steps = [
        ('impute', SimpleImputer(strategy='constant', fill_value='unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ]

    preprocess = ColumnTransformer(
        [
            ('numeric', Pipeline(numeric_steps), NUMERIC),
            ('categorical', Pipeline(categorical_steps), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform='pandas')

    return Pipeline([('preprocess', preprocess), ('model', estimators[name])])


def fit_models(train, validation, config):
    """Fit all candidate models and the baseline, returning bundles and comparison table."""
    rows, bundles = [], {}
    y_train = train[TARGET]
    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = int((y_train == 0).sum())
    weight = neg_count / pos_count

    names = ['Always pass', 'Logistic Regression', 'Random Forest', 'LightGBM']
    for name in names:
        pipeline = make_pipeline(name, config, weight)
        start = perf_counter()
        pipeline.fit(train[FEATURES], y_train)
        seconds = perf_counter() - start
        probability = pipeline.predict_proba(validation[FEATURES])[:, 1]
        threshold, curve = best_threshold(validation[TARGET], probability, config)
        scores = metrics(validation[TARGET], probability, threshold, config)
        bundles[name] = {
            'pipeline': pipeline,
            'threshold': threshold,
            'name': name,
            'validation_metrics': scores,
            'curve': curve,
            'data_version': config['data']['version'],
        }
        rows.append({
            'model': name,
            'threshold': threshold,
            'train_seconds': seconds,
            **scores,
        })
    return bundles, pd.DataFrame(rows).set_index('model')


def select_model(bundles, table, config):
    """Pick the lowest-cost learned model that passes the quality gate."""
    learned = table.drop(index='Always pass', errors='ignore')
    acceptable = [check_gate(row, row, config)[0] for _, row in learned.iterrows()]
    learned = learned.loc[acceptable]
    if learned.empty:
        raise ValueError('No model meets the configured quality requirements.')
    name = learned.sort_values(
        ['cost_per_student', 'pr_auc'],
        ascending=[True, False],
    ).index[0]
    return bundles[name]


def importance(bundle):
    """Return top 10 feature importances or absolute coefficients for a fitted bundle."""
    model = bundle['pipeline'].named_steps['model']
    values = (
        np.abs(model.coef_[0])
        if hasattr(model, 'coef_')
        else model.feature_importances_
    )
    names = bundle['pipeline'].named_steps['preprocess'].get_feature_names_out()
    return pd.Series(values, index=names).nlargest(10).sort_values()


def save_bundle(bundle, path):
    """Persist a model bundle with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
