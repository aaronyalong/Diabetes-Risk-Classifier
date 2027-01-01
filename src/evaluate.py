"""Score the untuned and tuned models and print the results table.

Run from the repository root, after src/train.py:  python src/evaluate.py
Writes metrics.csv to artifacts/.
"""
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from data import ARTIFACTS_DIR, RANDOM_STATE, load_data, split
from features import FEATURE_SETS, scale_all_rows, select
from train import MODEL_NAMES, class_ratio, model_path, untuned_models


def scores(y_true, y_pred, y_prob):
    """The six metrics for one set of predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def fit_and_score(model, X_train, y_train, X_test, y_test):
    model = clone(model).fit(X_train, y_train)
    return scores(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])


def cv_scores(model, X, y):
    """Mean of each metric over stratified 5-fold cross-validation."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = [
        fit_and_score(model, X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test])
        for train, test in cv.split(X, y)
    ]
    return pd.DataFrame(folds).mean().to_dict()


def main():
    X, y = load_data()

    rows = []

    def add(feature_set, key, tuning, evaluation, result):
        rows.append(
            {
                "feature_set": feature_set,
                "model": MODEL_NAMES[key],
                "tuning": tuning,
                "evaluation": evaluation,
                **result,
            }
        )

    for feature_set in FEATURE_SETS:
        X_scaled = scale_all_rows(select(X, feature_set))
        X_train, X_test, y_train, y_test = split(X_scaled, y)

        # As in the original notebook, XGBoost's class ratio comes from the
        # training rows for the single split and from all rows for CV.
        for key, model in untuned_models(class_ratio(y_train)).items():
            result = fit_and_score(model, X_train, y_train, X_test, y_test)
            add(feature_set, key, "untuned", "single split", result)

        for key, model in untuned_models(class_ratio(y)).items():
            add(feature_set, key, "untuned", "5-fold CV, all rows", cv_scores(model, X_scaled, y))

        for key in MODEL_NAMES:
            tuned = joblib.load(model_path(feature_set, key))
            add(feature_set, key, "tuned", "5-fold CV, all rows", cv_scores(tuned, X_scaled, y))

    table = pd.DataFrame(rows)
    table.to_csv(ARTIFACTS_DIR / "metrics.csv", index=False)
    print(table.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
