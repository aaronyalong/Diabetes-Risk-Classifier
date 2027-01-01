"""Tune each model with a grid search on the training split and save the results.

Run from the repository root:  python src/train.py
Writes the tuned models and tuning.json to artifacts/.
"""
import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from xgboost import XGBClassifier

from data import ARTIFACTS_DIR, RANDOM_STATE, load_data, split
from features import FEATURE_SETS, scale_all_rows, select

MODEL_NAMES = {
    "logreg": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svc": "SVC",
}

PARAM_GRIDS = {
    "logreg": {
        "C": [0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear"],
    },
    "random_forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
    "xgboost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1, 0.2],
        "subsample": [0.8, 1.0],
    },
    "svc": {
        "C": [0.1, 1, 10, 100],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
    },
}


def class_ratio(y):
    """Negatives per positive. XGBoost uses it to weight the positive class."""
    return (y == 0).sum() / (y == 1).sum()


def untuned_models(scale_pos_weight):
    """The four models with default hyperparameters and class weighting."""
    return {
        "logreg": LogisticRegression(
            random_state=RANDOM_STATE, class_weight="balanced", solver="liblinear"
        ),
        "random_forest": RandomForestClassifier(
            random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "xgboost": XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
        ),
        "svc": SVC(random_state=RANDOM_STATE, class_weight="balanced", probability=True),
    }


def model_path(feature_set, model_key):
    return ARTIFACTS_DIR / f"{feature_set}_{model_key}.pkl"


def tune(X_train, y_train, scale_pos_weight):
    """Grid-search every model with 5-fold CV on the training rows, scored by ROC-AUC."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = untuned_models(scale_pos_weight)
    models["logreg"].set_params(max_iter=1000)

    searches = {}
    for key, model in models.items():
        search = GridSearchCV(model, PARAM_GRIDS[key], scoring="roc_auc", cv=cv, n_jobs=-1)
        searches[key] = search.fit(X_train, y_train)
    return searches


def main():
    X, y = load_data()
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    summary = {}
    for feature_set in FEATURE_SETS:
        X_scaled = scale_all_rows(select(X, feature_set))
        X_train, _, y_train, _ = split(X_scaled, y)

        # As in the original notebook, the class ratio comes from all rows.
        searches = tune(X_train, y_train, class_ratio(y))

        summary[feature_set] = {}
        for key, search in searches.items():
            joblib.dump(search.best_estimator_, model_path(feature_set, key))
            summary[feature_set][key] = {
                "best_params": search.best_params_,
                "best_cv_roc_auc": search.best_score_,
            }
            print(
                f"{feature_set:10s} {MODEL_NAMES[key]:20s} "
                f"CV ROC-AUC {search.best_score_:.4f}  {search.best_params_}"
            )

    (ARTIFACTS_DIR / "tuning.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
