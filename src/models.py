"""Logistic regression (kept as the final model) and gradient boosting (as a challenger)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config, features


def logistic():
    # A large C means almost no penalty, so the coefficients can be read as plain odds ratios.
    return LogisticRegression(C=1000, max_iter=5000)


def boosting():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=8, min_samples_leaf=40, random_state=config.SEED)


def out_of_fold(model, X, y) -> np.ndarray:
    """Predictions for every training customer, each made by a model that did not see that customer."""
    folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    return cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]


def odds_ratios(model, columns) -> pd.DataFrame:
    """How each characteristic multiplies the odds of leaving, compared with the base customer.

    2.0 = doubles the odds. 0.5 = halves them. 1.0 = no difference.
    """
    table = pd.DataFrame({"feature": [features.label(c) for c in columns], "odds_ratio": np.exp(model.coef_[0])})
    return table.sort_values("odds_ratio", ascending=False).reset_index(drop=True)
