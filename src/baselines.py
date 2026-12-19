"""Referenční modely bez obrazového vstupu a metriky MAE a RMSE.

Konstantní průměr, lineární regrese a gradient boosting z knihovny scikit-learn.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression


def evaluate(y_true, y_pred) -> dict:
    """Spočítá MAE a RMSE na log škále."""
    error = np.asarray(y_pred) - np.asarray(y_true)
    return {"MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean())}


def run_baselines(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame,
                  y_val: pd.Series, seed: int) -> dict:
    """Natrénuje baseline na trénovací množině a vyhodnotí je na validační.

    Průměr a lineární regrese jsou deterministické, vliv seedu má jen gradient boosting.

    Returns:
        Slovník {název modelu: metriky z evaluate()}.
    """
    predictions = {
        "Průměr": np.full(len(y_val), y_train.mean()),
        "Lineární regrese": LinearRegression().fit(X_train, y_train).predict(X_val),
        "Gradient boosting": HistGradientBoostingRegressor(random_state=seed).fit(X_train, y_train).predict(X_val),
    }
    return {name: evaluate(y_val, pred) for name, pred in predictions.items()}
