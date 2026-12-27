import numpy as np
import pandas as pd


def mae(actual, predicted) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def seasonal_naive(train: pd.DataFrame, test: pd.DataFrame, season_days: int) -> np.ndarray:
    history = train.set_index("ds")["y"]
    predictions = []

    for date in test["ds"]:
        lag_date = date - pd.Timedelta(days=season_days)
        if lag_date in history.index:
            predictions.append(history.loc[lag_date])
        else:
            nearest = history.index[history.index.get_indexer([lag_date], method="nearest")[0]]
            predictions.append(history.loc[nearest])

    return np.asarray(predictions, dtype=float)
