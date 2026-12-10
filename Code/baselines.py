import numpy as np
import pandas as pd


def calculate_baselines(train_df=None, test_df=None):
    """Return MAE and RMSE in minutes for the original regression baselines."""
    if test_df is None:
        raise ValueError("Please provide test_df.")
    if test_df.empty or (train_df is not None and train_df.empty):
        raise ValueError("Training and test data must not be empty.")

    y_true = test_df["arr delay"].to_numpy(dtype=float)
    predictions = {"Baseline A1 - Zero": np.zeros(len(test_df))}
    if train_df is not None:
        median = train_df["arr delay"].median()
        predictions["Baseline A2 - Median"] = np.full(len(test_df), median)
    predictions["Baseline B - Departure Delay"] = test_df["dep delay"].to_numpy(dtype=float)

    results = []
    for name, y_pred in predictions.items():
        errors = y_true - y_pred
        results.append(
            {"Model": name, "MAE": np.mean(np.abs(errors)), "RMSE": np.sqrt(np.mean(errors**2))}
        )
    return pd.DataFrame(results)
