import pandas as pd
import numpy as np

from Reading_file import load_data


def calculate_baselines(train_df=None, test_df=None):

    # Actual arrival delays
    y_true = test_df["arr delay"].to_numpy()

    # Baseline A1: Always 0 minutes delay
    predictions = {"Baseline A1 - Zero": np.zeros(len(test_df))}

    # Baseline A2: Median of the training data
    if train_df is not None:
        median = train_df["arr delay"].median()

        predictions["Baseline A2 - Median"] = np.full(len(test_df), median)

    # Baseline B: Use departure delay
    predictions["Baseline B - Departure Delay"] = test_df["dep delay"].to_numpy()

    results = []

    for name, y_pred in predictions.items():
        # Vorhersagefehler
        errors = y_true - y_pred

        # Evaluationsmetriken
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors**2))

        results.append({"Model": name, "MAE": mae, "RMSE": rmse})

    return pd.DataFrame(results)


print(calculate_baselines(load_data(), train_df=None))
