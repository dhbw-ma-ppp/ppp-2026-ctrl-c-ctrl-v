import pandas as pd
import numpy as np

from Reading_file import load_data

df = load_data()

def calculate_baselines(test_df, train_df=None):

    # Tatsächliche Ankunftsverspätungen
    y_true = test_df["arr delay"].to_numpy()

    # Baseline A1: Immer 0 Minuten Verspätung
    predictions = {
        "Baseline A1 - Zero": np.zeros(len(test_df))
    }

    # Baseline A2: Median der Trainingsdaten
    if train_df is not None:
        median = train_df["arr delay"].median()

        predictions["Baseline A2 - Median"] = np.full(
            len(test_df), median
        )

    # Baseline B: Abflugverspätung übernehmen
    predictions["Baseline B - Departure Delay"] = (
        test_df["dep delay"].to_numpy()
    )

    results = []

    for name, y_pred in predictions.items():

        # Vorhersagefehler
        errors = y_true - y_pred

        # Evaluationsmetriken
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse
        })

    return pd.DataFrame(results)


print(calculate_baselines(df, train_df=None))