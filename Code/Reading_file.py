"""Read and split the BTS flight data."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_data(filename="data_2025.csv"):
    """Keep the original row index for compatibility with the course tests."""
    return pd.read_csv(DATA_DIR / filename, sep=";").dropna()


def load_sample_data():
    return load_data("sample_data.csv")


def train_test(loaded_data):
    """Boolean masks for training and testing the annual dataset."""
    return loaded_data["month"] <= 9, loaded_data["month"] >= 11


def validation_mask(loaded_data):
    return loaded_data["month"] == 10
