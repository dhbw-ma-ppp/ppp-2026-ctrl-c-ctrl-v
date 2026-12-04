"""Checks that the libraries are installed. Replace it with your own tests in this folder."""

import pandas as pd
from Code.Reading_file import load_sample_data

df_sample_data = load_sample_data()


def test_libraries_are_installed():
    import fastapi
    import pandas
    import sklearn

    assert fastapi and pandas and sklearn


def test_csv_loaded():
    raw_df = pd.read_csv("data/sample_data.csv", sep=";")

    assert isinstance(df_sample_data, pd.DataFrame)
    assert list(df_sample_data.columns) == list(raw_df.columns)


def test_empty_values_removed():
    raw_df = pd.read_csv("data/sample_data.csv", sep=";")

    expected_df = raw_df.dropna()

    pd.testing.assert_frame_equal(df_sample_data, expected_df)


def test_nan_rows_removed():
    assert not df_sample_data.isna().any().any()
