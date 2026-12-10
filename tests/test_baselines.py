import numpy as np
import pandas as pd
import pytest

from Code.baselines import calculate_baselines
from Code.Reading_file import train_test, validation_mask
from Code.train_tree import LABELS, delay_groups, prepare_features


def test_baselines():
    # Different train and test data catch accidentally using the test median.
    train = pd.DataFrame({"arr delay": [1, 1, 1]})
    test = pd.DataFrame({"arr delay": [1, 2, 3, 4, 5], "dep delay": [1, 1, 1, 1, 1]})
    result = calculate_baselines(train, test)
    assert result["RMSE"].tolist() == pytest.approx([np.sqrt(11), np.sqrt(6), np.sqrt(6)])
    assert result["MAE"].tolist() == pytest.approx([3, 2, 2])


def test_year_split_and_features():
    df = pd.DataFrame(
        {
            "month": [1, 9, 10, 11, 12],
            "day": [1] * 5,
            "airline": ["AA"] * 5,
            "origin": ["ABQ"] * 5,
            "dest": ["DFW"] * 5,
            "dep time": [0, 959, 1000, 1630, 2400],
            "distance": [569] * 5,
            "dep delay": [0] * 5,
            "arr delay": [0] * 5,
        }
    )
    train, test = train_test(df)
    val = validation_mask(df)
    assert train.tolist() == [True, True, False, False, False]
    assert val.tolist() == [False, False, True, False, False]
    assert test.tolist() == [False, False, False, True, True]
    x = prepare_features(df)
    assert "arr delay" not in x and "dep delay" not in x
    assert x["dep minutes"].tolist() == [0, 599, 600, 990, 0]


def test_group_boundaries():
    df = pd.DataFrame({"arr delay": [-10, 5, 10, 15, 30, 60]})
    assert delay_groups(df).tolist() == LABELS
