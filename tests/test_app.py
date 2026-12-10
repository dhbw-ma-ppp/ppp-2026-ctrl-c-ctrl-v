from datetime import date, time

import numpy as np
import pandas as pd
import pytest

from Code.app import predict_flight
from Code.train_tree import FEATURES, LABELS


class ExampleModel:
    """Small stand-in for CatBoost, so CI does not need large data or model files."""

    classes_ = LABELS[::-1]

    def predict_proba(self, features):
        assert features.columns.tolist() == FEATURES
        assert features.iloc[0]["dep minutes"] == 960
        return np.array([[0.05, 0.1, 0.15, 0.1, 0.1, 0.5]])


@pytest.fixture
def routes():
    return pd.DataFrame(
        [{"origin": "ABQ", "dest": "DFW", "airline": "AA", "distance": 569, "flights": 20}]
    )


def test_prediction(routes):
    p, distance, n = predict_flight(
        ExampleModel(), routes, "ABQ", "DFW", "AA", date(2025, 12, 10), time(16)
    )
    assert p.index.tolist() == LABELS
    assert p.between(0, 1).all()
    assert p.sum() == pytest.approx(1.0)
    assert p.iloc[3:].sum() == pytest.approx(0.3)
    assert p.iloc[-1] == pytest.approx(0.05)
    assert distance == 569 and n == 20


def test_unknown_route(routes):
    with pytest.raises(ValueError):
        predict_flight(ExampleModel(), routes, "XXX", "DFW", "AA", date(2025, 12, 10), time(16))
