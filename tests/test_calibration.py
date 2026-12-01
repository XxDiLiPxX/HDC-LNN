import logging

import numpy as np
import pytest

from hdlnn.eval.calibration import calibrate_threshold


def test_precision_priority_honors_achievable_minimum_precision():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    _, summary = calibrate_threshold(
        labels, scores, method="precision_priority", min_precision=0.8
    )

    assert summary["constraint_met"] is True
    assert summary["selected"]["precision"] >= 0.8


def test_precision_priority_warns_and_selects_closest_unachievable_precision(caplog):
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.95, 0.7, 0.2, 0.9, 0.1])

    with caplog.at_level(logging.WARNING, logger="hdlnn.eval.calibration"):
        _, summary = calibrate_threshold(
            labels, scores, method="precision_priority", min_precision=0.8
        )

    assert summary["constraint_met"] is False
    assert summary["selected"]["precision"] == pytest.approx(0.5)
    assert summary["selected"]["recall"] == pytest.approx(0.5)
    assert "could not meet min_precision=0.8000" in caplog.text
    assert "closest achievable precision=0.5000" in caplog.text
