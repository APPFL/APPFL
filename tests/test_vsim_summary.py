"""Check how the vsim CLI reports intermittent global evaluations."""

from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def log_accuracy(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples/vsim")
    )
    from run_vsim import log_global_accuracy

    return log_global_accuracy


@pytest.mark.parametrize(
    "mode,step,last",
    [("async", "epoch", 4), ("sync_count", "round", 3), ("sync_window", "round", 3)],
)
def test_last_evaluated_step(log_accuracy, mode, step, last):
    history = [
        {step: last - 2, "global_val_accuracy": 84.0},
        {step: last - 1},
        {step: last, "global_val_accuracy": 0.0},
        {step: last + 1},
    ]
    logger = Mock()
    log_accuracy(history, mode, logger)
    logger.info.assert_called_with(
        f"GLOBAL last evaluated {step}={last} | val_accuracy=0.00 | max=84.00"
    )
    if mode == "async":
        logger.info.assert_any_call("GLOBAL val_accuracy curve -> e2:84.0 e4:0.0")


def test_no_global_evaluation(log_accuracy):
    logger = Mock()
    log_accuracy([{"epoch": 1, "val_accuracy": 95.0}], "async", logger)
    logger.info.assert_not_called()
