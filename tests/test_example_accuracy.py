from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

_METRIC = Path(__file__).resolve().parents[1] / "examples" / "resources" / "metric"
accuracy = run_path(str(_METRIC / "acc.py"))["accuracy"]


@pytest.mark.parametrize("column", [False, True])
@pytest.mark.parametrize(
    "labels, expected",
    [([0, 1, 1], 100), ([0, 0, 1], 200 / 3)],
)
def test_accuracy_compares_one_label_per_example(column, labels, expected):
    logits = np.array([[8, 1], [1, 8], [1, 8]])
    target = np.array(labels)
    if column:
        target = target[:, None]
    assert accuracy(target, logits) == pytest.approx(expected)


def test_accuracy_single_example():
    assert accuracy(np.array([[1]]), np.array([[0, 1]])) == 100


@pytest.mark.parametrize("column", [False, True])
def test_accuracy_rounds_flat_predictions(column):
    labels = np.array([0, 1, 1])
    if column:
        labels = labels[:, None]
    assert accuracy(labels, np.array([0.1, 0.9, 0.7])) == 100


@pytest.mark.parametrize("labels", [[[0, 1]], [0]])
def test_accuracy_rejects_mismatched_labels(labels):
    with pytest.raises(ValueError, match="one label"):
        accuracy(np.array(labels), np.array([[1, 0], [0, 1]]))
