"""Each client must reconstruct the same partition from its own process."""

import random

import numpy as np
import pandas as pd
import pytest

from appfl.misc.data import column_based_partition_df


@pytest.fixture(autouse=True)
def restore_rngs():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@pytest.mark.parametrize("devices", [1, 2, 4, 6])
def test_independent_clients_cover_each_row_once(devices):
    frame = pd.DataFrame({"device": np.arange(64) % devices, "label": range(64)})
    np.random.seed(99)
    reference = column_based_partition_df(frame, 4, "label", "device")
    labels = []
    for client in range(4):
        np.random.seed(100 + client)
        part = column_based_partition_df(frame, 4, "label", "device")[client]
        labels.extend(part["label"])
        pd.testing.assert_frame_equal(part, reference[client])
    assert sorted(labels) == list(range(len(frame)))


@pytest.mark.parametrize("seed", [None, -3, 42])
def test_split_rows_with_repeated_index_labels(seed):
    frame = pd.DataFrame({"device": 1, "label": range(8)}, index=[0] * 8)
    parts = column_based_partition_df(frame, 4, "label", "device", random_seed=seed)
    assert all(len(part) for part in parts)
    pd.testing.assert_frame_equal(pd.concat(parts).sort_values("label"), frame)


def test_partition_preserves_global_random_state():
    frame = pd.DataFrame({"device": 1, "label": range(16)})
    random.seed(7)
    np.random.seed(7)
    column_based_partition_df(frame, 3, "label", "device")
    assert random.random() == random.Random(7).random()
    assert np.random.random() == np.random.RandomState(7).random()
