"""The B2AI-Voice example reserves partition 4 for validation."""

import runpy
from pathlib import Path

import numpy as np
import pytest

LOADER = (
    Path(__file__).resolve().parents[1]
    / "examples/resources/dataset/b2ai_voice_dataset.py"
)
get_b2ai_voice = runpy.run_path(str(LOADER))["get_b2ai_voice"]


def write_partition(root, index, label, **arrays):
    folder = root / f"client_{index}"
    folder.mkdir()
    np.savez(
        folder / "data.npz", X=np.array([[0.0], [2.0]]), y=[label, label], **arrays
    )


@pytest.mark.parametrize("client_id", [4, "4"])
def test_validation_partition_cannot_be_used_for_training(tmp_path, client_id):
    write_partition(tmp_path, 4, 1)
    with pytest.raises(ValueError, match="validation"):
        get_b2ai_voice(client_id, tmp_path)


@pytest.mark.parametrize("client_id", range(4))
def test_training_clients_share_the_validation_partition(tmp_path, client_id):
    write_partition(tmp_path, client_id, 0)
    write_partition(tmp_path, 4, 1)
    train, validation = get_b2ai_voice(client_id, tmp_path)
    assert train.data_label.tolist() == [0, 0]
    assert validation.data_label.tolist() == [1, 1]


@pytest.mark.parametrize(
    "first, shared_id, last", [("a", "participant-b", "c"), (1, 0, 2)]
)
def test_participant_cannot_appear_in_both_partitions(tmp_path, first, shared_id, last):
    # An updated training partition can be paired with an old validation file.
    write_partition(tmp_path, 0, 0, pids=[first, shared_id])
    write_partition(tmp_path, 4, 1, pids=[shared_id, last])
    with pytest.raises(ValueError, match="participant") as error:
        get_b2ai_voice(0, tmp_path)
    assert str(shared_id) not in str(error.value)


def test_repeated_recordings_within_each_partition_are_valid(tmp_path):
    write_partition(tmp_path, 0, 0, pids=["a", "a"])
    write_partition(tmp_path, 4, 1, pids=["b", "b"])
    train, validation = get_b2ai_voice(0, tmp_path)
    assert len(train) == len(validation) == 2
