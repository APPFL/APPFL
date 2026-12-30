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


def write_partition(root, index, label):
    folder = root / f"client_{index}"
    folder.mkdir()
    np.savez(folder / "data.npz", X=np.array([[0.0], [2.0]]), y=[label, label])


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
