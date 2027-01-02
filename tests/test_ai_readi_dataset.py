"""A preloaded image must belong to the current row of the AI-READI split."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

LOADER = (
    Path(__file__).resolve().parents[1]
    / "examples/resources/dataset/ai_readi_dataset.py"
)
get_ai_readi = runpy.run_path(str(LOADER))["get_ai_readi"]


@pytest.fixture
def labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "cfp_images"
    folder.mkdir()
    rows = []
    for i in range(8):
        name = f"{i}.png"
        Image.new("RGB", (2, 2), (30 * i, 0, 0)).save(folder / name)
        rows.append((name, i % 2, "train" if i < 4 else "val"))
    frame = pd.DataFrame(rows, columns=["file_path", "device", "partition"])
    frame.to_csv(folder / "labels.tsv", sep="\t", index=False)
    return frame


def check_against_disk(**kwargs):
    direct = get_ai_readi(preload=False, **kwargs)
    cached = get_ai_readi(**kwargs)
    for expected, actual in zip(direct, cached):
        assert len(expected) == len(actual)
        for i in range(len(expected)):
            image, label = expected[i]
            cached_image, cached_label = actual[i]
            assert torch.equal(image, cached_image)
            assert label == cached_label


@pytest.mark.parametrize("first,second", [(0.5, None), (None, 0.5)])
def test_change_sampling_factor(labels, first, second):
    get_ai_readi(1, 0, sampling_factor=first)
    check_against_disk(num_clients=1, client_id=0, sampling_factor=second)


@pytest.mark.parametrize("partition", ["train", "val"])
def test_reorder_same_size_split(labels, partition):
    get_ai_readi(1, 0)
    indices = labels.index[labels.partition == partition]
    order = labels.index.to_numpy(copy=True)
    order[indices] = indices[::-1]
    labels.iloc[order].to_csv("cfp_images/labels.tsv", sep="\t", index=False)
    check_against_disk(num_clients=1, client_id=0)


def test_move_images_between_splits(labels):
    get_ai_readi(1, 0)
    labels.loc[[0, 4], "partition"] = ["val", "train"]
    labels.to_csv("cfp_images/labels.tsv", sep="\t", index=False)
    check_against_disk(num_clients=1, client_id=0)


def test_change_client_count(labels):
    get_ai_readi(2, 1)
    check_against_disk(num_clients=4, client_id=1)


def test_reuse_images_after_label_edit(labels, monkeypatch):
    get_ai_readi(1, 0)
    labels["device"] = 1 - labels["device"]
    labels.to_csv("cfp_images/labels.tsv", sep="\t", index=False)

    def unexpected_read(*args, **kwargs):
        pytest.fail("Unchanged image paths should hit the cache")

    monkeypatch.setattr(Image, "open", unexpected_read)
    train, val = get_ai_readi(1, 0)
    assert train[0][1] == val[0][1] == 1


def test_empty_client_partition(labels):
    train, _ = get_ai_readi(5, 4)
    assert len(train) == 0
