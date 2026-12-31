"""Check B2AI-Voice partitioning with and without a pooled feature cache."""

import runpy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def partition_files(tmp_path):
    relative = Path("resources/configs/b2ai_voice/partition_data.py")
    script = tmp_path / relative
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "examples" / relative, script)

    data = tmp_path / "datasets/RawData/b2ai-voice"
    data.mkdir(parents=True)
    return script, data


def test_partition_nested_parquet_spectrograms(partition_files):
    pytest.importorskip("pyarrow")
    script, data = partition_files
    (data / "phenotype.tsv").write_text(
        "participant_id\tsex_at_birth\teligible_studies___1\teligible_studies___2\t"
        "eligible_studies___3\teligible_studies___4\n"
        "sample\tFemale\t1\t\t\t\n"
    )
    # Each recording has 201 frequency bins, but the number of frames can vary.
    bins = np.arange(201, dtype=np.float32)
    pd.DataFrame(
        {
            "participant_id": ["sample", "sample"],
            "spectrogram": [
                np.column_stack((bins, bins + 2)).tolist(),
                bins[:, None].tolist(),
            ],
        }
    ).to_parquet(data / "spectrogram.parquet", engine="pyarrow", index=False)

    runpy.run_path(str(script))

    with np.load(data / "partitioned_data/client_0/data.npz") as client:
        features = client["X"]
        assert features.shape == (2, 402)
        assert features.dtype == np.float32
        np.testing.assert_array_equal(features[0], np.r_[bins + 1, np.ones(201)])
        np.testing.assert_array_equal(features[1], np.r_[bins, np.zeros(201)])


def test_repartition_uses_current_labels(partition_files):
    script, data = partition_files
    # The recording order differs from the metadata order and includes a repeat.
    features = np.arange(4 * 402, dtype=np.float32).reshape(4, 402)
    np.savez(
        data / "spectrogram_pooled_cache.npz",
        X=features,
        pids=["sample", "excluded", "other", "sample"],
        y=[0, 1, 0, 0],
    )
    (data / "phenotype.tsv").write_text(
        "participant_id\tsex_at_birth\teligible_studies___1\teligible_studies___2\t"
        "eligible_studies___3\teligible_studies___4\n"
        "other\tFemale\t\t\t\t\n"
        "sample\tMale\t1\t1\t\t\n"
        "excluded\t\t1\t\t\t\n"
    )

    runpy.run_path(str(script))

    with np.load(data / "partitioned_data/client_4/data.npz") as held_out:
        np.testing.assert_array_equal(held_out["y"], [1, 0, 1])
        np.testing.assert_array_equal(held_out["pids"], ["sample", "other", "sample"])
        np.testing.assert_array_equal(held_out["X"], features[[0, 2, 3]])
    with np.load(data / "partitioned_data/client_0/data.npz") as empty:
        assert empty["y"].size == 0
        assert empty["y"].dtype == np.int64
