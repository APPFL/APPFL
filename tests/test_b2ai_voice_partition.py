"""Check the first run of the B2AI-Voice partition script without a pooled cache."""

import runpy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_partition_nested_parquet_spectrograms(tmp_path):
    pytest.importorskip("pyarrow")
    relative = Path("resources/configs/b2ai_voice/partition_data.py")
    script = tmp_path / relative
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "examples" / relative, script)

    data = tmp_path / "datasets/RawData/b2ai-voice"
    data.mkdir(parents=True)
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
