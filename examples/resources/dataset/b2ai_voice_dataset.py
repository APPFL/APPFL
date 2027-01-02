import os
import numpy as np
import torch
from appfl.misc.data import Dataset


def get_b2ai_voice(client_id: int, dataset_path: str, **kwargs):
    """
    Load pre-partitioned B2AI-Voice spectrogram features for a given FL client.

    4 training clients (single-cohort disease groups):
      0 - Voice Disorders      (94 participants,  3261 recordings)
      1 - Neurological         (69 participants,  3498 recordings)
      2 - Mood / Psychiatric   (22 participants,   670 recordings)
      3 - Respiratory          (77 participants,  2289 recordings)

    Shared validation set (all clients):
      Multi-cohort / Controls  (175 participants, 6863 recordings)
      Loaded from client_4/data.npz — not used for training.

    Features: 402-dim vector (mean + std pooled from 201-freq spectrogram over time).
    Labels:   0 = Female, 1 = Male  (sex_at_birth from phenotype.tsv)

    Returns:
        (train_dataset, val_dataset) as appfl.misc.data.Dataset objects
    """
    if str(client_id) == "4":
        raise ValueError(
            "client_4 is reserved for validation. Use client_id 0 through 3 for training."
        )

    train_path = os.path.join(dataset_path, f"client_{client_id}", "data.npz")
    val_path = os.path.join(dataset_path, "client_4", "data.npz")
    with np.load(train_path) as train_cache, np.load(val_path) as val_cache:
        # The partition script saves an ID per recording. IDs are optional.
        if "pids" in train_cache.files and "pids" in val_cache.files:
            if np.intersect1d(train_cache["pids"], val_cache["pids"]).size:
                raise ValueError(
                    "Training and validation share participants. "
                    "Regenerate both partitions together."
                )

        X_train = train_cache["X"].astype(np.float32)  # (N, 402)
        y_train = train_cache["y"].astype(np.int64)  # (N,)
        X_val = val_cache["X"].astype(np.float32)
        y_val = val_cache["y"].astype(np.int64)

    # Normalize using train statistics only
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    train_dataset = Dataset(
        torch.FloatTensor(X_train),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_dataset = Dataset(
        torch.FloatTensor(X_val),
        torch.tensor(y_val, dtype=torch.long),
    )
    return train_dataset, val_dataset
