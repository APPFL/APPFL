from collections import OrderedDict
from unittest.mock import Mock, patch

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import TensorDataset

from appfl.algorithm.trainer import FedProxTrainer


@pytest.mark.parametrize("mode", ["step", "epoch"])
@pytest.mark.parametrize("mu, expected", [(0.0, 0.36), (1.0, 0.34)])
def test_fedprox_penalty_with_data_parallel(mode, mu, expected):
    model = nn.Linear(1, 1, bias=False)
    trainer = FedProxTrainer(
        model=model,
        train_dataset=TensorDataset(torch.ones(2, 1), torch.ones(2, 1)),
        train_configs=OmegaConf.create(
            dict(
                device="cpu",
                mode=mode,
                num_local_epochs=1,
                num_local_steps=2,
                train_batch_size=1,
                train_data_shuffle=False,
                optim="SGD",
                optim_args={"lr": 0.1},
                mu=mu,
            )
        ),
        loss_fn=nn.MSELoss(),
        metric=lambda y_true, y_pred: (y_true == y_pred).mean(),
        logger=Mock(),
    )
    trainer.load_parameters({"weight": torch.zeros(1, 1)})

    # Reproduce DataParallel's module.weight name and unwrapping on CPU.
    trainer.device_config = {"device_type": "gpu-multi", "device_ids": [0, 1]}
    with patch(
        "appfl.algorithm.trainer.vanilla_trainer.apply_model_device",
        return_value=nn.Sequential(OrderedDict(module=model)),
    ):
        trainer.train()

    # The first step reaches 0.2. Only the second step sees a nonzero penalty.
    state, _ = trainer.get_parameters()
    assert state["weight"].item() == pytest.approx(expected)
