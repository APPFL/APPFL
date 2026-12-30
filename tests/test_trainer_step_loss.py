from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import TensorDataset

from appfl.algorithm.trainer import ICEADMMTrainer, IIADMMTrainer, VanillaTrainer


@pytest.mark.parametrize("trainer_cls", [VanillaTrainer, ICEADMMTrainer, IIADMMTrainer])
@pytest.mark.parametrize("steps, expected_loss", [(1, 1.0), (2, 2.5), (3, 2.0)])
def test_step_loss_averages_processed_batches(trainer_cls, steps, expected_loss):
    # Zero inputs and no bias keep predictions at zero. Batch losses repeat 1, 4.
    logger = Mock()
    trainer = trainer_cls(
        model=torch.nn.Linear(1, 1, bias=False),
        loss_fn=torch.nn.MSELoss(),
        metric=lambda y, pred: (y == pred).mean(),
        train_dataset=TensorDataset(torch.zeros(2, 1), torch.tensor([[1.0], [2.0]])),
        train_configs=OmegaConf.create(
            {
                "mode": "step",
                "num_local_steps": steps,
                "train_batch_size": 1,
                "train_data_shuffle": False,
                "optim": "SGD",
                "optim_args": {"lr": 0.1},
            }
        ),
        logger=logger,
    )

    if trainer_cls in (ICEADMMTrainer, IIADMMTrainer):
        trainer.set_weight(1.0)
    trainer.train()

    titles = logger.log_title.call_args.args[0]
    row = logger.log_content.call_args.args[0]
    assert row[titles.index("Train Loss")] == pytest.approx(expected_loss)
