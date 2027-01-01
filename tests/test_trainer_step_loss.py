from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import IterableDataset, TensorDataset

from appfl.algorithm.trainer import ICEADMMTrainer, IIADMMTrainer, VanillaTrainer


def step_trainer(trainer_cls, steps, dataset):
    trainer = trainer_cls(
        model=torch.nn.Linear(1, 1, bias=False),
        loss_fn=torch.nn.MSELoss(),
        metric=lambda y, pred: (y == pred).mean(),
        train_dataset=dataset,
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
        logger=Mock(),
    )

    if trainer_cls in (ICEADMMTrainer, IIADMMTrainer):
        trainer.set_weight(1.0)
    return trainer


@pytest.mark.parametrize("trainer_cls", [VanillaTrainer, ICEADMMTrainer, IIADMMTrainer])
@pytest.mark.parametrize("steps, expected_loss", [(1, 1.0), (2, 2.5), (3, 2.0)])
def test_step_loss_averages_processed_batches(trainer_cls, steps, expected_loss):
    # Zero inputs and no bias keep predictions at zero. Batch losses repeat 1, 4.
    dataset = TensorDataset(torch.zeros(2, 1), torch.tensor([[1.0], [2.0]]))
    trainer = step_trainer(trainer_cls, steps, dataset)
    trainer.train()

    titles = trainer.logger.log_title.call_args.args[0]
    row = trainer.logger.log_content.call_args.args[0]
    assert row[titles.index("Train Loss")] == pytest.approx(expected_loss)


@pytest.mark.parametrize("trainer_cls", [VanillaTrainer, ICEADMMTrainer, IIADMMTrainer])
def test_step_training_propagates_batch_errors(trainer_cls):
    class BrokenDataset(TensorDataset):
        def __getitem__(self, index):
            if index == 1:
                raise ValueError("cannot read the second record")
            return super().__getitem__(index)

    dataset = BrokenDataset(torch.zeros(2, 1), torch.tensor([[1.0], [2.0]]))
    trainer = step_trainer(trainer_cls, 2, dataset)
    with pytest.raises(ValueError, match="cannot read the second record"):
        trainer.train()
    trainer.logger.log_content.assert_not_called()


class EpochStream(IterableDataset):
    def __init__(self, epochs, estimate):
        self.epochs = iter(epochs)
        self.estimate = estimate

    def __len__(self):
        if self.estimate is None:
            raise TypeError("Unknown stream length")
        return self.estimate

    def __iter__(self):
        for label in next(self.epochs):
            yield torch.zeros(1), torch.tensor([label])


def epoch_trainer(trainer_cls, epochs, estimate):
    trainer = trainer_cls(
        model=torch.nn.Linear(1, 1, bias=False),
        loss_fn=torch.nn.MSELoss(),
        metric=lambda y, pred: (y == pred).mean(),
        train_dataset=EpochStream(epochs, estimate),
        train_configs=OmegaConf.create(
            {
                "mode": "epoch",
                "num_local_epochs": len(epochs),
                "train_batch_size": 1,
                "train_data_shuffle": False,
                "optim": "SGD",
                "optim_args": {"lr": 0.1},
            }
        ),
        logger=Mock(),
    )
    if trainer_cls in (ICEADMMTrainer, IIADMMTrainer):
        trainer.set_weight(1.0)
    return trainer


@pytest.mark.parametrize("trainer_cls", [VanillaTrainer, ICEADMMTrainer, IIADMMTrainer])
@pytest.mark.parametrize("estimate", [2, None])
def test_epoch_loss_and_step_count_use_observed_batches(trainer_cls, estimate):
    trainer = epoch_trainer(trainer_cls, [[1.0, 2.0], [3.0]], estimate)
    trainer.train()

    titles = trainer.logger.log_title.call_args.args[0]
    rows = [call.args[0] for call in trainer.logger.log_content.call_args_list]
    assert [row[titles.index("Train Loss")] for row in rows] == pytest.approx(
        [2.5, 9.0]
    )
    if trainer_cls is VanillaTrainer:
        _, meta = trainer.get_parameters()
        assert meta["current_local_steps"] == 3
        elapsed = sum(row[titles.index("Time")] for row in rows)
        assert meta["compute_second_per_step"] == pytest.approx(elapsed / 3)


@pytest.mark.parametrize("trainer_cls", [VanillaTrainer, ICEADMMTrainer, IIADMMTrainer])
def test_no_batches_in_epoch(trainer_cls):
    trainer = epoch_trainer(trainer_cls, [[1.0], []], estimate=1)
    with pytest.raises(ValueError, match="Epoch 1 produced no training batches"):
        trainer.train()
