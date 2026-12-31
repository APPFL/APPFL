from unittest.mock import Mock, patch

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import IterableDataset, Subset, TensorDataset

from appfl.algorithm.trainer import VanillaTrainer


@pytest.mark.parametrize("mode", ["epoch", "step"])
@pytest.mark.parametrize(
    "val_size, pre, validate, shuffle",
    [
        (None, True, True, False),
        (0, True, False, False),
        (0, False, True, False),
        (0, True, True, True),
        (2, False, False, False),
        (2, True, False, False),
        (2, True, True, True),
    ],
    ids=[
        "no-validation-data",
        "empty-pre",
        "empty-post",
        "empty-shuffled",
        "disabled",
        "pre-only",
        "both",
    ],
)
def test_log_only_observed_validation_metrics(mode, val_size, pre, validate, shuffle):
    data = TensorDataset(torch.zeros(2, 1), torch.zeros(2, 1))
    val_data = None if val_size is None else Subset(data, range(val_size))
    trainer, logger, events = run_client(mode, pre, validate, shuffle, val_data)
    if not val_size:
        assert not any("val_" in key for key in trainer.val_results)
    if val_size and pre:
        assert events.pop(0) == {
            "round": 0,
            "site/val-loss (before train)": 0.0,
            "site/val-accuracy (before train)": 1.0,
        }
    expected = {
        "round": 1,
        "site/train-loss (during train)": 0.0,
        "site/train-accuracy (during train)": 1.0,
    }
    if val_size and validate:
        expected["site/val-loss (during train)"] = 0.0
        expected["site/val-accuracy (during train)"] = 1.0
    assert events == [expected]
    if val_size and pre and not validate:
        assert logger.log_content.call_args.args[0][-2:] == [" ", " "]


@pytest.mark.parametrize("mode", ["epoch", "step"])
@pytest.mark.parametrize("empty", [False, True])
def test_validation_stream_without_length(mode, empty):
    class Stream(IterableDataset):
        def __iter__(self):
            if not empty:
                for target in (1.0, 3.0):
                    yield torch.zeros(1), torch.tensor([target])

    trainer, logger, events = run_client(mode, True, True, False, Stream())
    if empty:
        assert not any("val_" in key for key in trainer.val_results)
        assert len(events) == 1
        assert not any("val-" in key for key in events[0])
        assert logger.log_content.call_args.args[0][-2:] == [" ", " "]
    else:
        # The model predicts zero, so the two batch losses are 1 and 9.
        assert trainer.val_results["pre_val_loss"] == 5.0
        assert trainer.val_results["val_loss"] == ([5.0] if mode == "epoch" else 5.0)
        assert events[0]["site/val-loss (before train)"] == 5.0
        assert events[1]["site/val-loss (during train)"] == 5.0
    assert trainer.model.training


def run_client(mode, pre, validate, shuffle, val_data):
    logger = Mock()
    config = OmegaConf.create(
        {
            "mode": mode,
            "num_local_epochs": 1,
            "num_local_steps": 1,
            "optim": "SGD",
            "optim_args": {"lr": 0.1},
            "do_pre_validation": pre,
            "do_validation": validate,
            "val_data_shuffle": shuffle,
            "val_batch_size": 1,
            "enable_wandb": True,
            "wandb_logging_id": "site",
        }
    )
    with patch("appfl.algorithm.trainer.vanilla_trainer.wandb") as tracker:
        trainer = VanillaTrainer(
            model=torch.nn.Linear(1, 1, bias=False),
            loss_fn=torch.nn.MSELoss(),
            metric=lambda y, pred: (y == pred).mean(),
            train_dataset=TensorDataset(torch.zeros(2, 1), torch.zeros(2, 1)),
            val_dataset=val_data,
            train_configs=config,
            logger=logger,
        )
        trainer.train()

    return trainer, logger, [call.args[0] for call in tracker.log.call_args_list]
