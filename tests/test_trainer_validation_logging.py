from unittest.mock import Mock, patch

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Subset, TensorDataset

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
            "enable_wandb": True,
            "wandb_logging_id": "site",
        }
    )
    with patch("appfl.algorithm.trainer.vanilla_trainer.wandb") as tracker:
        trainer = VanillaTrainer(
            model=torch.nn.Linear(1, 1, bias=False),
            loss_fn=torch.nn.MSELoss(),
            metric=lambda y, pred: (y == pred).mean(),
            train_dataset=data,
            val_dataset=val_data,
            train_configs=config,
            logger=logger,
        )
        trainer.train()

    if not val_size:
        assert not any("val_" in key for key in trainer.val_results)
    events = [call.args[0] for call in tracker.log.call_args_list]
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
