from unittest.mock import Mock, patch

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import TensorDataset

from appfl.algorithm.trainer import VanillaTrainer


@pytest.mark.parametrize("mode", ["epoch", "step"])
@pytest.mark.parametrize(
    "has_data, pre, validate",
    [
        (False, True, True),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
    ids=["no-validation-data", "disabled", "pre-only", "both"],
)
def test_log_only_observed_validation_metrics(mode, has_data, pre, validate):
    data = TensorDataset(torch.zeros(2, 1), torch.zeros(2, 1))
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
            val_dataset=data if has_data else None,
            train_configs=config,
            logger=logger,
        )
        trainer.train()

    events = [call.args[0] for call in tracker.log.call_args_list]
    if has_data and pre:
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
    if has_data and validate:
        expected["site/val-loss (during train)"] = 0.0
        expected["site/val-accuracy (during train)"] = 1.0
    assert events == [expected]
    if has_data and pre and not validate:
        assert logger.log_content.call_args.args[0][-2:] == [" ", " "]
