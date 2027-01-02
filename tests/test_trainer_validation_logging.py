from unittest.mock import Mock, patch

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import IterableDataset, Subset, TensorDataset

from appfl.algorithm.trainer import ICEADMMTrainer, IIADMMTrainer, VanillaTrainer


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


@pytest.mark.parametrize("trainer_cls", [ICEADMMTrainer, IIADMMTrainer])
@pytest.mark.parametrize("mode", ["epoch", "step"])
@pytest.mark.parametrize("estimate", [None, 2, 4])
def test_admm_validation_uses_observed_batches(trainer_cls, mode, estimate):
    class Stream(IterableDataset):
        def __iter__(self):
            for target in (1.0, 3.0):
                yield torch.zeros(1), torch.tensor([target])

        def __len__(self):
            if estimate is None:
                raise TypeError("No known length")
            return estimate

    _, logger, _ = run_client(mode, True, True, False, Stream(), trainer_cls)
    # Both evaluations see two batches with losses 1 and 9.
    index = logger.log_title.call_args.args[0].index("Val Loss")
    losses = [call.args[0][index] for call in logger.log_content.call_args_list]
    assert losses == [5.0, 5.0]


@pytest.mark.parametrize("trainer_cls", [ICEADMMTrainer, IIADMMTrainer])
@pytest.mark.parametrize("mode", ["epoch", "step"])
@pytest.mark.parametrize("empty_first", [False, True])
def test_admm_empty_validation_pass(trainer_cls, mode, empty_first):
    class Stream(IterableDataset):
        def __iter__(self):
            if next(empty):
                return
            yield torch.zeros(1), torch.zeros(1)

    empty = iter([empty_first, not empty_first])
    trainer, logger, _ = run_client(mode, True, True, False, Stream(), trainer_cls)
    rows = [call.args[0] for call in logger.log_content.call_args_list]
    assert len(rows) == (1 if empty_first else 2)
    assert rows[0][-2:] == [0.0, 1.0]
    if not empty_first:
        assert rows[-1][-2:] == [" ", " "]
    assert trainer.model.training


@pytest.mark.parametrize("trainer_cls", [ICEADMMTrainer, IIADMMTrainer])
def test_admm_empty_shuffled_validation_split(trainer_cls):
    empty = Subset(TensorDataset(torch.zeros(1, 1), torch.zeros(1, 1)), [])
    _, logger, _ = run_client("epoch", True, True, True, empty, trainer_cls)
    assert "Val Loss" not in logger.log_title.call_args.args[0]
    assert logger.log_content.call_count == 1


@pytest.mark.parametrize("mode", ["epoch", "step"])
@pytest.mark.parametrize("val_size", [None, 0, 2])
def test_training_after_inference(mode, val_size):
    model = torch.nn.BatchNorm1d(1)
    model.eval()
    with torch.no_grad():
        model(torch.ones(1, 1))

    data = TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))
    val_data = None if val_size is None else Subset(data, range(val_size))
    run_client(mode, True, False, False, val_data, model=model)
    assert model.num_batches_tracked.item() == 1


@pytest.mark.parametrize(
    "pre, rows", [(True, None), (True, 0), (True, 1), (False, 0), (False, 1)]
)
def test_training_keeps_frozen_batch_norm_in_eval_mode(pre, rows):
    class Stream(IterableDataset):
        def __iter__(self):
            for _ in range(rows):
                yield torch.ones(1), torch.zeros(1)

    model = torch.nn.Sequential(torch.nn.BatchNorm1d(1), torch.nn.Linear(1, 1))
    model[0].eval()
    data = None if rows is None else Stream()
    run_client("step", pre, not pre, False, data, model=model)
    assert model.training and model[1].training
    assert not model[0].training
    assert model[0].num_batches_tracked.item() == 0


def test_validation_restores_layer_modes_on_error():
    class BrokenStream(IterableDataset):
        def __iter__(self):
            raise RuntimeError("validation failed")

    model = torch.nn.Sequential(torch.nn.BatchNorm1d(1), torch.nn.Linear(1, 1))
    model[0].eval()
    with pytest.raises(RuntimeError, match="validation failed"):
        run_client("epoch", True, False, False, BrokenStream(), model=model)
    assert model.training and model[1].training
    assert not model[0].training


def run_client(
    mode, pre, validate, shuffle, val_data, trainer_cls=VanillaTrainer, *, model=None
):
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
            "enable_wandb": trainer_cls is VanillaTrainer,
            "wandb_logging_id": "site",
        }
    )
    with patch("appfl.algorithm.trainer.vanilla_trainer.wandb") as tracker:
        trainer = trainer_cls(
            model=model if model is not None else torch.nn.Linear(1, 1, bias=False),
            loss_fn=torch.nn.MSELoss(),
            metric=lambda y, pred: (y == pred).mean(),
            train_dataset=TensorDataset(torch.zeros(2, 1), torch.zeros(2, 1)),
            val_dataset=val_data,
            train_configs=config,
            logger=logger,
        )
        if trainer_cls in (ICEADMMTrainer, IIADMMTrainer):
            trainer.set_weight()
        trainer.train()

    return trainer, logger, [call.args[0] for call in tracker.log.call_args_list]
