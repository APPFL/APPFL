import copy
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import TensorDataset

from appfl.algorithm.aggregator import FedAvgAggregator
from appfl.algorithm.trainer import VanillaTrainer
from appfl.privacy import SecureAggregator


def _delta(value):
    return _update({"weight": torch.tensor([[value]])})


def _update(state):
    flat, shapes = SecureAggregator.flatten_state_dict(state)
    return {
        "type": "masked_update_flat",
        "flat": flat,
        "shapes": shapes,
        "num_examples": 1,
    }


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("with_model", [False, True])
def test_first_delta_uses_starting_model(optimize, with_model):
    model = nn.Linear(1, 1, bias=False) if with_model else None
    if with_model:
        nn.init.constant_(model.weight, 10)
    server = FedAvgAggregator(
        model=model,
        aggregator_configs=OmegaConf.create(
            {"use_secure_agg": True, "optimize_memory": optimize}
        ),
    )

    expected = 10 if with_model else 0
    for left, right in [(1, 3), (0, 0), (-1, 0)]:
        result = server.aggregate({"a": _delta(left), "b": _delta(right)})
        expected += (left + right) / 2
        assert result["weight"].item() == expected
        if with_model:
            assert model.weight.item() == expected


@pytest.mark.parametrize("optimize", [False, True])
def test_batch_norm_counter_starts_each_round_from_loaded_state(optimize):
    model = nn.BatchNorm1d(1, momentum=None)
    model.num_batches_tracked.fill_(4)
    server = FedAvgAggregator(
        model=model,
        aggregator_configs=OmegaConf.create(
            {"use_secure_agg": True, "optimize_memory": optimize}
        ),
    )
    key = "num_batches_tracked"
    updates = {
        "a": _update({key: torch.tensor(1)}),
        "b": _update({key: torch.tensor(2)}),
    }

    # Clients train one and two batches. The model starts round two at 5.
    for expected in (5, 6):
        result = server.aggregate(updates)
        assert model.num_batches_tracked.item() == expected
        for state in (result, server.get_parameters()):
            assert state[key].item() == expected
            assert state[key].dtype == model.num_batches_tracked.dtype


@pytest.mark.parametrize("optimize", [False, True])
def test_half_model_keeps_full_precision_delta_sum(optimize):
    model = nn.Linear(1, 1, bias=False).half()
    nn.init.ones_(model.weight)
    server = FedAvgAggregator(
        model=model,
        aggregator_configs=OmegaConf.create(
            {"use_secure_agg": True, "optimize_memory": optimize}
        ),
    )
    step = 2**-11  # Half the gap to the next float16 after 1.
    for i in (1, 2):
        result = server.aggregate({"a": _delta(step), "b": _delta(step)})
        assert result["weight"].item() == 1 + i * step


@pytest.mark.parametrize("optimize", [False, True])
def test_secure_round_with_shared_layer(optimize):
    layer = nn.Linear(1, 1, bias=False)
    nn.init.constant_(layer.weight, 2)
    model = nn.Sequential(layer, layer)
    server = FedAvgAggregator(
        model=model, aggregator_configs=OmegaConf.create({"use_secure_agg": True})
    )
    updates = {}
    weights = []
    for client, target in [("a", 5.0), ("b", 7.0)]:
        trainer = VanillaTrainer(
            model=copy.deepcopy(model),
            client_id=client,
            train_dataset=TensorDataset(torch.ones(1, 1), torch.tensor([[target]])),
            train_configs=OmegaConf.create(
                dict(
                    mode="step",
                    num_local_steps=1,
                    optim="SGD",
                    optim_args={"lr": 0.0625},
                    device="cpu",
                    use_secure_agg=True,
                    optimize_memory=optimize,
                )
            ),
            loss_fn=nn.MSELoss(),
            metric=lambda y, pred: 0.0,
            logger=Mock(),
            runtime_context=dict(
                round_id=0, all_client_ids=["a", "b"], secure_agg_secret=b"test"
            ),
        )
        trainer.train()
        updates[client], _ = trainer.get_parameters()
        weights.append(trainer.model[0].weight.item())

    result = server.aggregate(updates)
    expected = sum(weights) / 2
    assert result["0.weight"].item() == pytest.approx(expected)
    assert result["1.weight"].item() == pytest.approx(expected)
    assert layer.weight.item() == pytest.approx(expected)


def test_first_delta_rejects_broadcasting():
    server = FedAvgAggregator(
        model=nn.Linear(1, 2, bias=False),
        aggregator_configs=OmegaConf.create({"use_secure_agg": True}),
    )
    with pytest.raises(RuntimeError, match="size mismatch for weight"):
        server.aggregate({"a": _delta(1), "b": _delta(3)})
