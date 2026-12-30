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
    flat, shapes = SecureAggregator.flatten_state_dict(
        {"weight": torch.tensor([[value]])}
    )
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
