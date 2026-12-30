from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import TensorDataset

from appfl.algorithm.trainer import VanillaTrainer
from appfl.misc.memory_utils import extract_model_state_optimized


@pytest.mark.parametrize("cpu_transfer", [False, True])
def test_extract_only_persistent_buffers(cpu_transfer):
    model = nn.Sequential(nn.Linear(2, 1))
    model.register_buffer("positions", torch.arange(2), persistent=False)
    model[0].register_buffer("offset", torch.tensor([0.5]))
    model[0].register_buffer("mask", torch.ones(2), persistent=False)

    state = extract_model_state_optimized(model, cpu_transfer=cpu_transfer)

    assert state.keys() == model.state_dict().keys()
    model.load_state_dict(state, strict=True)
    model[0].offset.zero_()
    assert state["0.offset"].item() == 0.5


def test_extract_parameters_without_buffers():
    model = nn.Linear(2, 1)
    model.alias = model.weight
    model.register_buffer("offset", torch.tensor([0.5]))
    model.register_buffer("positions", torch.arange(2), persistent=False)

    state = extract_model_state_optimized(model, include_buffers=False)

    assert state.keys() == dict(model.named_parameters()).keys()


def test_nonpersistent_alias_does_not_hide_persistent_buffer():
    model = nn.Module()
    values = torch.arange(3)
    model.register_buffer("scratch", values, persistent=False)
    model.register_buffer("running", values)

    state = extract_model_state_optimized(model)

    assert set(state) == {"running"}
    assert torch.equal(state["running"], values)


@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("send_gradient", [False, True])
def test_tied_weights_in_client_update(optimize_memory, send_gradient):
    model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False))
    model[1].weight = model[0].weight
    initial = torch.eye(2)
    with torch.no_grad():
        model[0].weight.copy_(initial)

    trainer = VanillaTrainer(
        model=model,
        train_dataset=TensorDataset(torch.eye(2), torch.tensor([1, 0])),
        train_configs=OmegaConf.create(
            {
                "mode": "step",
                "num_local_steps": 1,
                "train_batch_size": 2,
                "optim": "SGD",
                "optim_args": {"lr": 0.1},
                "optimize_memory": optimize_memory,
                "send_gradient": send_gradient,
            }
        ),
        loss_fn=nn.CrossEntropyLoss(),
        metric=lambda y, p: (p.argmax(1) == y).mean(),
        logger=Mock(),
    )
    trainer.train()
    state, _ = trainer.get_parameters()

    trained = model[0].weight.detach()
    assert not torch.equal(initial, trained)
    expected = initial - trained if send_gradient else trained
    assert state.keys() == model.state_dict().keys()
    torch.testing.assert_close(state["0.weight"], expected)
    torch.testing.assert_close(state["1.weight"], expected)
