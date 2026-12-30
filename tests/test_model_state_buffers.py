import pytest
import torch
from torch import nn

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
