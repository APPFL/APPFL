"""Chunked FedAvg preserves the full-model policy for parameters and buffers."""

import copy

import pytest
import torch
from omegaconf import OmegaConf

from appfl.algorithm.aggregator import FedAvgAggregator
from appfl.misc.memory_utils import split_state_dict_by_size


def _aggregator(model, optimize_memory, weighting):
    aggregator = FedAvgAggregator(
        model=copy.deepcopy(model),
        aggregator_configs=OmegaConf.create(
            {
                "optimize_memory": optimize_memory,
                "client_weights_mode": weighting,
            }
        ),
    )
    aggregator.set_client_sample_size("a", 1)
    aggregator.set_client_sample_size("b", 3)
    return aggregator


def _aggregate_chunks(aggregator, models, chunk_size):
    chunks = {
        client: split_state_dict_by_size(model, chunk_size)
        for client, model in copy.deepcopy(models).items()
    }
    total = len(chunks["a"])
    assert total > 1
    result = {}
    for i in range(total):
        result.update(
            aggregator.aggregate(
                {client: parts[i][1] for client, parts in chunks.items()},
                _chunk_idx={client: i for client in chunks},
                _total_chunks={client: total for client in chunks},
                _chunk_keys={client: parts[i][2] for client, parts in chunks.items()},
            )
        )
    return result


@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("weighting", ["equal", "sample_size"])
@pytest.mark.parametrize("chunk_size", [16, 32])
def test_chunked_batchnorm_preserves_full_model_buffers(
    optimize_memory, weighting, chunk_size
):
    model = torch.nn.BatchNorm1d(2, dtype=torch.float64)
    full = _aggregator(model, optimize_memory, weighting)
    chunked = _aggregator(model, optimize_memory, weighting)
    models = {}
    for client, parameter, mean, variance, batches in [
        ("a", 1.0, 10.0, 4.0, 2),
        ("b", 3.0, 30.0, 8.0, 4),
    ]:
        state = copy.deepcopy(model.state_dict())
        state["weight"].fill_(parameter)
        state["bias"].fill_(parameter)
        state["running_mean"].fill_(mean)
        state["running_var"].fill_(variance)
        state["num_batches_tracked"].fill_(batches)
        models[client] = state

    expected = full.aggregate(copy.deepcopy(models))
    actual = _aggregate_chunks(chunked, models, chunk_size)
    # Full-model aggregation averages non-parameter buffers equally. This is
    # a parity test for that existing policy, not a pooled-variance estimator.
    torch.testing.assert_close(
        expected["running_mean"], torch.full((2,), 20.0, dtype=torch.float64)
    )
    torch.testing.assert_close(
        expected["running_var"], torch.full((2,), 6.0, dtype=torch.float64)
    )
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    assert actual["num_batches_tracked"].dtype == torch.int64
    assert actual["num_batches_tracked"].item() == 3

    # Verify the partially updated model itself, not just the returned chunks.
    inputs = torch.tensor([[15.0, 30.0]], dtype=torch.float64)
    full.model.eval()
    chunked.model.eval()
    with torch.no_grad():
        torch.testing.assert_close(chunked.model(inputs), full.model(inputs))


@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("chunk_size", [16, 32])
def test_model_free_tensors_still_use_sample_size_weights(optimize_memory, chunk_size):
    full = _aggregator(None, optimize_memory, "sample_size")
    chunked = _aggregator(None, optimize_memory, "sample_size")
    models = {
        client: {
            "w": torch.full((3,), value, dtype=torch.float64),
            "b": torch.full((2,), value, dtype=torch.float64),
        }
        for client, value in [("a", 1.0), ("b", 3.0)]
    }
    expected = full.aggregate(copy.deepcopy(models))
    actual = _aggregate_chunks(chunked, models, chunk_size)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
        torch.testing.assert_close(actual[name], torch.full_like(actual[name], 2.5))


@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_registered_integer_buffers(optimize_memory, chunked):
    model = torch.nn.Linear(2, 2)
    # Quantization observers store enabled flags as uint8 buffers.
    model.register_buffer("enabled", torch.tensor([1, 0], dtype=torch.uint8))
    model.register_buffer("counts", torch.zeros(2, dtype=torch.uint8))
    model.register_buffer("offset", torch.zeros(1, dtype=torch.int16))
    model.register_buffer("mask", torch.tensor([True, False]))
    aggregator = _aggregator(model, optimize_memory, "sample_size")
    models = {}
    for client, weight, count in [("a", 1.0, 200), ("b", 3.0, 202)]:
        state = copy.deepcopy(model.state_dict())
        state["weight"].fill_(weight)
        state["counts"].fill_(count)
        state["offset"].fill_(-30000 if client == "a" else -30003)
        if client == "b":
            state["mask"] = torch.tensor([False, True])
        models[client] = state

    if chunked:
        result = _aggregate_chunks(aggregator, models, 16)
    else:
        result = aggregator.aggregate(models)

    torch.testing.assert_close(
        result["enabled"], torch.tensor([1, 0], dtype=torch.uint8)
    )
    torch.testing.assert_close(
        result["counts"], torch.tensor([201, 201], dtype=torch.uint8)
    )
    torch.testing.assert_close(
        result["offset"], torch.tensor([-30001], dtype=torch.int16)
    )
    torch.testing.assert_close(result["mask"], torch.tensor([True, True]))
    torch.testing.assert_close(result["weight"], torch.full((2, 2), 2.5))


@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_half_precision_batchnorm_variance(optimize_memory, chunked):
    model = torch.nn.BatchNorm1d(1).half()
    aggregator = _aggregator(model, optimize_memory, "sample_size")
    models = {}
    # Both variances and their mean fit in float16, but their sum does not.
    for client, variance in [("a", 32000.0), ("b", 48000.0)]:
        state = copy.deepcopy(model.state_dict())
        state["running_var"].fill_(variance)
        models[client] = state

    if chunked:
        result = _aggregate_chunks(aggregator, models, 8)
    else:
        result = aggregator.aggregate(models)

    expected = torch.tensor([40000.0], dtype=torch.float16)
    torch.testing.assert_close(result["running_var"], expected)
    torch.testing.assert_close(aggregator.model.running_var, expected)


@pytest.mark.parametrize("chunked", [False, True])
def test_bfloat16_batchnorm_mean(chunked):
    model = torch.nn.BatchNorm1d(1).bfloat16()
    aggregator = _aggregator(model, True, "sample_size")
    aggregator.set_client_sample_size("c", 4)
    models = {}
    # In bfloat16, 1 + 1/256 rounds to 1 before the last client adds -1.
    for client, mean in [("a", 1.0), ("b", 1 / 256), ("c", -1.0)]:
        state = copy.deepcopy(model.state_dict())
        state["running_mean"].fill_(mean)
        models[client] = state

    if chunked:
        result = _aggregate_chunks(aggregator, models, 8)
    else:
        result = aggregator.aggregate(models)

    expected = torch.tensor([1 / 256 / 3], dtype=torch.bfloat16)
    torch.testing.assert_close(result["running_mean"], expected)
    torch.testing.assert_close(aggregator.model.running_mean, expected)
