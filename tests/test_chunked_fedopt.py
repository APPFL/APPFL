"""Full/chunk parity and independent optimizer checks using synthetic tensors."""

import copy

import pytest
import torch
from omegaconf import OmegaConf

from appfl.algorithm.aggregator import (
    FedAdagradAggregator,
    FedAdamAggregator,
    FedAvgAggregator,
    FedAvgMAggregator,
    FedYogiAggregator,
)
from appfl.algorithm.scheduler import SyncScheduler
from appfl.misc.memory_utils import split_state_dict_by_size


AGGREGATORS = [
    FedAvgAggregator,
    FedAvgMAggregator,
    FedAdamAggregator,
    FedYogiAggregator,
    FedAdagradAggregator,
]


class BufferedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.25, -0.5]))
        self.bias = torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.3]))
        self.register_buffer("running_mean", torch.zeros(2))
        self.register_buffer("counter", torch.tensor(1, dtype=torch.int64))


def config(optimize_memory, weighting):
    return OmegaConf.create(
        {
            "optimize_memory": optimize_memory,
            "client_weights_mode": weighting,
            "server_learning_rate": 0.4,
            "server_adapt_param": 0.1,
            "server_momentum_param_1": 0.5,
            "server_momentum_param_2": 0.75,
        }
    )


def make_aggregator(kind, optimize_memory, weighting, with_model=True):
    aggregator = kind(
        model=BufferedModel() if with_model else None,
        aggregator_configs=config(optimize_memory, weighting),
    )
    aggregator.set_client_sample_size("a", 1)
    aggregator.set_client_sample_size("b", 3)
    return aggregator


def local_models(round_idx):
    initial = BufferedModel().state_dict()
    return {
        client: {
            name: value + (round_idx + 1) * offset for name, value in initial.items()
        }
        for client, offset in [("a", 2), ("b", 6)]
    }


def aggregate_chunks(aggregator, models, chunk_size):
    chunks = list(split_state_dict_by_size(models["a"], chunk_size))
    result = {}
    for chunk_idx, _, keys in chunks:
        chunk_models = {
            client: {key: state[key] for key in keys}
            for client, state in models.items()
        }
        result.update(
            aggregator.aggregate(
                chunk_models,
                _chunk_idx={client: chunk_idx for client in models},
                _total_chunks={client: len(chunks) for client in models},
                _chunk_keys={client: keys for client in models},
            )
        )
    return result


def assert_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


def assert_optimizer_equal(actual, expected):
    for name in ["m_vector", "v_vector"]:
        if hasattr(expected, name):
            assert_state_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("name", ["weight", "tied"])
def test_whole_tied_update_after_last_chunk(optimize_memory, name):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.tensor([0.25]))
    model.tied = model.weight
    server = FedAvgAggregator(model=model, aggregator_configs=config(True, "equal"))
    scheduler = SyncScheduler(
        OmegaConf.create({"num_clients": 1, "optimize_memory": optimize_memory}),
        server,
        logger=None,
    )

    # Both names need two chunks. A single name fits in a whole upload.
    state = dict.fromkeys(["weight", "tied"], torch.tensor([2.0]))
    chunks = split_state_dict_by_size(state, 4)
    for idx, part, keys in chunks:
        scheduler.schedule(
            "a", part, _chunk_idx=idx, _total_chunks=len(chunks), _chunk_keys=keys
        ).result()

    result = scheduler.schedule("a", {name: torch.tensor([5.0])}).result()
    assert_state_equal(result, dict.fromkeys(state, torch.tensor([5.0])))
    assert scheduler.get_num_global_epochs() == 2


@pytest.mark.parametrize("first", ["single", "both"])
def test_tied_weight_is_counted_once_per_client(first):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.tensor([0.25]))
    model.tied = model.weight
    server = FedAvgAggregator(model=model, aggregator_configs=config(True, "equal"))
    single = {"weight": torch.tensor([2.0])}
    both = dict.fromkeys(["weight", "tied"], torch.tensor([6.0]))
    clients = (
        {"a": single, "b": both} if first == "single" else {"b": both, "a": single}
    )

    result = server.aggregate(clients)

    assert set(single) == {"weight"}
    assert_state_equal(result, dict.fromkeys(both, torch.tensor([4.0])))


@pytest.mark.parametrize("compact_first", [False, True])
def test_shared_batch_norm_buffers_across_uploads(compact_first):
    model = torch.nn.Module()
    model.left = model.right = torch.nn.BatchNorm1d(2)
    server = FedAvgAggregator(
        model=model, aggregator_configs=config(True, "sample_size")
    )
    server.set_client_sample_size("a", 1)
    server.set_client_sample_size("b", 3)
    full = {k: torch.full_like(v, 2) for k, v in model.state_dict().items()}
    compact = {
        k: torch.full_like(v, 6) for k, v in full.items() if k.startswith("left.")
    }
    clients = {"b": compact, "a": full} if compact_first else {"a": full, "b": compact}

    result = server.aggregate(clients)

    # Only the affine parameters use sample weights. Both names must reload.
    model.load_state_dict(result, strict=True)
    for key, value in full.items():
        expected = 5 if key.endswith(("weight", "bias")) else 4
        torch.testing.assert_close(result[key], torch.full_like(value, expected))

    # A later round may send just one name per tensor, split across chunks.
    aggregate_chunks(server, {"a": compact, "b": compact}, 8)
    assert all(k.startswith("left.") for k in compact)
    expected = {k: torch.full_like(v, 6) for k, v in full.items()}
    assert_state_equal(server.get_parameters(), expected)
    assert_state_equal(model.state_dict(), expected)


@pytest.mark.parametrize("with_total", [False, True])
def test_partial_upload_keeps_momentum_when_a_tied_name_arrives(with_total):
    model = BufferedModel()
    reference = FedAdamAggregator(
        model=copy.deepcopy(model), aggregator_configs=config(True, "equal")
    )
    model.tied = model.weight
    server = FedAdamAggregator(model=model, aggregator_configs=config(True, "equal"))

    for name in ["weight", "tied"]:
        value = torch.full_like(model.weight, 2.0)
        expected = reference.aggregate({"a": {"weight": value}})["weight"]
        actual = server.aggregate(
            {"a": {name: value}},
            _chunk_idx={"a": 0},
            _chunk_keys={"a": [name]},
            **({"_total_chunks": {"a": 1}} if with_total else {}),
        )
        torch.testing.assert_close(actual[name], expected)
        if name == "weight":
            assert set(server.get_parameters()) == {"weight"}


@pytest.mark.parametrize("kind", AGGREGATORS)
@pytest.mark.parametrize("with_total", [False, True])
def test_partial_round_keeps_known_tied_weights_in_sync(kind, with_total):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.tensor([0.25]))
    reference = kind(
        model=copy.deepcopy(model), aggregator_configs=config(True, "equal")
    )
    model.tied = model.weight
    server = kind(model=model, aggregator_configs=config(True, "equal"))
    client = copy.deepcopy(model)

    # A client may send a full state dict or just the distinct parameters.
    for value, chunks in [
        (2.0, [["weight"], ["tied"]]),
        (5.0, [["weight"]]),
        (8.0, [["tied", "weight"]]),
        (4.0, []),
    ]:
        weight = torch.tensor([value])
        expected = reference.aggregate({"a": {"weight": weight}})["weight"]
        if not chunks:
            # A single name can fit below the chunking threshold.
            server.aggregate({"a": {"weight": weight}})
        for idx, keys in enumerate(chunks):
            # Counted chunks can reach the aggregator in reverse order.
            chunk_idx = len(chunks) - 1 - idx if with_total else idx
            result = server.aggregate(
                {"a": dict.fromkeys(keys, weight)},
                _chunk_idx={"a": chunk_idx},
                _chunk_keys={"a": keys},
                **({"_total_chunks": {"a": len(chunks)}} if with_total else {}),
            )
            assert_state_equal(result, dict.fromkeys(keys, expected))

        client.load_state_dict(server.get_parameters(), strict=True)
        torch.testing.assert_close(client.weight, expected)
        torch.testing.assert_close(model.weight, expected)


@pytest.mark.parametrize("kind", AGGREGATORS)
@pytest.mark.parametrize("optimize_memory", [False, True])
def test_tied_weights_use_the_same_step_across_chunks(kind, optimize_memory):
    model = BufferedModel()
    model.tied = model.weight

    def make_server():
        server = kind(
            model=copy.deepcopy(model),
            aggregator_configs=config(optimize_memory, "sample_size"),
        )
        server.set_client_sample_size("a", 1)
        server.set_client_sample_size("b", 3)
        return server

    full = make_server()
    chunked = make_server()
    reference = make_aggregator(kind, optimize_memory, "sample_size")
    for round_idx in range(2):
        models = local_models(round_idx)
        expected = reference.aggregate(copy.deepcopy(models))
        for state in models.values():
            state["tied"] = state["weight"]
        expected["tied"] = expected["weight"]

        assert_state_equal(full.aggregate(copy.deepcopy(models)), expected)
        assert_state_equal(aggregate_chunks(chunked, models, 8), expected)
        assert_state_equal(chunked.model.state_dict(), expected)
        assert_optimizer_equal(chunked, full)


@pytest.mark.parametrize("kind", AGGREGATORS)
@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("weighting", ["equal", "sample_size"])
@pytest.mark.parametrize("with_model", [False, True])
@pytest.mark.parametrize("chunk_size", [8, 20])
def test_chunked_optimizer_matches_full_over_rounds(
    kind, optimize_memory, weighting, with_model, chunk_size
):
    full = make_aggregator(kind, optimize_memory, weighting, with_model)
    chunked = make_aggregator(kind, optimize_memory, weighting, with_model)
    for round_idx in range(3):
        models = local_models(round_idx)
        expected = full.aggregate(copy.deepcopy(models))
        actual = aggregate_chunks(chunked, copy.deepcopy(models), chunk_size)
        assert_state_equal(actual, expected)
        assert_optimizer_equal(chunked, full)


@pytest.mark.parametrize("kind", AGGREGATORS[1:])
@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("weighting", ["equal", "sample_size"])
def test_chunked_optimizer_matches_independent_equations(
    kind, optimize_memory, weighting
):
    aggregator = make_aggregator(kind, optimize_memory, weighting)
    expected = {
        name: value.clone() for name, value in BufferedModel().named_parameters()
    }
    momentum = {name: torch.zeros_like(value) for name, value in expected.items()}
    variance = {
        name: torch.full_like(value, 0.1**2) for name, value in expected.items()
    }
    weights = (
        {"a": 0.25, "b": 0.75} if weighting == "sample_size" else {"a": 0.5, "b": 0.5}
    )
    for round_idx in range(3):
        models = local_models(round_idx)
        for name, value in expected.items():
            delta = sum(
                weights[client] * (state[name] - value)
                for client, state in models.items()
            )
            if kind is FedAvgMAggregator:
                momentum[name] = 0.5 * momentum[name] + delta
                step = momentum[name]
            else:
                momentum[name] = 0.5 * momentum[name] + 0.5 * delta
                if kind is FedAdamAggregator:
                    variance[name] = 0.75 * variance[name] + 0.25 * delta.square()
                elif kind is FedYogiAggregator:
                    variance[name] -= (
                        0.25
                        * delta.square()
                        * torch.sign(variance[name] - delta.square())
                    )
                else:
                    variance[name] += delta.square()
                step = 0.4 * momentum[name] / (variance[name].sqrt() + 0.1)
            expected[name] = value + step
        actual = aggregate_chunks(aggregator, models, 8)
        assert_state_equal({name: actual[name] for name in expected}, expected)
        if kind is FedAvgMAggregator:
            assert_state_equal(aggregator.v_vector, momentum)
        else:
            assert_state_equal(aggregator.m_vector, momentum)
            assert_state_equal(aggregator.v_vector, variance)
        # Model buffers are averaged independently of parameter weights/optimizer.
        torch.testing.assert_close(
            actual["running_mean"],
            (models["a"]["running_mean"] + models["b"]["running_mean"]) / 2,
        )


@pytest.mark.parametrize("kind", AGGREGATORS[1:])
@pytest.mark.parametrize("optimize_memory", [False, True])
def test_full_and_different_chunk_boundaries_preserve_optimizer_state(
    kind, optimize_memory
):
    full = make_aggregator(kind, optimize_memory, "sample_size")
    mixed = make_aggregator(kind, optimize_memory, "sample_size")
    for round_idx, chunk_size in enumerate([None, 8, 20, None]):
        models = local_models(round_idx)
        expected = full.aggregate(copy.deepcopy(models))
        actual = (
            mixed.aggregate(copy.deepcopy(models))
            if chunk_size is None
            else aggregate_chunks(mixed, copy.deepcopy(models), chunk_size)
        )
        assert_state_equal(actual, expected)
        assert_optimizer_equal(mixed, full)


@pytest.mark.parametrize("optimize_memory", [False, True])
def test_secure_aggregation_remains_incompatible_with_chunks(optimize_memory):
    aggregator = make_aggregator(FedAdamAggregator, optimize_memory, "equal")
    aggregator.aggregator_configs.use_secure_agg = True
    with pytest.raises(AssertionError, match="does not support chunked"):
        aggregate_chunks(aggregator, local_models(0), 8)
