import pytest
import torch
from omegaconf import OmegaConf

from appfl.algorithm.aggregator import (
    FedAsyncAggregator,
    FedBuffAggregator,
    FedCompassAggregator,
    FedQueueAggregator,
)


def _model(weight, counter):
    model = torch.nn.Module()
    model.embedding = torch.nn.Parameter(torch.tensor([weight]))
    model.output = model.embedding
    model.register_buffer("counter", torch.tensor([counter]))
    return model


@pytest.mark.parametrize("compact_client", [None, 0, 1])
@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("gradient_based", [False, True])
@pytest.mark.parametrize(
    "aggregator_cls, expected",
    [
        # Each update has weight alpha / num_clients = 1/4.
        (FedAsyncAggregator, [(4.0, 4), (4.5, 8)]),
        (FedCompassAggregator, [(4.0, 4), (4.5, 8)]),
        # FedBuff accumulates both steps from 2, then averages the counters.
        (FedBuffAggregator, [(2.0, 0), (5.0, 6)]),
    ],
)
def test_tied_async_weights(
    aggregator_cls, expected, gradient_based, optimize_memory, compact_client
):
    model = _model(2.0, 0)
    server = aggregator_cls(
        model=model,
        aggregator_configs=OmegaConf.create(
            dict(
                alpha=0.5,
                num_clients=2,
                K=2,
                gradient_based=gradient_based,
                optimize_memory=optimize_memory,
            )
        ),
    )

    for client, target in enumerate([10.0, 6.0]):
        start = server.get_parameters(client_id=client)["embedding"].item()
        value = start - target if gradient_based else target
        upload = _model(value, 4 * (client + 1)).state_dict()
        if client == compact_client:
            # The memory-optimized trainer sends each parameter only once.
            del upload["output"]
        result = server.aggregate(client, upload, staleness=0)

        assert ("output" in upload) == (client != compact_client)
        # The first upload defines the shared state, even for a partial model.
        assert ("output" in result) == (compact_client != 0)

        weight, counter = expected[client]
        assert result["embedding"].item() == weight
        if "output" in result:
            assert result["output"].item() == weight
        assert result["counter"].item() == counter
        assert model.output.item() == weight
        assert model.counter.item() == counter
        assert upload["embedding"].item() == value


@pytest.mark.parametrize(
    "aggregator_cls, expected",
    [(FedAsyncAggregator, 8), (FedBuffAggregator, 6), (FedCompassAggregator, 8)],
)
def test_shared_batch_norm_buffers(aggregator_cls, expected):
    model = torch.nn.Module()
    model.left = model.right = torch.nn.BatchNorm1d(2)
    server = aggregator_cls(
        model=model,
        aggregator_configs=OmegaConf.create(dict(K=2, num_clients=2)),
    )

    for client, value in enumerate([4, 8]):
        upload = {k: v.clone() for k, v in model.state_dict().items()}
        if client == 1:
            # A compact snapshot contains the shared layer only once.
            upload = {k: v for k, v in upload.items() if k.startswith("left.")}
        for name, tensor in upload.items():
            if name.endswith(("running_mean", "num_batches_tracked")):
                tensor.fill_(value)
        result = server.aggregate(client, upload, staleness=0)

    assert "right.running_mean" not in upload
    for side in ("left", "right"):
        torch.testing.assert_close(
            result[f"{side}.running_mean"], torch.full((2,), float(expected))
        )
        assert result[f"{side}.num_batches_tracked"].item() == expected
    torch.testing.assert_close(model.left.running_mean, result["left.running_mean"])


@pytest.mark.parametrize("optimize_memory", [False, True])
@pytest.mark.parametrize("gradient_based", [False, True])
def test_tied_compass_group(gradient_based, optimize_memory):
    model = _model(2.0, 0)
    server = FedCompassAggregator(
        model=model,
        aggregator_configs=OmegaConf.create(
            dict(
                num_clients=4,
                alpha=1.0,
                staleness_fn="polynomial",
                staleness_fn_kwargs={"a": 1},
                gradient_based=gradient_based,
                optimize_memory=optimize_memory,
            )
        ),
    )
    first = _model(-8.0 if gradient_based else 10.0, 4).state_dict()
    second = _model(-4.0 if gradient_based else 6.0, 8).state_dict()
    del second["output"]
    result = server.aggregate(
        local_models={0: first, 1: second}, staleness={0: 0, 1: 1}
    )

    # Apply the two steps with weights 1/4 and 1/8. Counters use a plain mean.
    assert result["embedding"].item() == result["output"].item() == 4.5
    assert model.output.item() == 4.5
    assert result["counter"].item() == 6
    assert "output" not in second


@pytest.mark.parametrize("compact_client", [None, 0, 1])
@pytest.mark.parametrize("gradient_based", [False, True])
def test_tied_queue_weights(gradient_based, compact_client):
    model = _model(2.0, 0)
    server = FedQueueAggregator(
        model=model,
        aggregator_configs=OmegaConf.create(
            dict(
                staleness_fn="harmonic",
                staleness_fn_kwargs={"beta": 0.5},
                gradient_based=gradient_based,
            )
        ),
    )
    server.set_client_sample_size(0, 1)
    server.set_client_sample_size(1, 2)
    uploads = {
        0: _model(-8.0 if gradient_based else 10.0, 4).state_dict(),
        1: _model(-4.0 if gradient_based else 6.0, 8).state_dict(),
    }
    if compact_client is not None:
        del uploads[compact_client]["output"]

    result = server.aggregate(
        local_models=uploads, staleness={0: 0, 1: 1}, local_steps={0: 1, 1: 1}
    )

    # Sample sizes 1 and 2 with decay factors 1 and 2/3 give weights 3/7 and 4/7.
    expected = (3 * 10 + 4 * 6) / 7
    assert result["embedding"].item() == pytest.approx(expected)
    assert ("output" in result) == (compact_client != 0)
    if "output" in result:
        assert result["output"].item() == pytest.approx(expected)
    assert model.output.item() == pytest.approx(expected)
    assert result["counter"].item() == 6
    if compact_client is not None:
        assert "output" not in uploads[compact_client]
