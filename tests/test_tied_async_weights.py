import pytest
import torch
from omegaconf import OmegaConf

from appfl.algorithm.aggregator import FedAsyncAggregator, FedBuffAggregator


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
        result = server.aggregate(client, upload)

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
