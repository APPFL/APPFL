"""Registered buffers are averaged independently of client weighting."""

import pytest
import torch
from omegaconf import OmegaConf

from appfl.algorithm.aggregator import (
    FedBuffAggregator,
    FedCompassAggregator,
    FedQueueAggregator,
)


@pytest.mark.parametrize(
    "aggregator_cls,optimize_memory",
    [
        (FedQueueAggregator, True),
        (FedCompassAggregator, True),
        (FedCompassAggregator, False),
        (FedBuffAggregator, True),
        (FedBuffAggregator, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_async_registered_buffers(aggregator_cls, optimize_memory, dtype):
    model = torch.nn.Linear(1, 1, bias=False).to(dtype)
    model.register_buffer("variance", torch.zeros(1, dtype=dtype))
    model.register_buffer("enabled", torch.tensor([1], dtype=torch.uint8))
    model.register_buffer("counter", torch.tensor([0], dtype=torch.uint8))
    model.register_buffer("offset", torch.tensor([0], dtype=torch.int16))
    model.register_buffer("mask", torch.tensor([False, False]))
    server = aggregator_cls(
        model=model,
        aggregator_configs=OmegaConf.create(
            dict(K=2, num_clients=2, alpha=1.0, optimize_memory=optimize_memory)
        ),
    )
    uploads = {}
    for client in (0, 1):
        server.set_client_sample_size(client, 1 + 2 * client)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        state["weight"].fill_(1.0 + 2 * client)
        state["variance"].fill_(32000.0 + 16000.0 * client)
        state["counter"].fill_(200 + 2 * client)
        state["offset"].fill_(-30000 - 3 * client)
        state["mask"][client] = True
        uploads[client] = state

    if aggregator_cls is FedBuffAggregator:
        server.aggregate(0, uploads[0])
        result = server.aggregate(1, uploads[1])
    else:
        result = server.aggregate(
            local_models=uploads, staleness={0: 0, 1: 0}, local_steps={0: 1, 1: 1}
        )

    # Only FedQueue uses the reported sample sizes with these settings.
    expected = 2.5 if aggregator_cls is FedQueueAggregator else 2.0
    torch.testing.assert_close(
        result["weight"], torch.tensor([[expected]], dtype=dtype)
    )
    torch.testing.assert_close(result["variance"], torch.tensor([40000.0], dtype=dtype))
    torch.testing.assert_close(result["enabled"], torch.tensor([1], dtype=torch.uint8))
    torch.testing.assert_close(
        result["counter"], torch.tensor([201], dtype=torch.uint8)
    )
    torch.testing.assert_close(
        result["offset"], torch.tensor([-30001], dtype=torch.int16)
    )
    torch.testing.assert_close(result["mask"], torch.tensor([True, True]))
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, result[name])
