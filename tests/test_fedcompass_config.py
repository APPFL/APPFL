"""Run the MONAI server configuration without a model or training data."""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from appfl.algorithm.aggregator import FedCompassAggregator


@pytest.mark.parametrize("grouped", [False, True])
def test_fedcompass_server_config(grouped):
    configs = Path(__file__).resolve().parents[1] / "examples/resources/configs"
    config = OmegaConf.load(configs / "monai/server_fedcompass.yaml")
    options = config.server_configs.aggregator_kwargs
    options.num_clients = config.server_configs.num_clients
    options.gradient_based = config.client_configs.train_configs.send_gradient
    aggregator = FedCompassAggregator(model=None, aggregator_configs=options)
    first = {"weight": torch.tensor([2.0])}
    second = {"weight": torch.tensor([10.0])}

    if grouped:
        result = aggregator.aggregate(
            local_models={"a": first, "b": second}, staleness={"a": 0, "b": 0}
        )
    else:
        aggregator.aggregate(client_id="a", local_model=first, staleness=0)
        result = aggregator.aggregate(client_id="b", local_model=second, staleness=0)

    # Two equally weighted clients and no delay give the second update weight 0.45.
    assert result["weight"].item() == pytest.approx(5.6)
