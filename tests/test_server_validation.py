from unittest.mock import Mock, patch

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import IterableDataset, TensorDataset

from appfl.agent import ServerAgent


class ValidationStream(IterableDataset):
    def __init__(self, values):
        self.values = values

    def __iter__(self):
        for value in self.values:
            yield torch.tensor([value]), torch.zeros(1)


class FilteredStream(ValidationStream):
    def __len__(self):
        # The source has four rows, but only some survive the filter.
        return 4


def server_with_data(dataset, shuffle=False, batch_size=1):
    server = ServerAgent.__new__(ServerAgent)
    server.server_agent_config = OmegaConf.create(
        {
            "server_configs": {
                "val_data_configs": {
                    "dataset_path": "data.py",
                    "dataset_name": "validation",
                    "batch_size": batch_size,
                    "shuffle": shuffle,
                }
            }
        }
    )
    server.model = torch.nn.Identity()
    server.loss_fn = torch.nn.MSELoss()
    server.metric = Mock(return_value=0.0)
    with patch("appfl.agent.server.run_function_from_file", return_value=dataset):
        server._load_val_data()
    return server


@pytest.mark.parametrize("stream", [FilteredStream, ValidationStream])
def test_global_loss_uses_observed_batches(stream):
    server = server_with_data(stream([1.0, 3.0]))
    assert server.server_validate() == (5.0, 0.0)
    targets, predictions = server.metric.call_args.args
    assert targets.tolist() == [[0.0], [0.0]]
    assert predictions.tolist() == [[1.0], [3.0]]


@pytest.mark.parametrize("shuffle", [False, True])
def test_empty_server_split_has_no_score(shuffle):
    empty = TensorDataset(torch.empty(0, 1), torch.empty(0, 1))
    server = server_with_data(empty, shuffle)
    assert server.server_validate() is None
    server.metric.assert_not_called()


def test_server_validation_can_be_empty_for_one_round():
    stream = FilteredStream([])
    server = server_with_data(stream)
    assert server.server_validate() is None
    server.metric.assert_not_called()
    stream.values = [0.0]
    assert server.server_validate() == (0.0, 0.0)
    server.metric.assert_called_once()


def test_last_partial_batch_still_counts_as_one_batch():
    data = TensorDataset(torch.tensor([[1.0], [1.0], [3.0]]), torch.zeros(3, 1))
    server = server_with_data(data, batch_size=2)
    # Batch losses are 1 and 9, regardless of the number of rows in each.
    assert server.server_validate() == (5.0, 0.0)
