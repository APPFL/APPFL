import pytest

mlflow = pytest.importorskip("mlflow")
pytest.importorskip("lightning.pytorch")

from appfl.agent import ClientAgent, ServerAgent  # noqa: E402
from appfl.logger.mlflow_logger import ServerMetricsWriter  # noqa: E402

from test_lightning_trainer import StepLoggingModule, _make_trainer  # noqa: E402


class _EchoScheduler:
    """Returns the local model as the global model and records the kwargs it got."""

    def __init__(self):
        self.kwargs = []

    def schedule(self, client_id, local_model, **kwargs):
        self.kwargs.append(kwargs)
        return local_model


def _client_agent(tmp_path):
    trainer = _make_trainer(
        {
            "mode": "step",
            "num_local_steps": 4,
            "train_batch_size": 16,
            "do_validation": True,
            "do_pre_validation": True,
            "log_every_n_steps": 1,
            "mlflow_configs": {
                "enable_mlflow": True,
                "experiment_name": "appfl-test",
                "tracking_uri": f"file:{tmp_path / 'client_mlruns'}",
                "report_to_server": True,
                "outbox_dir": str(tmp_path / "outbox"),
            },
        },
        model_cls=StepLoggingModule,
    )
    agent = ClientAgent.__new__(ClientAgent)
    agent.trainer = trainer
    agent.enable_compression = False
    agent.optimize_memory = False
    return agent


def _server_agent(tmp_path):
    agent = ServerAgent.__new__(ServerAgent)
    agent.optimize_memory = False
    agent.scheduler = _EchoScheduler()
    agent.training_finished = lambda: False
    agent.metrics_writer = ServerMetricsWriter(
        experiment_name="appfl-test",
        run_name="server",
        tracking_uri=f"file:{tmp_path / 'server_mlruns'}",
    )
    return agent


def _histories(tracking_uri, run_id, prefix=""):
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    return {
        key[len(prefix) :]: [
            (m.step, m.value) for m in client.get_metric_history(run_id, key)
        ]
        for key in client.get_run(run_id).data.metrics
    }


def test_client_metrics_reach_the_server_run(tmp_path):
    client, server = _client_agent(tmp_path), _server_agent(tmp_path)
    for round in range(2):
        client.trainer.train(round=round)
        params, metadata = client.get_parameters()
        global_model = server.global_update(
            "Client1", params, blocking=True, **metadata
        )
        client.load_parameters(global_model)
    server.clean_up()

    # The rows never reach the scheduler, the per-round results still do
    assert all("_mlflow_metrics" not in kwargs for kwargs in server.scheduler.kwargs)
    assert all("val_loss" in kwargs for kwargs in server.scheduler.kwargs)

    # Both rounds were acknowledged after the server replied
    assert client.trainer.metrics_logger.pending_rows() is None

    local = _histories(
        f"file:{tmp_path / 'client_mlruns'}", client.trainer.metrics_logger.run_id
    )
    on_server = _histories(
        f"file:{tmp_path / 'server_mlruns'}",
        server.metrics_writer.run_id,
        prefix="Client1_",
    )
    assert on_server == local
    assert len(on_server["train_loss_step"]) == 8


def test_unacknowledged_rows_are_sent_again(tmp_path):
    client = _client_agent(tmp_path)
    client.trainer.train(round=0)
    _, first = client.get_parameters()
    # No reply from the server, so nothing is acknowledged
    client.trainer.train(round=1)
    _, second = client.get_parameters()
    first_rows, second_rows = first["_mlflow_metrics"], second["_mlflow_metrics"]
    assert second_rows["seq"][: len(first_rows["seq"])] == first_rows["seq"]
    assert second_rows["seq_end"] > first_rows["seq_end"]
