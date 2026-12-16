import pytest

mlflow = pytest.importorskip("mlflow")

from appfl.cli.mlflow_sync import main  # noqa: E402
from appfl.logger.mlflow_logger import (  # noqa: E402
    ClientMetricsLogger,
    ServerMetricsWriter,
)


def _uri(tmp_path, name):
    return f"file:{tmp_path / name}"


def _client(tmp_path, folder="Client1_20261202-101500"):
    return ClientMetricsLogger(
        experiment_name="appfl-test",
        tracking_uri=_uri(tmp_path, "client_mlruns"),
        outbox_dir=str(tmp_path / "mlflow_outbox" / folder),
    )


def _server_history(tmp_path, key, run_name="server"):
    client = mlflow.tracking.MlflowClient(tracking_uri=_uri(tmp_path, "server_mlruns"))
    experiment = client.get_experiment_by_name("appfl-test")
    (run,) = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.`mlflow.runName` = '{run_name}'",
    )
    return [(m.step, m.value) for m in client.get_metric_history(run.info.run_id, key)]


def _sync(tmp_path, folders=("Client1_20261202-101500",), *extra):
    return main(
        [
            *(str(tmp_path / "mlflow_outbox" / folder) for folder in folders),
            "--tracking-uri",
            _uri(tmp_path, "server_mlruns"),
            "--experiment-name",
            "appfl-test",
            *extra,
        ]
    )


def test_sync_adds_only_the_rows_the_server_missed(tmp_path):
    client = _client(tmp_path)
    client.log_step({"loss": 1.0}, step=1)
    client.log_step({"loss": 2.0}, step=2)

    # The server writes the first update, but its reply never reaches the client
    writer = ServerMetricsWriter(
        experiment_name="appfl-test",
        run_name="server",
        tracking_uri=_uri(tmp_path, "server_mlruns"),
    )
    writer.submit("Client1", client.pending_rows())
    writer.close()
    client.log_step({"loss": 3.0}, step=3)

    assert _sync(tmp_path) == 0
    assert _server_history(tmp_path, "Client1_loss") == [(1, 1.0), (2, 2.0), (3, 3.0)]
    assert _client(tmp_path).pending_rows() is None  # synced rows left the outbox

    # Running it again writes nothing more
    assert _sync(tmp_path) == 0
    assert len(_server_history(tmp_path, "Client1_loss")) == 3


def test_sync_creates_the_run_when_the_server_wrote_nothing(tmp_path):
    _client(tmp_path, "Client1_20261202-101500").log_step({"loss": 1.0}, step=1)
    _client(tmp_path, "site_a_20261202-101500").log_step({"loss": 2.0}, step=1)

    folders = ("Client1_20261202-101500", "site_a_20261202-101500")
    assert _sync(tmp_path, folders) == 0
    assert _server_history(tmp_path, "Client1_loss") == [(1, 1.0)]
    assert _server_history(tmp_path, "site_a_loss") == [(1, 2.0)]


def test_dry_run_writes_and_removes_nothing(tmp_path):
    client = _client(tmp_path)
    client.log_step({"loss": 1.0}, step=1)

    assert _sync(tmp_path, ("Client1_20261202-101500",), "--dry-run") == 0
    store = mlflow.tracking.MlflowClient(tracking_uri=_uri(tmp_path, "server_mlruns"))
    assert store.get_experiment_by_name("appfl-test") is None
    assert client.pending_rows() is not None


def test_client_id_option_overrides_the_folder_name(tmp_path):
    _client(tmp_path, "renamed").log_step({"loss": 1.0}, step=1)
    assert (
        _sync(tmp_path, ("renamed",), "--client-id", "Client7", "--run-name", "merged")
        == 0
    )
    assert _server_history(tmp_path, "Client7_loss", run_name="merged") == [(1, 1.0)]


def test_folders_that_are_not_an_outbox_are_refused(tmp_path):
    client = _client(tmp_path)
    client.log_step({"loss": 1.0}, step=1)
    # The parent folder may hold outboxes of several experiments
    parent = main(
        [
            str(tmp_path / "mlflow_outbox"),
            "--tracking-uri",
            _uri(tmp_path, "server_mlruns"),
            "--experiment-name",
            "appfl-test",
        ]
    )
    assert parent == 1
    assert _sync(tmp_path, ("Client1_20261202-101500", "missing")) == 1
    assert _client(tmp_path).pending_rows() is not None
