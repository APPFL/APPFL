import json
import sys

import pytest

mlflow = pytest.importorskip("mlflow")

from appfl.logger.mlflow_logger import (  # noqa: E402
    ClientMetricsLogger,
    ServerMetricsWriter,
)


def _logger(tmp_path, outbox=True, **kwargs):
    return ClientMetricsLogger(
        experiment_name="appfl-test",
        run_name="Client1",
        tracking_uri=f"file:{tmp_path / 'mlruns'}",
        outbox_dir=str(tmp_path / "outbox") if outbox else None,
        **kwargs,
    )


def _history(tmp_path, run_id, key):
    client = mlflow.tracking.MlflowClient(tracking_uri=f"file:{tmp_path / 'mlruns'}")
    return [(m.step, m.value) for m in client.get_metric_history(run_id, key)]


def _rows(payload):
    """Columnar payload -> list of (key, step, value)."""
    return [
        (payload["keys"][k], step, value)
        for k, step, value in zip(payload["k"], payload["step"], payload["value"])
    ]


def test_log_step_writes_local_run_and_outbox(tmp_path):
    logger = _logger(tmp_path)
    logger.log_step({"train_loss_step": 0.9, "epoch": 0}, step=1)
    logger.log_step({"train_loss_step": 0.7, "epoch": 0}, step=2)

    assert _history(tmp_path, logger.run_id, "train_loss_step") == [(1, 0.9), (2, 0.7)]
    run = mlflow.tracking.MlflowClient(
        tracking_uri=f"file:{tmp_path / 'mlruns'}"
    ).get_run(logger.run_id)
    assert run.info.run_name == "Client1"

    payload = logger.pending_rows()
    assert payload["seq_end"] == 4
    assert sorted(_rows(payload)) == sorted(
        [
            ("train_loss_step", 1, 0.9),
            ("epoch", 1, 0.0),
            ("train_loss_step", 2, 0.7),
            ("epoch", 2, 0.0),
        ]
    )


def test_pending_rows_respects_max_rows(tmp_path):
    logger = _logger(tmp_path)
    for step in range(5):
        logger.log_step({"loss": float(step)}, step=step)
    payload = logger.pending_rows(max_rows=2)
    assert payload["seq_end"] == 2
    assert _rows(payload) == [("loss", 0, 0.0), ("loss", 1, 1.0)]


def test_ack_and_reopen_keep_unsent_rows_and_seq(tmp_path):
    logger = _logger(tmp_path)
    for step in range(3):
        logger.log_step({"loss": float(step)}, step=step)
    logger.ack(2)
    assert _rows(logger.pending_rows()) == [("loss", 2, 2.0)]

    # A restarted client sees the same unsent rows and keeps counting seq
    reopened = _logger(tmp_path)
    assert _rows(reopened.pending_rows()) == [("loss", 2, 2.0)]
    reopened.log_step({"loss": 3.0}, step=3)
    payload = reopened.pending_rows()
    assert payload["seq_end"] == 4
    assert _rows(payload) == [("loss", 2, 2.0), ("loss", 3, 3.0)]

    # Acking everything leaves an empty outbox that still remembers the cursor
    reopened.ack(4)
    assert reopened.pending_rows() is None
    again = _logger(tmp_path)
    again.log_step({"loss": 5.0}, step=5)
    assert again.pending_rows()["seq_end"] == 5


def test_outbox_survives_a_line_cut_short_by_a_crash(tmp_path):
    logger = _logger(tmp_path)
    logger.log_step({"loss": 1.0}, step=1)
    with open(tmp_path / "outbox" / "rows.jsonl", "a") as f:
        f.write(json.dumps({"seq": 2, "key": "loss"})[:10])  # torn write

    reopened = _logger(tmp_path)
    reopened.log_step({"loss": 3.0}, step=3)
    assert _rows(reopened.pending_rows()) == [("loss", 1, 1.0), ("loss", 3, 3.0)]


def test_local_failure_does_not_raise_or_block_the_outbox(tmp_path, monkeypatch):
    logger = _logger(tmp_path)
    calls = []

    def broken(*args):
        calls.append(args)
        raise RuntimeError("tracking store unavailable")

    monkeypatch.setattr(logger, "_write_local", broken)
    logger.log_step({"loss": 1.0}, step=1)
    logger.log_step({"loss": 2.0}, step=2)  # within retry_after_s: not retried

    assert len(calls) == 1
    assert _rows(logger.pending_rows()) == [("loss", 1, 1.0), ("loss", 2, 2.0)]


def test_local_writes_resume_after_retry_interval(tmp_path, monkeypatch):
    logger = _logger(tmp_path, retry_after_s=0.0)
    real_write = logger._write_local
    state = {"fail": True}

    def flaky(*args):
        if state["fail"]:
            raise RuntimeError("tracking store unavailable")
        real_write(*args)

    monkeypatch.setattr(logger, "_write_local", flaky)
    logger.log_step({"loss": 1.0}, step=1)
    state["fail"] = False
    logger.log_step({"loss": 2.0}, step=2)
    assert _history(tmp_path, logger.run_id, "loss") == [(2, 2.0)]


def test_outbox_failure_does_not_raise_or_block_local(tmp_path, monkeypatch):
    logger = _logger(tmp_path)

    def broken(*args):
        raise OSError("disk full")

    monkeypatch.setattr(logger.outbox, "append", broken)
    logger.log_step({"loss": 1.0}, step=1)
    assert _history(tmp_path, logger.run_id, "loss") == [(1, 1.0)]
    assert logger.pending_rows() is None


def test_unusable_outbox_dir_disables_only_the_outbox(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    logger = ClientMetricsLogger(
        experiment_name="appfl-test",
        tracking_uri=f"file:{tmp_path / 'mlruns'}",
        outbox_dir=str(blocker / "outbox"),
    )
    assert logger.outbox is None
    logger.log_step({"loss": 1.0}, step=1)
    assert _history(tmp_path, logger.run_id, "loss") == [(1, 1.0)]


def test_log_params_flattens_nested_dicts(tmp_path):
    logger = _logger(tmp_path, outbox=False)
    logger.log_params({"lr": 0.1, "optim": {"name": "SGD", "momentum": 0.9}})
    params = (
        mlflow.tracking.MlflowClient(tracking_uri=f"file:{tmp_path / 'mlruns'}")
        .get_run(logger.run_id)
        .data.params
    )
    assert params == {"lr": "0.1", "optim/name": "SGD", "optim/momentum": "0.9"}


def test_missing_mlflow_fails_at_construction(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match="pip install mlflow"):
        _logger(tmp_path)


def test_payload_names_its_outbox_and_carries_each_rows_seq(tmp_path):
    logger = _logger(tmp_path)
    logger.log_step({"a": 1.0, "b": 2.0}, step=1)
    payload = logger.pending_rows()
    assert payload["seq"] == [1, 2]
    assert payload["source"] == _logger(tmp_path).pending_rows()["source"]
    other = ClientMetricsLogger(
        tracking_uri=f"file:{tmp_path / 'mlruns'}",
        outbox_dir=str(tmp_path / "other_outbox"),
    )
    other.log_step({"a": 1.0}, step=1)
    assert other.pending_rows()["source"] != payload["source"]


def _writer(tmp_path, **kwargs):
    return ServerMetricsWriter(
        experiment_name="appfl-test",
        run_name="server",
        tracking_uri=f"file:{tmp_path / 'mlruns'}",
        **kwargs,
    )


def test_server_writer_prefixes_metrics_with_the_client_id(tmp_path):
    client1 = _logger(tmp_path)
    other = ClientMetricsLogger(
        tracking_uri=f"file:{tmp_path / 'mlruns'}",
        outbox_dir=str(tmp_path / "outbox2"),
    )
    client1.log_step({"loss": 0.9}, step=1)
    client1.log_step({"loss": 0.7}, step=2)
    other.log_step({"loss": 0.5}, step=1)

    writer = _writer(tmp_path)
    writer.submit("Client1", client1.pending_rows())
    writer.submit("Client2", other.pending_rows())
    writer.close()

    assert _history(tmp_path, writer.run_id, "Client1_loss") == [(1, 0.9), (2, 0.7)]
    assert _history(tmp_path, writer.run_id, "Client2_loss") == [(1, 0.5)]
    run = mlflow.tracking.MlflowClient(
        tracking_uri=f"file:{tmp_path / 'mlruns'}"
    ).get_run(writer.run_id)
    assert run.info.run_name == "server"
    assert run.info.status == "FINISHED"


def test_server_writer_writes_resent_rows_once(tmp_path):
    client = _logger(tmp_path)
    client.log_step({"loss": 1.0}, step=1)
    first = client.pending_rows()
    client.log_step({"loss": 2.0}, step=2)
    second = client.pending_rows()  # unacked: contains step 1 again

    # A restarted client has a new outbox, whose seq starts again from 1
    restarted = ClientMetricsLogger(
        tracking_uri=f"file:{tmp_path / 'mlruns'}",
        outbox_dir=str(tmp_path / "outbox_restarted"),
    )
    restarted.log_step({"loss": 3.0}, step=3)

    writer = _writer(tmp_path)
    for payload in (first, second, second, restarted.pending_rows()):
        writer.submit("Client1", payload)
    writer.close()
    assert _history(tmp_path, writer.run_id, "Client1_loss") == [
        (1, 1.0),
        (2, 2.0),
        (3, 3.0),
    ]


def test_server_writer_retries_after_a_store_failure(tmp_path, monkeypatch):
    from mlflow.tracking import MlflowClient

    real_log_batch = MlflowClient.log_batch
    calls = []

    def flaky(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("tracking store unavailable")
        return real_log_batch(self, *args, **kwargs)

    monkeypatch.setattr(MlflowClient, "log_batch", flaky)
    client = _logger(tmp_path)
    client.log_step({"loss": 1.0}, step=1)

    writer = _writer(tmp_path, retry_after_s=0.05)
    writer.submit("Client1", client.pending_rows())
    writer.close()
    assert len(calls) >= 2
    assert _history(tmp_path, writer.run_id, "Client1_loss") == [(1, 1.0)]


def test_server_writer_ignores_malformed_payloads(tmp_path):
    writer = _writer(tmp_path)
    writer.submit("Client1", {"keys": ["loss"], "seq": [1, 2], "k": [0]})
    writer.submit("Client1", "not a payload")
    writer.close()
    assert writer.run_id is None
