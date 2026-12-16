"""
Local-first metric logging for FL.

`ClientMetricsLogger` writes every metric row to two independent sinks:

- a local MLflow run (`log_step_local`), meant to live on the client's own disk
  (a `sqlite:///...` or file store), and
- optionally, an outbox on disk (`log_step_server`) holding the rows not yet
  delivered to the APPFL server, so they can travel with the model updates and
  survive a client restart.

A failure in one sink is logged as a warning and never reaches the training loop
or the other sink.

`ServerMetricsWriter` writes the rows clients send into one MLflow run on the
server, with every metric prefixed by the client id.
"""

import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

# MLflow limits per `log_batch` call
_MAX_METRICS_PER_BATCH = 1000
_MAX_PARAMS_PER_BATCH = 100
_MAX_TAGS_PER_BATCH = 100
_MAX_PARAM_VALUE_LENGTH = 6000


class ClientMetricsLogger:
    """
    :param experiment_name: MLflow experiment of the local run, created if missing.
    :param run_name: name of the local MLflow run.
    :param tracking_uri: local MLflow store, e.g. `sqlite:///./output/mlflow.db`.
        `None` uses MLflow's default (`MLFLOW_TRACKING_URI` or `./mlruns`).
    :param outbox_dir: directory of the outbox; `None` disables `log_step_server`.
    :param retry_after_s: after a local MLflow failure, skip local writes for this
        many seconds instead of retrying (and possibly blocking) on every step.
    """

    def __init__(
        self,
        experiment_name: str = "appfl",
        run_name: Optional[str] = None,
        tracking_uri: Optional[str] = None,
        outbox_dir: Optional[str] = None,
        retry_after_s: float = 30.0,
    ):
        try:
            import mlflow  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "MLflow logging is enabled but `mlflow` is not installed: pip install mlflow"
            ) from e
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self.retry_after_s = retry_after_s
        self.run_id: Optional[str] = None
        self._client = None
        self._failing = {"local": False, "outbox": False}
        self._local_retry_at = 0.0
        self.outbox: Optional[MetricOutbox] = None
        if outbox_dir is not None:
            self._guarded("outbox", self._open_outbox, outbox_dir)

    def log_step(self, metrics: Dict[str, float], step: int) -> None:
        """Write one step's metrics to the local run and to the outbox."""
        timestamp_ms = int(time.time() * 1000)
        self.log_step_local(metrics, step, timestamp_ms)
        self.log_step_server(metrics, step, timestamp_ms)

    def log_step_local(
        self, metrics: Dict[str, float], step: int, timestamp_ms: Optional[int] = None
    ) -> None:
        if time.monotonic() < self._local_retry_at:
            return
        self._guarded(
            "local",
            self._write_local,
            metrics,
            step,
            timestamp_ms or int(time.time() * 1000),
        )

    def log_step_server(
        self, metrics: Dict[str, float], step: int, timestamp_ms: Optional[int] = None
    ) -> None:
        if self.outbox is not None:
            self._guarded(
                "outbox",
                self.outbox.append,
                metrics,
                step,
                timestamp_ms or int(time.time() * 1000),
            )

    def log_params(self, params: Dict[str, Any]) -> None:
        if time.monotonic() >= self._local_retry_at:
            self._guarded("local", self._write_params, params)

    def end_run(self, status: str = "FINISHED") -> None:
        """Mark the local run finished; later writes still go to the same run."""
        if self.run_id is not None:
            self._guarded(
                "local", lambda: self._client.set_terminated(self.run_id, status)
            )

    def pending_rows(self, max_rows: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """
        Rows not yet acknowledged by the server, oldest first, in columnar form:
        `{"source", "seq_end", "keys", "seq", "k", "step", "value", "ts"}` where
        `k[i]` indexes `keys` and `source` identifies the outbox the `seq` numbers
        belong to. Returns `None` when there is nothing to send or the outbox is
        unavailable.
        """
        if self.outbox is None:
            return None
        try:
            return self.outbox.pending(max_rows)
        except Exception as e:
            _log.warning(f"Reading the metric outbox failed: {e}")
            return None

    def ack(self, seq: int) -> None:
        """Mark every row with `seq` up to and including `seq` as delivered."""
        if self.outbox is not None:
            self._guarded("outbox", self.outbox.ack, seq)

    def _open_outbox(self, outbox_dir: str) -> None:
        self.outbox = MetricOutbox(outbox_dir)

    def _guarded(self, sink: str, fn, *args) -> None:
        try:
            fn(*args)
        except Exception as e:
            if sink == "local":
                self._local_retry_at = time.monotonic() + self.retry_after_s
            if not self._failing[sink]:
                _log.warning(
                    f"MLflow {sink} logging failed, training continues: {type(e).__name__}: {e}"
                )
            self._failing[sink] = True
        else:
            if self._failing[sink]:
                _log.warning(f"MLflow {sink} logging recovered")
            self._failing[sink] = False

    def _ensure_run(self):
        if self.run_id is None:
            client = _mlflow_client(self.tracking_uri)
            self.run_id = _create_run(client, self.experiment_name, self.run_name)
            self._client = client
        return self._client

    def _write_local(self, metrics: Dict[str, float], step: int, timestamp_ms: int):
        from mlflow.entities import Metric

        client = self._ensure_run()
        rows = [
            Metric(key, float(value), timestamp_ms, int(step))
            for key, value in metrics.items()
        ]
        for i in range(0, len(rows), _MAX_METRICS_PER_BATCH):
            client.log_batch(self.run_id, metrics=rows[i : i + _MAX_METRICS_PER_BATCH])

    def _write_params(self, params: Dict[str, Any]):
        from mlflow.entities import Param

        client = self._ensure_run()
        rows = [
            Param(key, str(value)[:_MAX_PARAM_VALUE_LENGTH])
            for key, value in _flatten(params).items()
        ]
        for i in range(0, len(rows), _MAX_PARAMS_PER_BATCH):
            client.log_batch(self.run_id, params=rows[i : i + _MAX_PARAMS_PER_BATCH])


class MetricOutbox:
    """
    Metric rows not yet delivered to the server, kept in one directory:
    `rows.jsonl` (one JSON row per line), `acked_seq` (the delivery cursor) and
    `source` (a random id naming this outbox, so the server can tell the `seq`
    numbers of two outboxes of the same client apart).
    Every row gets a `seq` one higher than the previous row, also across restarts.
    """

    def __init__(self, path: str):
        os.makedirs(path, exist_ok=True)
        self._rows_path = os.path.join(path, "rows.jsonl")
        self._acked_path = os.path.join(path, "acked_seq")
        source_path = os.path.join(path, "source")
        if not os.path.exists(source_path):
            _atomic_write(source_path, uuid.uuid4().hex)
        with open(source_path) as f:
            self.source = f.read().strip()
        self.acked_seq = 0
        if os.path.exists(self._acked_path):
            with open(self._acked_path) as f:
                self.acked_seq = int(f.read().strip() or 0)
        self._pending: List[Dict[str, Any]] = []
        if os.path.exists(self._rows_path):
            with open(self._rows_path) as f:
                content = f.read()
            for line in content.splitlines():
                try:
                    row = json.loads(line)
                except ValueError:  # a line cut short by a crash
                    continue
                if row["seq"] > self.acked_seq:
                    self._pending.append(row)
            if content and not content.endswith("\n"):
                # Keep the next row off the line the crash cut short
                with open(self._rows_path, "a") as f:
                    f.write("\n")
        self.last_seq = max([self.acked_seq] + [row["seq"] for row in self._pending])

    def append(self, metrics: Dict[str, float], step: int, timestamp_ms: int):
        rows = []
        for key, value in metrics.items():
            self.last_seq += 1
            rows.append(
                {
                    "seq": self.last_seq,
                    "key": key,
                    "step": int(step),
                    "value": float(value),
                    "ts": timestamp_ms,
                }
            )
        with open(self._rows_path, "a") as f:
            f.write("".join(json.dumps(row) + "\n" for row in rows))
        self._pending.extend(rows)

    def pending(self, max_rows: Optional[int] = None) -> Optional[Dict[str, Any]]:
        rows = self._pending if max_rows is None else self._pending[:max_rows]
        if not rows:
            return None
        keys = sorted({row["key"] for row in rows})
        index = {key: i for i, key in enumerate(keys)}
        return {
            "source": self.source,
            "seq_end": rows[-1]["seq"],
            "keys": keys,
            "seq": [row["seq"] for row in rows],
            "k": [index[row["key"]] for row in rows],
            "step": [row["step"] for row in rows],
            "value": [row["value"] for row in rows],
            "ts": [row["ts"] for row in rows],
        }

    def ack(self, seq: int):
        if seq <= self.acked_seq:
            return
        # Cursor first: after a crash between the two writes, the delivered rows
        # still in `rows.jsonl` are filtered out by the cursor when reopening.
        _atomic_write(self._acked_path, str(seq))
        self.acked_seq = seq
        self._pending = [row for row in self._pending if row["seq"] > seq]
        _atomic_write(
            self._rows_path, "".join(json.dumps(row) + "\n" for row in self._pending)
        )


class ServerMetricsWriter:
    """
    Writes the metric rows that clients send with their model updates (the payload
    of `ClientMetricsLogger.pending_rows`) into one MLflow run, prefixing every
    metric with the client id, e.g. `Client1_train_loss_step`.

    Writing happens on a background thread, so a slow or unreachable tracking
    store never delays aggregation. Rows that fail to be written are kept in
    memory and retried every `retry_after_s` seconds; rows a client sends again
    (e.g. after a lost response) are written only once. How far each client
    outbox is written is kept in a run tag (`seq_tag`), so `appfl-mlflow-sync`
    can later add only the rows the server never received.

    :param experiment_name: MLflow experiment of the run, created if missing.
    :param run_name: name of the run.
    :param tracking_uri: MLflow store of the server.
    :param retry_after_s: seconds between attempts while the store fails.
    :param max_buffered_rows: rows kept in memory while the store fails; the
        oldest are dropped beyond this.
    """

    def __init__(
        self,
        experiment_name: str = "appfl",
        run_name: Optional[str] = None,
        tracking_uri: Optional[str] = None,
        retry_after_s: float = 30.0,
        max_buffered_rows: int = 1_000_000,
    ):
        try:
            import mlflow  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "MLflow logging is enabled but `mlflow` is not installed: pip install mlflow"
            ) from e
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self.retry_after_s = retry_after_s
        self.max_buffered_rows = max_buffered_rows
        self.run_id: Optional[str] = None
        self._client = None
        self._failing = False
        self._lock = threading.Lock()
        self._buffer: List[Any] = []
        # Highest seq received per (client id, outbox source)
        self._received_seq: Dict[Any, int] = {}
        self._wake = threading.Event()
        self._closing = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="appfl-mlflow-writer", daemon=True
        )
        self._thread.start()

    def submit(self, client_id: Any, payload: Dict[str, Any]) -> None:
        """Queue one client's rows for writing; never raises."""
        client_id = str(client_id)
        try:
            source = (client_id, str(payload.get("source", "")))
            with self._lock:
                if self._closing.is_set():
                    return
                last_seq = self._received_seq.get(source, 0)
                rows = payload_rows(client_id, payload, after_seq=last_seq)
                self._received_seq[source] = max([last_seq] + list(payload["seq"]))
                self._buffer.extend(rows)
                self._drop_overflow()
        except Exception as e:
            _log.warning(
                f"Ignoring malformed metrics from client {client_id}: {type(e).__name__}: {e}"
            )
            return
        if rows:
            self._wake.set()

    def close(self, timeout: float = 30.0) -> None:
        """Write what is buffered (one last attempt) and end the run."""
        self._closing.set()
        self._wake.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            _log.warning("MLflow server writer did not finish within the timeout")

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                rows, self._buffer = self._buffer, []
            unwritten = self._write(rows) if rows else []
            if unwritten:
                with self._lock:
                    self._buffer[:0] = unwritten
                    self._drop_overflow()
                if self._closing.is_set():
                    _log.warning(
                        f"MLflow server writer stopped with {len(self._buffer)} rows unwritten"
                    )
                    break
                self._closing.wait(self.retry_after_s)
                self._wake.set()
            elif self._closing.is_set():
                with self._lock:
                    if not self._buffer:
                        break
                self._wake.set()
        if self.run_id is not None:
            try:
                self._client.set_terminated(self.run_id, "FINISHED")
            except Exception:
                pass

    def _write(self, rows: List[Any]) -> List[Any]:
        """Write `rows` in batches; return the rows not written."""
        i = 0
        try:
            if self.run_id is None:
                client = _mlflow_client(self.tracking_uri)
                self.run_id = _create_run(client, self.experiment_name, self.run_name)
                self._client = client
            for i in range(0, len(rows), _MAX_METRICS_PER_BATCH):
                log_rows(
                    self._client, self.run_id, rows[i : i + _MAX_METRICS_PER_BATCH]
                )
        except Exception as e:
            if not self._failing:
                _log.warning(
                    f"MLflow server logging failed, retrying in {self.retry_after_s}s: "
                    f"{type(e).__name__}: {e}"
                )
            self._failing = True
            return rows[i:]
        if self._failing:
            _log.warning("MLflow server logging recovered")
        self._failing = False
        return []

    def _drop_overflow(self):
        overflow = len(self._buffer) - self.max_buffered_rows
        if overflow > 0:
            del self._buffer[:overflow]
            _log.warning(f"MLflow server writer dropped the {overflow} oldest rows")


def seq_tag(client_id: str, source: str) -> str:
    """
    Name of the run tag holding the highest `seq` of one client outbox already
    written to the run, so rows sent again or synced later are written once.
    """
    return f"appfl.written_seq.{re.sub(r'[^A-Za-z0-9_.-]', '_', client_id)}.{source}"


def payload_rows(
    client_id: str, payload: Dict[str, Any], after_seq: int = 0
) -> List[Tuple[str, int, Any]]:
    """
    The rows of a `ClientMetricsLogger.pending_rows` payload with `seq > after_seq`,
    as `(seq tag, seq, Metric)` with the metric named `<client_id>_<key>`.
    """
    from mlflow.entities import Metric

    keys = payload["keys"]
    columns = [payload[c] for c in ("seq", "k", "step", "value", "ts")]
    if len({len(c) for c in columns}) != 1:
        raise ValueError("columns of different lengths")
    tag = seq_tag(client_id, str(payload.get("source", "")))
    return [
        (
            tag,
            int(seq),
            Metric(f"{client_id}_{keys[k]}", float(value), int(ts), int(step)),
        )
        for seq, k, step, value, ts in zip(*columns)
        if seq > after_seq
    ]


def log_rows(client, run_id: str, rows: List[Tuple[str, int, Any]]) -> None:
    """
    Write at most `_MAX_METRICS_PER_BATCH` rows from `payload_rows` and advance
    the seq tag of each outbox they come from.
    """
    from mlflow.entities import RunTag

    written: Dict[str, int] = {}
    for tag, seq, _ in rows:
        written[tag] = max(written.get(tag, 0), seq)
    tags = [RunTag(tag, str(seq)) for tag, seq in written.items()]
    client.log_batch(
        run_id,
        metrics=[metric for _, _, metric in rows],
        tags=tags[:_MAX_TAGS_PER_BATCH],
    )
    for i in range(_MAX_TAGS_PER_BATCH, len(tags), _MAX_TAGS_PER_BATCH):
        client.log_batch(run_id, tags=tags[i : i + _MAX_TAGS_PER_BATCH])


def _mlflow_client(tracking_uri: Optional[str]):
    from mlflow.tracking import MlflowClient

    if tracking_uri and tracking_uri.startswith("sqlite:///"):
        # SQLite does not create the directory of the database file
        db_dir = os.path.dirname(tracking_uri[len("sqlite:///") :])
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
    return MlflowClient(tracking_uri=tracking_uri)


def _create_run(client, experiment_name: str, run_name: Optional[str]) -> str:
    """Create a run in `experiment_name` (created if missing) and return its id."""
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is not None:
        experiment_id = experiment.experiment_id
    else:
        try:
            experiment_id = client.create_experiment(experiment_name)
        except Exception:
            # Another process sharing the store may have just created it
            experiment = client.get_experiment_by_name(experiment_name)
            if experiment is None:
                raise
            experiment_id = experiment.experiment_id
    tags = {"mlflow.runName": run_name} if run_name else None
    return client.create_run(experiment_id, tags=tags).info.run_id


def _atomic_write(path: str, text: str):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        f.write(text)
    os.replace(tmp_path, path)


def _flatten(params: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    flat = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}/"))
        else:
            flat[name] = value
    return flat
