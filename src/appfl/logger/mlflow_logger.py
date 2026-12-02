"""
Local-first metric logging for an FL client.

`ClientMetricsLogger` writes every metric row to two independent sinks:

- a local MLflow run (`log_step_local`), meant to live on the client's own disk
  (a `sqlite:///...` or file store), and
- optionally, an outbox on disk (`log_step_server`) holding the rows not yet
  delivered to the APPFL server, so they can travel with the model updates and
  survive a client restart.

A failure in one sink is logged as a warning and never reaches the training loop
or the other sink.
"""

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

# MLflow limits per `log_batch` call
_MAX_METRICS_PER_BATCH = 1000
_MAX_PARAMS_PER_BATCH = 100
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
        self.outbox: Optional[_MetricOutbox] = None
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
        `{"seq_end", "keys", "k", "step", "value", "ts"}` where `k[i]` indexes `keys`.
        Returns `None` when there is nothing to send or the outbox is unavailable.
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
        self.outbox = _MetricOutbox(outbox_dir)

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
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=self.tracking_uri)
            experiment = client.get_experiment_by_name(self.experiment_name)
            if experiment is not None:
                experiment_id = experiment.experiment_id
            else:
                try:
                    experiment_id = client.create_experiment(self.experiment_name)
                except Exception:
                    # Another client sharing the store may have just created it
                    experiment = client.get_experiment_by_name(self.experiment_name)
                    if experiment is None:
                        raise
                    experiment_id = experiment.experiment_id
            tags = {"mlflow.runName": self.run_name} if self.run_name else None
            self.run_id = client.create_run(experiment_id, tags=tags).info.run_id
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


class _MetricOutbox:
    """
    Metric rows not yet delivered to the server, kept in one directory:
    `rows.jsonl` (one JSON row per line) and `acked_seq` (the delivery cursor).
    Every row gets a `seq` one higher than the previous row, also across restarts.
    """

    def __init__(self, path: str):
        os.makedirs(path, exist_ok=True)
        self._rows_path = os.path.join(path, "rows.jsonl")
        self._acked_path = os.path.join(path, "acked_seq")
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
        self.last_seq = max(
            [self.acked_seq] + [row["seq"] for row in self._pending]
        )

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
            "seq_end": rows[-1]["seq"],
            "keys": keys,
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
