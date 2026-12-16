"""
appfl-mlflow-sync: write the metric rows that never reached the server into the
server's MLflow run.

A client with `mlflow_configs.report_to_server` keeps the rows the server has not
yet received in an outbox folder (`<logging_output_dirname>/mlflow_outbox/<client
id>_<time>`). Rows stay there when the client loses the connection, crashes, or
finishes before the server's reply to its last update. This tool writes them with
the same `<client id>_<metric>` names the server uses, skipping the rows the server
run already has, so it is safe to run more than once.

Each client process has its own outbox folder, printed in the client log. Pass
the folders of one experiment only: all of them are written to the same run.
Run it where the server's tracking store is reachable, e.g. on the server after
copying the client's outbox folder there:

    appfl-mlflow-sync ./output/mlflow_outbox/Client1_20261202-101500 \\
        --tracking-uri sqlite:///./mlruns/mlflow_server.db \\
        --experiment-name appfl-lightning-mnist

Written rows are removed from the outbox.
"""

import argparse
import os
from typing import List, Optional

from appfl.logger.mlflow_logger import (
    MetricOutbox,
    _MAX_METRICS_PER_BATCH,
    _create_run,
    _mlflow_client,
    log_rows,
    payload_rows,
    seq_tag,
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="appfl-mlflow-sync",
        description="Write the metric rows left in client outboxes into the server's MLflow run.",
    )
    parser.add_argument(
        "outboxes",
        nargs="+",
        help="outbox folders, as printed in the client log "
        "(e.g. ./output/mlflow_outbox/Client1_20261202-101500)",
    )
    parser.add_argument(
        "--tracking-uri", required=True, help="MLflow store of the server run"
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-id", help="the server run to write to")
    target.add_argument(
        "--experiment-name",
        help="write to the latest run named --run-name in this experiment, created if missing",
    )
    parser.add_argument(
        "--run-name", default="server", help="name of the server run (default: server)"
    )
    parser.add_argument(
        "--client-id",
        help="prefix of the metric names; defaults to the outbox folder name before its last '_'",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="only report what would be written"
    )
    args = parser.parse_args(argv)
    try:
        import mlflow  # noqa: F401
    except ImportError:
        print("appfl-mlflow-sync needs mlflow: pip install mlflow")
        return 1

    not_outboxes = [
        path
        for path in args.outboxes
        if not os.path.isfile(os.path.join(path, "source"))
    ]
    if not_outboxes:
        print(
            f"Not an outbox folder: {', '.join(not_outboxes)}. Pass the folder printed "
            f"in the client log, e.g. ./output/mlflow_outbox/Client1_20261202-101500"
        )
        return 1

    client = _mlflow_client(args.tracking_uri)
    run_id = args.run_id or _find_run(client, args.experiment_name, args.run_name)
    if run_id is None and not args.dry_run:
        run_id = _create_run(client, args.experiment_name, args.run_name)
        print(f"Created run '{args.run_name}' ({run_id}) in '{args.experiment_name}'")
    elif run_id is not None:
        print(f"Writing to run {run_id}")
    tags = client.get_run(run_id).data.tags if run_id is not None else {}

    for path in args.outboxes:
        outbox = MetricOutbox(path)
        payload = outbox.pending()
        if payload is None:
            print(f"{path}: nothing to sync")
            continue
        client_id = args.client_id or _client_id_from_folder(path)
        written = int(tags.get(seq_tag(client_id, outbox.source), 0))
        rows = payload_rows(client_id, payload, after_seq=written)
        print(
            f"{path}: {len(payload['seq'])} rows not acknowledged, "
            f"{len(payload['seq']) - len(rows)} already in the run, "
            f"{'would write' if args.dry_run else 'writing'} {len(rows)} as {client_id}_*"
        )
        if args.dry_run:
            continue
        for i in range(0, len(rows), _MAX_METRICS_PER_BATCH):
            log_rows(client, run_id, rows[i : i + _MAX_METRICS_PER_BATCH])
        outbox.ack(payload["seq_end"])
    return 0


def _find_run(client, experiment_name: str, run_name: str) -> Optional[str]:
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return None
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.`mlflow.runName` = '{run_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def _client_id_from_folder(path: str) -> str:
    """`Client1_20261202-101500` -> `Client1`"""
    name = os.path.basename(os.path.normpath(path))
    return name.rsplit("_", 1)[0] if "_" in name else name


if __name__ == "__main__":
    raise SystemExit(main())
