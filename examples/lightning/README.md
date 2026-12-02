# [Prototype for LANL ONLY] PyTorch Lightning with APPFL

`LightningTrainer` lets an APPFL client train a PyTorch Lightning `LightningModule`. Each round of local training is one call to `pl.Trainer.fit`, so the module's `training_step`, `validation_step` and `configure_optimizers` are used as is, and the server aggregates the module's weights like any other PyTorch model.

## Installation

```bash
# Install from source only as this is not yet part of the APPFL release.
pip install -e ".[lightning,examples]" # or pip install -e ".[lightning]" if you already have the examples installed
```

The `lightning` extra installs `lightning`, and `mlflow` for optional logging. Add the `mpi` extra to run the MPI simulation.

## Files Added for Running Lightning Examples

- `examples/resources/model/lightning_cnn.py`: the MNIST CNN as a `LightningModule`. The loss, optimizer and logged metrics are defined here.
- `examples/resources/configs/mnist/server_fedavg_lightning.yaml`: FedAvg server config that selects `trainer: "LightningTrainer"` and points `model_configs` at `LightningCNN`. It works with any MNIST client config below.
- `examples/resources/configs/mnist/client_1_mlflow.yaml`, `client_2_mlflow.yaml`: the regular `client_1.yaml` / `client_2.yaml` with MLflow logging enabled. Use the regular ones to run without MLflow.

## Running with gRPC

Run each command in its own terminal, from the `examples` directory:

```bash
cd examples
python grpc/run_server.py --config ./resources/configs/mnist/server_fedavg_lightning.yaml
python grpc/run_client.py --config ./resources/configs/mnist/client_1_mlflow.yaml
python grpc/run_client.py --config ./resources/configs/mnist/client_2_mlflow.yaml
```

The server sends the trainer settings and the module source to the clients, so the client configs only describe the local data, the server address, the device and, optionally, MLflow. Every client needs `lightning` installed.

## Running as a serial or MPI simulation

```bash
cd examples
# Serial: the server and all clients in one process
python serial/run_serial.py \
  --server_config ./resources/configs/mnist/server_fedavg_lightning.yaml \
  --client_config ./resources/configs/mnist/client_1_mlflow.yaml \
  --num_clients 2
# MPI: rank 0 is the server and every other rank is a client, so -n is the number of clients + 1
mpiexec -n 3 python mpi/run_mpi.py \
  --server_config ./resources/configs/mnist/server_fedavg_lightning.yaml \
  --client_config ./resources/configs/mnist/client_1_mlflow.yaml
```

Both scripts load the one `--client_config` for every client and then set each client's id (`Client1`, `Client2`, ...) and data partition, so each client still gets its own MLflow run. Use `client_1.yaml` instead to run without MLflow.

## Training settings

These keys live under `client_configs.train_configs` in the server config that are shared across all clients, except `device`, which is set per client in the client config:

| Key | Meaning |
| --- | --- |
| `mode` | `"epoch"` (uses `num_local_epochs`) or `"step"` (uses `num_local_steps`) per round |
| `device` | `"cpu"`, `"cuda"`, `"cuda:<index>"` or `"mps"` |
| `train_batch_size`, `val_batch_size`, `train_data_shuffle`, `num_workers` | Data loader settings |
| `do_validation` | Run the module's `validation_step` at the end of each local epoch |
| `do_pre_validation` | Run the module's `validation_step` on the received global model before local training; its metrics are reported with a `pre_` prefix (e.g. `pre_val_accuracy`) |
| `log_every_n_steps` | How often metrics logged with `on_step=True` are sent to the logger (default 50, Lightning's default; 1 logs every step) |

`optim`, `optim_args` and `loss_fn` are no longer used for training (compared to the pytorch-compatible `VanillaTrainer`), since the module defines them. `loss_fn_path` and `metric_path` are only used if the server runs its own validation.

Whatever the module logs with `self.log` inside the `training_step` or `validation_step` is printed in the client log each round and sent to the server with the model.

## MLflow logging

MLflow settings are client specific, like `wandb_configs`: each client can point to its own tracking server and use its own run name. Add `mlflow_configs` at the top level of the **client** config, as in `client_1_mlflow.yaml`:

```yaml
mlflow_configs:
  enable_mlflow: True
  experiment_name: "appfl-lightning-mnist"
  tracking_uri: "./mlruns"     # or a tracking server, e.g. http://localhost:5001
  # run_name: "Client1"     # defaults to the client id
  report_to_server: True    # also send the metrics to the server, see below
```

Each client gets one MLflow run that covers all rounds. It holds the module's hyperparameters (from `save_hyperparameters()`), every metric logged with `self.log`, the `pre_*` metrics when `do_pre_validation` is on, and a `round` metric.

How often a metric is written depends on how the module logs it:

- `self.log("train_loss", loss, on_epoch=True)`: one point per epoch, the mean over the epoch.
- `self.log("train_loss", loss, on_step=True)`: the value of every `log_every_n_steps`-th step. Steps in between are not written, so set `log_every_n_steps: 1` for a point at every step.
- Both `on_step=True` and `on_epoch=True` (as in `lightning_cnn.py`): two metrics, `train_loss_step` and `train_loss_epoch`.

Steps keep counting across rounds, so each metric is one continuous curve over the whole run.

MLflow logging never stops training: if a write fails, the client logs a warning, keeps training, and retries after 30 seconds. Because a remote tracking server can stall each write while it retries, point `tracking_uri` at a store on the client's own disk (a `./mlruns` directory or `sqlite:///...`) when the network to the server is unreliable. The per-round results printed in the client log and sent to the server keep one value per metric (`train_loss`, the epoch value), whichever way it is logged.

### Collecting all clients' metrics on the server

With `report_to_server: True`, a client also sends every metric row to the server with its model updates, so one run on the server holds the curves of all clients. Add `mlflow_configs` to `server_configs` in the **server** config, as in `server_fedavg_lightning.yaml`:

```yaml
server_configs:
  mlflow_configs:
    enable_mlflow: True
    experiment_name: "appfl-lightning-mnist"
    tracking_uri: "sqlite:///./mlruns/mlflow_server.db"
    run_name: "server"
```

Every metric in the server run is prefixed with the client id, e.g. `Client1_train_loss_step` and `Client2_pre_val_accuracy`, and keeps the client's step, so the curves match the clients' own runs.

- The client's local run is written as before; sending to the server is an extra copy, not a replacement.
- Rows not yet received by the server are kept on the client's disk under `<logging_output_dirname>/mlflow_outbox/` (or `mlflow_configs.outbox_dir`), one folder per client process named `<client id>_<time>`, and go with the next model update. They are removed once the server has replied.
- Rows that never reached the server (the client lost the connection or crashed) can be added to the server run afterwards with `appfl-mlflow-sync`, see below.
- The server writes on a background thread and retries every 30 seconds if its tracking store fails, so a slow store never delays aggregation. A row sent twice is written once.
- A server without `mlflow_configs` ignores the rows. A server from an APPFL version without this feature passes them to the aggregator, which ignores them, but prints them in its log every round, so turn `report_to_server` on only with an up-to-date server.

#### Adding missed rows later

This is usually not needed: while a client stays connected, every row reaches the server with the next model update, including the last round's. Sync only when the server run is missing points that the client's local run has, e.g. after a client lost its connection to the server or crashed.

Each client process keeps its rows in its own outbox folder, `<logging_output_dirname>/mlflow_outbox/<client id>_<time>`, and prints that path in the client log when it starts. Pass that folder to `appfl-mlflow-sync`, run on a machine that can reach the server's tracking store. When the server is on another machine, there are two ways:

**Copy the outbox folder to the server** and run the tool there. This works with any store, including a SQLite file or `./mlruns` folder on the server. The folder holds three small files (`rows.jsonl`, `acked_seq`, `source`), so any copy method works; keep the folder name, since the client id is taken from it.

```bash
# on the client machine
scp -r ./output/mlflow_outbox/Client1_20261202-101500 user@server:~/appfl_sync/

# on the server machine, from the directory the server ran in
appfl-mlflow-sync ~/appfl_sync/Client1_20261202-101500 \
  --tracking-uri sqlite:///./mlruns/mlflow_server.db \
  --experiment-name appfl-lightning-mnist      # writes to the latest run named "server"
```

**Or run it on the client against the server's MLflow tracking server**, if the server logs to one (e.g. `mlflow server --host 0.0.0.0 --port 5001`, with `tracking_uri: "http://<server>:5001"` in the server config) and the client can reach that port:

```bash
appfl-mlflow-sync ./output/mlflow_outbox/Client1_20261202-101500 \
  --tracking-uri http://<server>:5001 \
  --experiment-name appfl-lightning-mnist
```

- Pass only the folders of the experiment you sync: all folders given are written to the same run. The parent `mlflow_outbox` folder is refused, since it can hold folders of several experiments.
- The metrics are named `<client id>_<metric>` like on the server, with the client id taken from the folder name (`--client-id` to override).
- The server run records how far it has written each client's outbox, so rows it already has are skipped and running the tool twice writes nothing new. Written rows are removed from the outbox the tool is given, so syncing a copy leaves the client's original folder as it was; syncing it again later is harmless.
- `--run-id` picks the run directly; `--run-name` (default `server`) picks a run in `--experiment-name`, which is created if missing. Use `--run-id` (shown in the MLflow UI) when the experiment holds several runs named `server`, since `--experiment-name` picks the latest, which may not be the experiment the folder belongs to. `--dry-run` only reports what would be written.
- The last round's rows always stay in the outbox (the client stops before handling the server's final reply), but the server already wrote them, so syncing skips them.

With the default `tracking_uri: "./mlruns"`, the runs are written to `examples/mlruns`. To view them:

```bash
cd examples
mlflow ui --backend-store-uri ./mlruns
```

To log to an MLflow tracking server instead, start one and point `tracking_uri` at it:

```bash
mlflow server --host 127.0.0.1 --port 5001 --backend-store-uri sqlite:///mlflow.db
```

```yaml
  tracking_uri: "http://localhost:5001"
```

Then open http://localhost:5001.

## Using your own LightningModule

1. Write the module with `training_step`, `configure_optimizers` and, optionally, `validation_step`. Import Lightning as `lightning.pytorch`. The trainer uses `lightning.pytorch` whenever the `lightning` package is installed, and a module built on the standalone `pytorch_lightning` package is then rejected with a clear error.
2. Make sure `forward()` works on its own, because the server calls it for optional server-side validation.
3. Point `model_configs.model_path`, `model_name` and `model_kwargs` in the server config at your module, and the client `data_configs` at your dataset.

## Current limitations

`LightningTrainer` is a prototype that covers the basic federated training loop. If you need any of the features below, let us know and we can add them together.

- One device per client. Multi-GPU (DDP) inside a client is not supported yet.
- The optimizer state is rebuilt every round, like the default `VanillaTrainer`.
- `LightningTrainer` always sends the full model weights, so it can't be used with server algorithms that need clients to send updates (`send_gradient: True`, e.g. FedAsync, FedBuff, FedCompass). Secure aggregation (`use_secure_agg`) and differential privacy (`use_dp`) are not supported yet as well. The trainer stops with an error if any of these three options is set to `True`.
