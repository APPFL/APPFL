import os
import time
import logging
from argparse import Namespace
from typing import Any, Dict, Optional
from omegaconf import DictConfig
from torch.utils.data import Dataset, DataLoader
from appfl.algorithm.trainer.base_trainer import BaseTrainer
from appfl.logger.mlflow_logger import ClientMetricsLogger

try:
    import lightning.pytorch as pl
    from lightning.pytorch.loggers import Logger
except ImportError:  # standalone `pytorch_lightning` package
    import pytorch_lightning as pl
    from pytorch_lightning.loggers import Logger

logging.getLogger("lightning.pytorch").setLevel(logging.WARNING)
logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)


class _RoundMetricsLogger(Logger):
    """
    Lightning logger shared by all rounds of one client; it forwards everything to a
    `ClientMetricsLogger`. Every metric is plotted against one of two axes, which
    continue across rounds:

    - step-level metrics (logged with `on_step=True`, e.g. `train_loss_step`)
      against the global step;
    - epoch-level metrics (logged with `on_epoch=True`, e.g. `train_loss_epoch`,
      `val_loss`, plus `pre_val_*` and `round`) against the global epoch, the number
      of local epochs completed so far. In "step" mode, where a round need not
      complete an epoch, the number of rounds is used instead.

    A new `pl.Trainer` is created every round, so Lightning's step and epoch
    counters restart from zero; this logger adds the steps and epochs of all
    previous rounds.
    """

    def __init__(self, metrics_logger: ClientMetricsLogger, count_epochs: bool):
        super().__init__()
        self.metrics_logger = metrics_logger
        self.count_epochs = count_epochs
        self.step_offset = 0
        self.epoch_offset = 0
        self.pl_trainer = None  # the `pl.Trainer` of the current round

    @property
    def name(self) -> str:
        return "appfl"

    @property
    def version(self) -> int:
        return 0

    def log_hyperparams(self, params, *args, **kwargs):
        if isinstance(params, Namespace):
            params = vars(params)
        self.metrics_logger.log_params(dict(params))

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        # Lightning adds the round-local epoch to every call; the epoch axis replaces it
        metrics = {k: v for k, v in metrics.items() if k != "epoch"}
        if not metrics:
            return
        if self._at_epoch_end():
            epoch = self.epoch_offset + (
                self.pl_trainer.current_epoch + 1 if self.count_epochs else 1
            )
            self.metrics_logger.log_step(metrics, epoch)
        else:
            self.metrics_logger.log_step(metrics, (step or 0) + self.step_offset)

    def log_epoch_metrics(self, metrics: Dict[str, float]):
        """Log metrics at the current global epoch (the epochs completed so far)."""
        self.metrics_logger.log_step(metrics, self.epoch_offset)

    def end_round(self, pl_trainer: "pl.Trainer"):
        """Move both axes past the round `pl_trainer` has just trained."""
        self.step_offset += pl_trainer.global_step
        self.epoch_offset += pl_trainer.current_epoch if self.count_epochs else 1
        self.pl_trainer = None

    def _at_epoch_end(self) -> bool:
        # Lightning sends step-level and epoch-level metrics in separate calls and
        # marks the epoch-end ones by `_first_loop_iter is None` (Lightning 2.x).
        # Without that attribute, everything falls back to the step axis.
        connector = getattr(self.pl_trainer, "_logger_connector", None)
        return getattr(connector, "_first_loop_iter", False) is None

    def finalize(self, status: str):
        self.metrics_logger.end_run("FINISHED" if status == "success" else "FAILED")


class LightningTrainer(BaseTrainer):
    """
    LightningTrainer:
        Trainer for FL clients whose model is a PyTorch Lightning `LightningModule`.
        Each round of local training is one call to `pl.Trainer.fit`, so the module's
        `training_step`, `validation_step` and `configure_optimizers` are used.

        Supported `train_configs`:
        - `mode`: "epoch" (uses `num_local_epochs` for how many epochs to train) or "step" (uses `num_local_steps`)
        - `device`: "cpu", "cuda", "cuda:<index>" or "mps"
        - `train_batch_size`, `val_batch_size`, `train_data_shuffle`, `num_workers`
        - `do_validation`: run the module's `validation_step` at the end of each local epoch
        - `do_pre_validation`: run the module's `validation_step` on the received global model before local training.
        - `log_every_n_steps`: how often metrics logged with `on_step=True` are sent to the
          logger (default 50, Lightning's default); set to 1 to log every step.
        - `mlflow_configs`: optional MLflow logging, with keys `enable_mlflow`,
          `tracking_uri`, `experiment_name` and `run_name` (defaults to the client id).
          With `report_to_server: True`, the metrics are also sent to the server with
          the model updates, buffered on disk under `outbox_dir` (default
          `<logging_output_dirname>/mlflow_outbox`) until the server receives them.
    """

    def __init__(
        self,
        model: "pl.LightningModule",
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        train_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
        client_id: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_configs=train_configs,
            logger=logger,
            client_id=client_id,
        )
        assert isinstance(self.model, pl.LightningModule), (
            f"LightningTrainer requires a {pl.__name__}.LightningModule, got {type(self.model).__name__}"
        )
        self._sanity_check()

        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.train_configs.get("train_batch_size", 32),
            shuffle=self.train_configs.get("train_data_shuffle", True),
            num_workers=self.train_configs.get("num_workers", 0),
        )
        self.val_dataloader = (
            DataLoader(
                self.val_dataset,
                batch_size=self.train_configs.get("val_batch_size", 32),
                shuffle=False,
                num_workers=self.train_configs.get("num_workers", 0),
            )
            if self.val_dataset is not None
            else None
        )
        self.accelerator, self.devices = self._parse_device(
            self.train_configs.get("device", "cpu")
        )

        mlflow_configs = self.train_configs.get("mlflow_configs", {})
        self.mlflow_logger = None
        if mlflow_configs.get("enable_mlflow", False):
            run_name = mlflow_configs.get("run_name", None) or str(
                self.client_id or "appfl-client"
            )
            outbox_dir = None
            if mlflow_configs.get("report_to_server", False):
                # One outbox per process: rows left over from an earlier run must
                # not be sent to the server of a new experiment. The folder starts
                # with the client id, which `appfl-mlflow-sync` uses as the prefix.
                outbox_dir = os.path.join(
                    mlflow_configs.get(
                        "outbox_dir",
                        os.path.join(
                            self.train_configs.get(
                                "logging_output_dirname", "./output"
                            ),
                            "mlflow_outbox",
                        ),
                    ),
                    f"{self.client_id or run_name}_{time.strftime('%Y%m%d-%H%M%S')}",
                )
            self.mlflow_logger = _RoundMetricsLogger(
                ClientMetricsLogger(
                    experiment_name=mlflow_configs.get("experiment_name", "appfl"),
                    run_name=run_name,
                    tracking_uri=mlflow_configs.get("tracking_uri", None),
                    outbox_dir=outbox_dir,
                ),
                count_epochs=self.train_configs.mode == "epoch",
            )
            if outbox_dir is not None and self.logger is not None:
                self.logger.info(
                    f"MLflow metrics not yet received by the server are kept in {outbox_dir}; "
                    f"if any are missed, add them to the server run with "
                    f"`appfl-mlflow-sync {outbox_dir} --tracking-uri <server store> --experiment-name <name>`"
                )
        self.metric_names = None

    @property
    def metrics_logger(self) -> Optional[ClientMetricsLogger]:
        """The client's `ClientMetricsLogger`; `ClientAgent` sends its outbox to the server."""
        return (
            self.mlflow_logger.metrics_logger
            if self.mlflow_logger is not None
            else None
        )

    def train(self, **kwargs):
        if "round" in kwargs:
            self.round = kwargs["round"]
        start_time = time.time()
        self.val_results = {"round": self.round + 1}

        # Evaluate the received global model before local training
        if (
            self.train_configs.get("do_pre_validation", False)
            and self.val_dataloader is not None
        ):
            results = self._new_pl_trainer(logger=False).validate(
                model=self.model, dataloaders=self.val_dataloader, verbose=False
            )
            pre_val_results = {f"pre_{k}": float(v) for k, v in results[0].items()}
            self.val_results.update(pre_val_results)
            if self.mlflow_logger is not None:
                self.mlflow_logger.log_epoch_metrics(pre_val_results)

        if self.train_configs.mode == "epoch":
            budget = {"max_epochs": self.train_configs.num_local_epochs}
        else:
            budget = {"max_epochs": -1, "max_steps": self.train_configs.num_local_steps}
        trainer = self._new_pl_trainer(
            logger=self.mlflow_logger if self.mlflow_logger is not None else False,
            **budget,
        )
        if self.mlflow_logger is not None:
            self.mlflow_logger.pl_trainer = trainer
        trainer.fit(
            model=self.model,
            train_dataloaders=self.train_dataloader,
            val_dataloaders=(
                self.val_dataloader
                if self.train_configs.get("do_validation", False)
                else None
            ),
        )

        self.val_results.update(self._round_metrics(trainer.callback_metrics))
        if self.mlflow_logger is not None:
            self.mlflow_logger.end_round(trainer)
            self.mlflow_logger.log_epoch_metrics({"round": self.round + 1})

        # Log a row per round with every metric the module logged via `self.log`
        if self.metric_names is None:
            self.metric_names = sorted(k for k in self.val_results if k != "round")
            self.logger.log_title(["Round", "Time"] + self.metric_names)
        self.logger.log_content(
            [self.round, round(time.time() - start_time, 2)]
            + [self.val_results.get(k, "") for k in self.metric_names]
        )
        self.round += 1

    def get_parameters(self):
        model_state = {
            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
        }
        return (
            (model_state, self.val_results)
            if hasattr(self, "val_results")
            else model_state
        )

    def _new_pl_trainer(self, logger, **kwargs):
        return pl.Trainer(
            accelerator=self.accelerator,
            devices=self.devices,
            logger=logger,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            log_every_n_steps=self.train_configs.get("log_every_n_steps", 50),
            default_root_dir=self.train_configs.get(
                "logging_output_dirname", "./output"
            ),
            **kwargs,
        )

    @staticmethod
    def _round_metrics(callback_metrics) -> Dict[str, float]:
        """
        Turn `trainer.callback_metrics` into the per-round results sent to the server.
        A metric logged with both `on_step=True` and `on_epoch=True` appears as
        `<name>`, `<name>_step` and `<name>_epoch`; only `<name>` (the epoch value)
        is kept, so step-level logging does not change the per-round results.
        """
        metrics = {k: float(v) for k, v in callback_metrics.items()}
        for name in list(metrics):
            for suffix in ("_step", "_epoch"):
                if name.endswith(suffix) and name[: -len(suffix)] in metrics:
                    del metrics[name]
        return metrics

    def _sanity_check(self):
        assert self.train_configs.get("mode", None) in ["epoch", "step"], (
            "Training mode must be either 'epoch' or 'step'"
        )
        if self.train_configs.mode == "epoch":
            assert hasattr(self.train_configs, "num_local_epochs"), (
                "Number of local epochs must be specified"
            )
        else:
            assert hasattr(self.train_configs, "num_local_steps"), (
                "Number of local steps must be specified"
            )
        # These options change what the client sends or how it trains; fail
        # loudly instead of silently sending plain weights.
        for option in ("send_gradient", "use_secure_agg", "use_dp"):
            assert not self.train_configs.get(option, False), (
                f"{option}=True is not supported by LightningTrainer yet"
            )

    @staticmethod
    def _parse_device(device: str):
        """Map an APPFL device string to Lightning's `accelerator` and `devices`."""
        device = device.strip().lower()
        if device == "cpu":
            return "cpu", 1
        if device == "cuda":
            return "gpu", 1
        if device.startswith("cuda:"):
            return "gpu", [int(device.split(":", 1)[1])]
        if device == "mps":
            return "mps", 1
        raise ValueError(
            f"Unsupported device '{device}' for LightningTrainer, expected 'cpu', 'cuda', 'cuda:<index>' or 'mps'"
        )
