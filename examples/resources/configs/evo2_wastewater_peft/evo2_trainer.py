"""APPFL client trainer for Evo2 PEFT (LoRA/QLoRA/IA3) with an AIDRIN data gate."""

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, OrderedDict, Union

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from appfl.algorithm.trainer.base_trainer import BaseTrainer

_here = str(Path(__file__).resolve().parent)
sys.path.insert(0, os.environ.get("EVO2_PROJECT_DIR") or _here)

from aidrin_checker import AIDRIN_SKIP_KEY, check_site_data  # noqa: E402
from lora_canonical import (  # noqa: E402
    canonical_to_vortex,
    evo2_to_canonical,
    vortex_to_canonical,
)
from peft_finetune import (  # noqa: E402
    BATCH_SIZE,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_MODEL_NAME,
    GRAD_ACCUM,
    WEIGHT_DECAY,
    FastaChunkDataset,
    collate_fn,
    freeze_base,
    inject_lora,
    load_evo2_model,
    train_one_round,
)


class Evo2PEFTTrainer(BaseTrainer):
    def __init__(
        self,
        model=None,
        loss_fn=None,
        metric=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        train_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
        **kwargs,
    ):
        cfg = lambda k, d: getattr(train_configs, k, d)  # noqa: E731
        self.train_configs, self.logger = train_configs, logger
        self.round, self._last_metrics = 0, None
        self.site, self.method = train_configs.site, train_configs.method
        self.base_data = Path(train_configs.base_data)
        self.num_steps = int(cfg("num_local_steps", 100))
        self.max_files = int(cfg("max_files", 0)) or None
        self.exclude_files = list(cfg("exclude_files", []) or [])
        self.lr = float(cfg("lr", 2e-4))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_name = str(cfg("model_name", DEFAULT_MODEL_NAME))

        self._log(f"Loading Evo2 7B ({model_name}) ...")
        self.evo2_model, self.tokenizer = load_evo2_model(
            Path(train_configs.model_path), Path(train_configs.evo2_dir), model_name
        )
        self._log(f"Injecting {self.method.upper()} adapters ...")
        self.evo2_model, _ = inject_lora(self.evo2_model, method=self.method)
        freeze_base(self.evo2_model)  # inject_lora leaves the base trainable
        base = self.evo2_model.model
        self._canonical_params = {
            evo2_to_canonical(n): p
            for n, p in base.named_parameters()
            if p.requires_grad
        }
        self._num_heads = int(base.config.num_attention_heads)
        self._column_split = bool(base.config.get("column_split", True))

        self._site_ready, self._aidrin_report = True, {}
        fasta_dir = self.base_data / self.site / "fasta"
        if cfg("aidrin_csv", ""):
            new_excludes, _, self._aidrin_report = check_site_data(
                site=self.site,
                aidrin_csv=Path(cfg("aidrin_csv", "")),
                fasta_dir=fasta_dir,
                current_exclude=self.exclude_files,
                max_files=self.max_files,
                drisee_threshold=float(cfg("drisee_threshold", 20.0)),
                report_dir=self.base_data / "aidrin_results",
                logger=self.logger,
            )
            if new_excludes:
                self.exclude_files = list(set(self.exclude_files) | set(new_excludes))
            self._site_ready = self._aidrin_report.get("site_ready", True)

        self._dataset = FastaChunkDataset(
            fasta_dir,
            chunk_size=int(cfg("chunk_size", 8192)),
            max_chunks=int(cfg("max_chunks", 0)) or None,
            max_files=self.max_files,
            exclude_files=self.exclude_files or None,
        )
        self._dataloader = DataLoader(
            self._dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=4,
            pin_memory=self.device.type == "cuda",
            collate_fn=lambda b: collate_fn(b, self.tokenizer),
        )
        self._optimizer = torch.optim.AdamW(
            list(self._canonical_params.values()),
            lr=self.lr,
            weight_decay=WEIGHT_DECAY,
            betas=(0.9, 0.95),
        )
        self._scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self._optimizer,
            T_max=DEFAULT_MAX_ROUNDS * self.num_steps,
            eta_min=self.lr * 0.1,
        )
        self._log(
            f"ready, {len(self._dataset):,} training chunks"
            if self._site_ready
            else "AIDRIN: all training data contaminated, site will skip training"
        )

    def _log(self, msg):
        if self.logger:
            self.logger.info(f"[{self.site}/{self.method}] {msg}")

    def train(self, **kwargs):
        self.round += 1
        if not self._site_ready:
            self._log(f"FL round {self.round} SKIPPED (AIDRIN: data contaminated)")
            self._last_metrics = {
                "round": self.round,
                "current_local_steps": 0,
                "avg_loss": None,
                "tokens_seen": 0,
                "compute_second_per_step": 0.0,
                "aidrin_skipped": True,
            }
            return
        self._log(f"FL round {self.round} | {self.num_steps} steps")
        m = train_one_round(
            model=self.evo2_model,
            dataloader=self._dataloader,
            optimizer=self._optimizer,
            scheduler=self._scheduler,
            device=self.device,
            round_num=self.round,
            max_steps=self.num_steps,
            grad_accum=GRAD_ACCUM,
        )
        self._last_metrics = {
            "round": m["round"],
            "current_local_steps": m["steps"],
            "avg_loss": m["avg_loss"],
            "tokens_seen": m["tokens_seen"],
            "compute_second_per_step": round(m["elapsed_s"] / max(m["steps"], 1), 4),
            "aidrin_skipped": False,
        }
        self._log(f"round {self.round} done | loss={m['avg_loss']:.4f}")

    def get_parameters(self) -> "tuple[Dict[str, torch.Tensor], Dict[str, Any]]":
        """Canonical adapter weights and round metadata, or the AIDRIN skip sentinel."""
        metadata = dict(self._last_metrics or {}, site=self.site, method=self.method)
        if not self._site_ready:
            return {AIDRIN_SKIP_KEY: torch.tensor(1.0)}, metadata
        if getattr(self.train_configs, "debug_payload", False):
            return {"debug": torch.tensor([1.0])}, metadata
        heads, split = self._num_heads, self._column_split
        params = {
            k: vortex_to_canonical(k, p.detach().cpu(), heads, split).clone()
            for k, p in self._canonical_params.items()
        }
        return params, metadata

    def load_parameters(self, params: Union[Dict, OrderedDict, None]):
        """Load FedAvg-merged canonical weights; empty means keep the local init."""
        if not params:
            self._log("empty init model from server, starting from fresh adapter init")
            return
        heads, split = self._num_heads, self._column_split
        with torch.no_grad():
            for k, p in self._canonical_params.items():
                if k in params:
                    v = canonical_to_vortex(k, params[k], heads, split)
                    p.copy_(v.to(p.device))
        self._log(f"loaded merged adapter ({len(params)} tensors) from server")

    def get_sample_size(self) -> int:
        return len(self._dataset)
