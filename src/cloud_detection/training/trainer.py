from pathlib import Path
import numpy as np
import torch
import pandas as pd
from tqdm.auto import tqdm
import yaml

from torch.utils.data import DataLoader
from cloud_detection.datasets.dataset import CloudSen12Dataset
from cloud_detection.utils.config import project_root, set_seed
from cloud_detection.datasets.transforms import DihedralTransform
from cloud_detection.models.fusion_unet import build_model
from cloud_detection.training.losses import CombinedCEDiceLoss
from cloud_detection.training.metrics import CLASS_NAMES, update_confusion_matrix, compute_metrics

class Trainer:
    """Trainer for CloudSen12Dataset with baseline U-Net or fusion U-Net models."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.seed = int(cfg.get("seed", 42))
        set_seed(self.seed)
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.use_amp = cfg["train"]["amp"]
        self.num_classes = int(cfg["data"].get("num_classes", 4))
        root = Path(project_root())

        exp_name = cfg.get("experiment_name", "unnamed_exp")
        out_root = Path(cfg["paths"].get("output_dir", root / "outputs"))
        if not out_root.is_absolute():
            out_root = root / out_root
        self.output_dir = out_root / f"{exp_name}_seed{self.seed}"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        with (self.output_dir / "config_resolved.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        self.train_loader, self.val_loader = self._build_dataloaders()
        self.model = build_model(cfg).to(self.device)
        self.loss_fn = CombinedCEDiceLoss(
            ce_weight=cfg["train"]["ce_weight"],
            dice_weight=cfg["train"]["dice_weight"],
            ignore_index=cfg["data"]["ignore_index"],
        )
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg["train"]["lr"])
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=cfg["train"]["lr_factor"], patience=cfg["train"]["lr_patience"]
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _load_split_dataframes(self):
        """Loads the dataset index parquet file and splits it into train and validation DataFrames based on the configuration."""
        idx_path = Path(self.cfg["paths"]["dataset_index"])
        if not idx_path.is_absolute():
            idx_path = project_root() / idx_path

        metadata_df = pd.read_parquet(idx_path)
        if self.cfg["data"]["drop_2017"]:
            metadata_df = metadata_df[metadata_df["year"] >= 2018]

        if self.cfg["embeddings"]["mode"] in ("real", "shuffled"):
            metadata_df = metadata_df[metadata_df["emb_exists"] == True]
            
        train_df = metadata_df[metadata_df["ml:split"] == "train"]
        val_df = metadata_df[metadata_df["ml:split"] == "validation"]

        max_train = self.cfg["data"].get("max_train_samples")
        max_val = self.cfg["data"].get("max_val_samples")
        if max_train is not None:
            train_df = train_df.sample(n=min(int(max_train), len(train_df)), random_state=self.seed)
        if max_val is not None:
            val_df = val_df.sample(n=min(int(max_val), len(val_df)), random_state=self.seed)

        return train_df, val_df

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        """Builds the training and validation DataLoaders based on the configuration."""
        transform = DihedralTransform() if self.cfg["data"].get("augment", True) else None
        train_df, val_df = self._load_split_dataframes()
        data_cfg = self.cfg["data"]
        emb_cfg = self.cfg.get("embeddings", {})
        train_cfg = self.cfg["train"]

        params = dict(
            patch_size=int(data_cfg.get("patch_size", 512)),
            reflectance_scale=float(data_cfg.get("reflectance_scale", 10000.0)),
            embedding_mode=emb_cfg.get("mode", "none"),
            emb_dim=int(emb_cfg.get("dim", 64)),
            include_valid_mask=bool(emb_cfg.get("include_valid_mask", True)),
            seed=self.seed,
        )

        train_dataset = CloudSen12Dataset(train_df, is_train=True, transform=transform, **params)
        val_dataset = CloudSen12Dataset(val_df, is_train=False, transform=None, **params)

        num_workers = int(train_cfg.get("num_workers", 4))
        batch_size = int(train_cfg.get("batch_size", 16))
        pin_memory = self.device.type == "cuda"

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        return train_loader, val_loader

    def _train_one_epoch(self) -> float:
        """Trains the model for one epoch and returns the average training loss."""

        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc="Train", leave=False)

        for batch in pbar:
            s2 = batch["s2"].to(self.device)
            mask = batch["mask"].to(self.device)
            emb = batch["emb"].to(self.device) if "emb" in batch else None

            self.optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(s2, emb)
                loss = self.loss_fn(logits, mask)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            pbar.set_postfix({"loss": loss.item()})

            total_loss += loss.item()

        return total_loss / max(len(self.train_loader), 1)

    @torch.no_grad()
    def _validate(self) -> tuple[float, dict, np.ndarray]:
        """Validates the model on the validation set and returns the 
        average validation loss, computed metrics, and confusion matrix."""
        self.model.eval()
        cm = np.zeros((self.num_classes, self.num_classes), dtype=int)

        pbar = tqdm(self.val_loader, desc="Validate", leave=False)
        total_loss = 0.0

        for batch in pbar:
            s2 = batch["s2"].to(self.device)
            mask = batch["mask"].to(self.device)
            emb = batch["emb"].to(self.device) if "emb" in batch else None

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(s2, emb)
                loss = self.loss_fn(logits, mask)

            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            targets = mask.cpu().numpy()

            update_confusion_matrix(cm, targets, preds)

        metrics = compute_metrics(cm)
        return total_loss / max(len(self.val_loader), 1), metrics, cm

    def fit(self) -> Path:
        """Starts the whole training."""
        epochs = int(self.cfg["train"].get("epochs", 50))
        patience = int(self.cfg["train"].get("early_stopping_patience", 10))
        best_macro_f1 = -np.inf
        best_ckpt_path = self.output_dir / "best.pth"
        stale_epochs = 0
        history = []

        for epoch in range(1, epochs + 1):
            train_loss = self._train_one_epoch()
            val_loss, metrics, _ = self._validate()

            macro_f1 = metrics["macro_f1"]
            mean_iou = metrics["mean_iou"]
            lr = self.optimizer.param_groups[0]["lr"]

            self.scheduler.step(macro_f1)

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "macro_f1": macro_f1,
                "mean_iou": mean_iou,
                "binary_cloud_f1": metrics["binary_cloud_f1"],
                "binary_cloud_iou": metrics["binary_cloud_iou"],
                "lr": lr
            }

            for cls_id, cls_name in enumerate(CLASS_NAMES):
                row[f"f1_{cls_name}"] = float(metrics["f1_per_class"][cls_id])
                row[f"iou_{cls_name}"] = float(metrics["iou_per_class"][cls_id])
            history.append(row)

            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
                f"macro_f1={macro_f1:.4f} mIoU={mean_iou:.4f} "
                f"bin_cloud_f1={metrics['binary_cloud_f1']:.4f} lr={lr:.2e}"
            )

            ckpt_payload = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_f1": max(best_macro_f1, macro_f1),
                "metrics": metrics,
                "config": self.cfg
            }

            torch.save(ckpt_payload, self.output_dir / "last.pth")

            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                stale_epochs = 0
                torch.save(ckpt_payload, best_ckpt_path)
                print(f"New checkpoint saved to {best_ckpt_path}, macro_f1: {best_macro_f1}")
            else:
                stale_epochs += 1

            pd.DataFrame(history).to_csv(self.output_dir / "training_history.csv", index=False)

            if stale_epochs >=  patience:
                print(f"Early stopping after {patience} epoch with no improvement")
                break

        print(f"Training finished. Best val macro f1: {best_macro_f1}.")
        return best_ckpt_path