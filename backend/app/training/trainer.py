"""PyTorch Deep Learning Training Engine for Voice Spoofing & Cloning Detection.
Features:
- Configurable Hyperparameters (epochs, batch_size, lr, optimizer, weight_decay)
- CrossEntropyLoss with dynamic class weighting for imbalanced datasets
- Learning rate schedulers (ReduceLROnPlateau, CosineAnnealing)
- Early stopping patience monitoring
- Real-time epoch loss and accuracy history logging
- Checkpoint persistence (.pt state dictionaries)
"""

import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Callable
import pandas as pd

from app.config import settings
from app.core.logging import logger
from app.training.dataset_loader import VoiceAntiSpoofDataset
from app.models.registry import model_registry


def set_seed(seed: int = 42):
    """Sets deterministic random seeds across PyTorch, NumPy, and Python."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class DeepLearningTrainer:
    """Manages training lifecycle, metrics tracking, and checkpoint persistence."""

    def __init__(
        self,
        model_id: str,
        device: Optional[torch.device] = None,
        checkpoints_dir: str = settings.CHECKPOINTS_DIR,
    ):
        self.model_id = model_id
        self.device = device or model_registry.device
        self.checkpoints_dir = checkpoints_dir
        self.model = model_registry.models.get(model_id)
        if self.model is None:
            raise ValueError(f"Model ID '{model_id}' not found in registry.")

        self.input_type = model_registry.metadata[model_id]["input_type"]
        self.history: Dict[str, list] = {
            "epoch": [],
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": [],
        }

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        epochs: int = 15,
        batch_size: int = 16,
        learning_rate: float = 0.001,
        optimizer_name: str = "adamw",
        weight_decay: float = 1e-4,
        patience: int = 5,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Executes full training and validation loops with early stopping and checkpointing."""
        set_seed(42)
        self.model.to(self.device)
        self.model.train()

        # Build PyTorch Datasets & DataLoaders
        train_dataset = VoiceAntiSpoofDataset(train_df, input_type=self.input_type, augment=True)
        val_dataset = VoiceAntiSpoofDataset(val_df, input_type=self.input_type, augment=False)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

        # Class imbalance weighting
        class_counts = train_df["label"].value_counts().to_dict()
        n_bonafide = class_counts.get(0, 1)
        n_spoof = class_counts.get(1, 1)
        total_samples = n_bonafide + n_spoof
        weights = torch.tensor([total_samples / (2.0 * n_bonafide), total_samples / (2.0 * n_spoof)]).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=weights)

        # Optimizer selection
        if optimizer_name.lower() == "adam":
            optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        elif optimizer_name.lower() == "sgd":
            optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

        best_val_loss = float("inf")
        best_val_acc = 0.0
        patience_counter = 0
        best_checkpoint_path = os.path.join(self.checkpoints_dir, f"{self.model_id}.pt")

        start_time = time.time()
        logger.info(f"Starting training run for {self.model_id} on {self.device} ({epochs} epochs, lr={learning_rate})")

        for epoch in range(1, epochs + 1):
            # Training Phase
            self.model.train()
            total_train_loss = 0.0
            correct_train = 0
            total_train_samples = 0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_x)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs

                loss = criterion(logits, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                total_train_loss += loss.item() * len(batch_y)
                preds = torch.argmax(logits, dim=-1)
                correct_train += (preds == batch_y).sum().item()
                total_train_samples += len(batch_y)

            train_loss = total_train_loss / max(1, total_train_samples)
            train_acc = correct_train / max(1, total_train_samples)

            # Validation Phase
            self.model.eval()
            total_val_loss = 0.0
            correct_val = 0
            total_val_samples = 0

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    outputs = self.model(batch_x)
                    if isinstance(outputs, tuple):
                        logits = outputs[0]
                    else:
                        logits = outputs

                    loss = criterion(logits, batch_y)
                    total_val_loss += loss.item() * len(batch_y)
                    preds = torch.argmax(logits, dim=-1)
                    correct_val += (preds == batch_y).sum().item()
                    total_val_samples += len(batch_y)

            val_loss = total_val_loss / max(1, total_val_samples)
            val_acc = correct_val / max(1, total_val_samples)

            # Scheduler update
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]["lr"]

            # Log history
            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(round(train_loss, 4))
            self.history["train_acc"].append(round(train_acc, 4))
            self.history["val_loss"].append(round(val_loss, 4))
            self.history["val_acc"].append(round(val_acc, 4))
            self.history["lr"].append(current_lr)

            logger.info(
                f"Epoch [{epoch}/{epochs}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} (LR: {current_lr:.6f})"
            )

            epoch_stat = {
                "epoch": epoch,
                "epochs": epochs,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": current_lr,
            }
            if progress_callback:
                progress_callback(epoch_stat)

            # Checkpoint on best validation loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                patience_counter = 0
                model_registry.save_checkpoint(
                    model_id=self.model_id,
                    checkpoint_path=best_checkpoint_path,
                    metrics={"val_loss": val_loss, "val_acc": val_acc},
                    epoch=epoch,
                    optimizer_state=optimizer.state_dict(),
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping triggered at epoch {epoch}")
                    break

        training_duration = round(time.time() - start_time, 2)
        # Reload best weights
        if os.path.exists(best_checkpoint_path):
            model_registry.load_checkpoint(self.model_id, best_checkpoint_path)

        return {
            "model_id": self.model_id,
            "status": "completed",
            "epochs_trained": len(self.history["epoch"]),
            "best_val_loss": round(best_val_loss, 4),
            "best_val_acc": round(best_val_acc, 4),
            "training_duration_seconds": training_duration,
            "checkpoint_path": best_checkpoint_path,
            "history": self.history,
        }
