"""Training script for VOICEGUARD AI MelSpectrogramCNN on ASVspoof 2019 LA.
Saves best checkpoint (models/best_model.pth), calibrates threshold on dev set,
and outputs training history & dark-themed accuracy/loss plots to artifacts/.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.config import (
    ARTIFACTS_DIR,
    CHECKPOINT_PATH,
    RANDOM_SEED,
    TRAINING_ACCURACY_PATH,
    TRAINING_HISTORY_PATH,
    TRAINING_LOSS_PATH,
)
from src.dataset import (
    ASVspoofDataset,
    AudioRecord,
    analyze_and_plot_distribution,
    compute_class_weights,
    load_dataset_splits,
    verify_no_speaker_leakage,
)
from src.model import MelSpectrogramCNN
from src.preprocessing import preprocess_for_inference


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(
    model: MelSpectrogramCNN,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * labels.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


@torch.no_grad()
def calibrate_threshold_on_dev(
    model: MelSpectrogramCNN,
    dev_records: List[AudioRecord],
    device: torch.device,
) -> Tuple[float, float]:
    """Find the probability threshold on dev recordings that maximizes Spoof F1-score."""
    model.eval()
    y_true: List[int] = []
    y_prob_spoof: List[float] = []

    for rec in dev_records:
        _, _, mel_windows = preprocess_for_inference(rec.file_path)
        batch = torch.from_numpy(np.stack(mel_windows, axis=0)).to(device)
        probs = model.predict_proba(batch).mean(dim=0).cpu().numpy()
        y_true.append(rec.label)
        y_prob_spoof.append(float(probs[1]))

    y_true_arr = np.array(y_true)
    y_prob_arr = np.array(y_prob_spoof)

    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.80, 61):
        preds = (y_prob_arr >= thresh).astype(int)
        score = float(f1_score(y_true_arr, preds, pos_label=1, zero_division=0))
        if score > best_f1 or (
            score == best_f1 and abs(float(thresh) - 0.50) < abs(best_thresh - 0.50)
        ):
            best_f1 = score
            best_thresh = float(thresh)

    return round(best_thresh, 4), round(best_f1, 4)


def plot_training_curves(history: Dict[str, List[float]]) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # Accuracy plot
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy", color="#38bdf8")
    ax.plot(epochs, history["dev_acc"], marker="s", label="Dev Accuracy", color="#a855f7")
    ax.set_xlabel("Epoch", color="#e2e8f0")
    ax.set_ylabel("Accuracy", color="#e2e8f0")
    ax.set_title("Training & Validation Accuracy", color="#f8fafc")
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    fig.savefig(TRAINING_ACCURACY_PATH, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Loss plot
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#38bdf8")
    ax.plot(epochs, history["dev_loss"], marker="s", label="Dev Loss", color="#f97316")
    ax.set_xlabel("Epoch", color="#e2e8f0")
    ax.set_ylabel("Cross-Entropy Loss", color="#e2e8f0")
    ax.set_title("Training & Validation Loss", color="#f8fafc")
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    fig.savefig(TRAINING_LOSS_PATH, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train VOICEGUARD AI CNN on ASVspoof 2019 LA.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-train", type=int, default=None, help="Optional cap for quick runs")
    parser.add_argument("--max-dev", type=int, default=None, help="Optional cap for quick runs")
    args = parser.parse_args()

    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[VOICEGUARD] Using device: {device}")

    train_records, dev_records, eval_records, dataset_name = load_dataset_splits()
    print(f"[VOICEGUARD] Loaded dataset: {dataset_name}")

    verify_no_speaker_leakage(train_records, dev_records, eval_records)
    print("[VOICEGUARD] Verified zero speaker leakage across train/dev/eval.")

    dist = analyze_and_plot_distribution(
        {"train": train_records, "dev": dev_records, "eval": eval_records}
    )
    print(f"[VOICEGUARD] Dataset summary: {json.dumps(dist)}")

    if args.max_train:
        train_records = train_records[: args.max_train]
    if args.max_dev:
        dev_records = dev_records[: args.max_dev]

    class_weights = compute_class_weights(train_records).to(device)
    print(f"[VOICEGUARD] Class weights [bonafide, spoof]: {class_weights.tolist()}")

    train_loader = DataLoader(
        ASVspoofDataset(train_records, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    dev_loader = DataLoader(
        ASVspoofDataset(dev_records), batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = MelSpectrogramCNN().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "dev_loss": [],
        "dev_acc": [],
    }

    best_dev_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, optimizer, device)
        dev_loss, dev_acc = _run_epoch(model, dev_loader, criterion, None, device)
        scheduler.step(dev_loss)

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["dev_loss"].append(round(dev_loss, 5))
        history["dev_acc"].append(round(dev_acc, 5))

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Dev Loss: {dev_loss:.4f}, Acc: {dev_acc:.4f}"
        )

        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "dev_loss": dev_loss,
                    "dev_acc": dev_acc,
                    "threshold": 0.50,
                    "trained_on": dataset_name,
                },
                CHECKPOINT_PATH,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"[VOICEGUARD] Early stopping triggered at epoch {epoch}.")
                break

    # Reload best weights and calibrate threshold on dev set
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    best_threshold, dev_f1 = calibrate_threshold_on_dev(model, dev_records, device)
    ckpt["threshold"] = best_threshold
    ckpt["dev_f1"] = dev_f1
    torch.save(ckpt, CHECKPOINT_PATH)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_training_curves(history)

    print(
        f"[VOICEGUARD] Training complete. Best epoch: {best_epoch}, "
        f"calibrated dev threshold: {best_threshold} (Dev F1: {dev_f1})."
    )
    print(f"[VOICEGUARD] Saved model to {CHECKPOINT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
