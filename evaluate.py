"""Evaluation script for VOICEGUARD AI on the untouched ASVspoof 2019 LA eval partition.
Performs recording-level evaluation (averaging overlapping window probabilities),
applies the dev-calibrated threshold, and saves JSON metrics, report, and confusion matrix.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    ARTIFACTS_DIR,
    CHECKPOINT_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    EVALUATION_METRICS_PATH,
)
from src.dataset import load_dataset_splits
from src.model import load_model_checkpoint
from src.preprocessing import preprocess_for_inference


def save_confusion_matrix_plot(cm: np.ndarray, output_path=CONFUSION_MATRIX_PATH) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1")

    classes = ["Bonafide (0)", "Spoof (1)"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, color="#e2e8f0")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes, color="#e2e8f0")
    ax.set_xlabel("Predicted Label", color="#e2e8f0")
    ax.set_ylabel("True Label", color="#e2e8f0")
    ax.set_title("Evaluation Confusion Matrix", color="#f8fafc", fontsize=12)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


@torch.no_grad()
def evaluate_records(
    model,
    records,
    threshold: float,
    device: torch.device,
    dataset_name: str = "Held-Out Eval Set",
) -> dict:
    """Evaluate recording-level predictions using overlapping window probability averaging."""
    y_true: List[int] = []
    y_pred: List[int] = []

    for idx, rec in enumerate(records, start=1):
        _, _, mel_windows = preprocess_for_inference(rec.file_path)
        batch = torch.from_numpy(np.stack(mel_windows, axis=0)).to(device)
        avg_probs = model.predict_proba(batch).mean(dim=0).cpu().numpy()
        spoof_prob = float(avg_probs[1])
        pred_label = 1 if spoof_prob >= threshold else 0

        y_true.append(rec.label)
        y_pred.append(pred_label)

        if idx % 1000 == 0:
            print(f"[VOICEGUARD] Evaluated {idx}/{len(records)} recordings...")

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_score = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Bonafide (Genuine)", "Spoof (Synthetic)"],
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec_score, 4),
        "f1_score": round(f1, 4),
        "threshold": threshold,
        "num_samples": len(y_true),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "dataset": dataset_name,
        "note": (
            f"These metrics reflect overall performance on the held-out {dataset_name} "
            "evaluation partition, not the accuracy of an individual uploaded recording."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate VOICEGUARD AI CNN on ASVspoof 2019 LA eval.")
    parser.add_argument("--max-eval", type=int, default=None, help="Optional cap for quick runs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        model, metadata = load_model_checkpoint(CHECKPOINT_PATH, device=device)
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}")
        return 1

    _, _, eval_records, dataset_name = load_dataset_splits()
    if args.max_eval:
        eval_records = eval_records[: args.max_eval]

    threshold = float(metadata.get("threshold", 0.5))
    print(f"[VOICEGUARD] Evaluating {len(eval_records)} recordings ({dataset_name}) with threshold={threshold}...")

    results = evaluate_records(
        model, eval_records, threshold=threshold, device=device, dataset_name=dataset_name
    )
    cm = np.array(results["confusion_matrix"])
    report_text = results.pop("classification_report")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    CLASSIFICATION_REPORT_PATH.write_text(report_text, encoding="utf-8")
    save_confusion_matrix_plot(cm, CONFUSION_MATRIX_PATH)

    print("\n=== Evaluation Results ===")
    print(f"Accuracy : {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall   : {results['recall']:.4f}")
    print(f"F1-Score : {results['f1_score']:.4f}")
    print("\n" + report_text)
    print(f"[VOICEGUARD] Saved metrics to {EVALUATION_METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
