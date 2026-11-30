"""ASVspoof 2019 Logical Access (LA) dataset parser, validator, and PyTorch Dataset.
Maintains official train/dev/eval partitions, verifies zero speaker leakage,
and loads audio on-demand to avoid high RAM usage.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import DATA_DIR, DATASET_DIST_PATH
from src.preprocessing import preprocess_single_window

LABEL_MAP = {"bonafide": 0, "spoof": 1}

SPLIT_CONFIG = {
    "train": {
        "protocol": "ASVspoof2019.LA.cm.train.trn.txt",
        "audio_dir": "ASVspoof2019_LA_train/flac",
    },
    "dev": {
        "protocol": "ASVspoof2019.LA.cm.dev.trl.txt",
        "audio_dir": "ASVspoof2019_LA_dev/flac",
    },
    "eval": {
        "protocol": "ASVspoof2019.LA.cm.eval.trl.txt",
        "audio_dir": "ASVspoof2019_LA_eval/flac",
    },
}


@dataclass(frozen=True)
class AudioRecord:
    speaker_id: str
    file_id: str
    system_id: str
    label: int
    file_path: Path


def resolve_asvspoof_root(data_dir: Path = DATA_DIR) -> Path:
    """Resolve the ASVspoof 2019 LA root directory (supports nested 'LA/' folder)."""
    root = Path(data_dir)
    if (root / "ASVspoof2019_LA_cm_protocols").exists():
        return root
    if (root / "LA" / "ASVspoof2019_LA_cm_protocols").exists():
        return root / "LA"
    raise FileNotFoundError(
        f"ASVspoof 2019 LA dataset not found at '{root}'.\n"
        "Please download the official ASVspoof 2019 LA dataset and place its folders "
        "(ASVspoof2019_LA_cm_protocols, ASVspoof2019_LA_train, ASVspoof2019_LA_dev, "
        "ASVspoof2019_LA_eval) inside 'data/ASVspoof2019_LA/' or set ASVSPOOF_LA_DIR in .env."
    )


def parse_protocol(split: str, data_dir: Path = DATA_DIR) -> List[AudioRecord]:
    """Parse an official ASVspoof 2019 LA protocol file for 'train', 'dev', or 'eval'."""
    if split not in SPLIT_CONFIG:
        raise ValueError(f"Unknown split '{split}'. Expected one of {list(SPLIT_CONFIG.keys())}.")

    root = resolve_asvspoof_root(data_dir)
    cfg = SPLIT_CONFIG[split]
    protocol_path = root / "ASVspoof2019_LA_cm_protocols" / cfg["protocol"]
    audio_dir = root / cfg["audio_dir"]

    if not protocol_path.exists():
        raise FileNotFoundError(f"Protocol file not found: {protocol_path}")
    if not audio_dir.exists():
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")

    records: List[AudioRecord] = []
    missing_count = 0
    with protocol_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            speaker_id, file_id, _, system_id, key = parts[:5]
            if key not in LABEL_MAP:
                continue
            audio_path = audio_dir / f"{file_id}.flac"
            if not audio_path.exists():
                missing_count += 1
                continue
            records.append(
                AudioRecord(
                    speaker_id=speaker_id,
                    file_id=file_id,
                    system_id=system_id,
                    label=LABEL_MAP[key],
                    file_path=audio_path,
                )
            )

    if not records:
        raise RuntimeError(
            f"No valid audio files found for split '{split}' in '{audio_dir}' "
            f"(missing files skipped: {missing_count})."
        )
    return records


def verify_no_speaker_leakage(
    train_records: Sequence[AudioRecord],
    dev_records: Sequence[AudioRecord],
    eval_records: Sequence[AudioRecord],
) -> None:
    """Verify that speakers do not overlap across train, dev, and eval partitions."""
    train_spk = {r.speaker_id for r in train_records}
    dev_spk = {r.speaker_id for r in dev_records}
    eval_spk = {r.speaker_id for r in eval_records}

    overlap_td = train_spk & dev_spk
    overlap_te = train_spk & eval_spk
    overlap_de = dev_spk & eval_spk

    if overlap_td or overlap_te or overlap_de:
        raise RuntimeError(
            f"Speaker leakage detected! Overlaps — train/dev: {len(overlap_td)}, "
            f"train/eval: {len(overlap_te)}, dev/eval: {len(overlap_de)}."
        )


def compute_class_weights(records: Sequence[AudioRecord]) -> torch.Tensor:
    """Compute inverse-frequency class weights [weight_bonafide, weight_spoof]."""
    counts = Counter(r.label for r in records)
    total = len(records)
    n_0 = max(counts.get(0, 1), 1)
    n_1 = max(counts.get(1, 1), 1)
    w0 = total / (2.0 * n_0)
    w1 = total / (2.0 * n_1)
    return torch.tensor([w0, w1], dtype=torch.float32)


def analyze_and_plot_distribution(
    splits: Dict[str, Sequence[AudioRecord]],
    output_path: Path = DATASET_DIST_PATH,
) -> Dict[str, Dict[str, int]]:
    """Compute class counts per partition and save a distribution chart."""
    summary: Dict[str, Dict[str, int]] = {}
    names = list(splits.keys())
    bonafide_counts = []
    spoof_counts = []

    for name in names:
        recs = splits[name]
        c = Counter(r.label for r in recs)
        b_cnt = c.get(0, 0)
        s_cnt = c.get(1, 0)
        summary[name] = {
            "bonafide": b_cnt,
            "spoof": s_cnt,
            "total": len(recs),
            "speakers": len({r.speaker_id for r in recs}),
        }
        bonafide_counts.append(b_cnt)
        spoof_counts.append(s_cnt)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    x = np.arange(len(names))
    width = 0.35

    ax.bar(x - width / 2, bonafide_counts, width, label="Bonafide (0)", color="#10b981")
    ax.bar(x + width / 2, spoof_counts, width, label="Spoof (1)", color="#ef4444")

    ax.set_xticks(x)
    ax.set_xticklabels([n.upper() for n in names], color="#e2e8f0")
    ax.set_ylabel("Utterance Count", color="#e2e8f0")
    ax.set_title("ASVspoof 2019 LA Class Distribution", color="#f8fafc", fontsize=12)
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return summary


class ASVspoofDataset(Dataset):
    """On-demand PyTorch Dataset for ASVspoof 2019 LA Mel spectrograms."""

    def __init__(self, records: Sequence[AudioRecord]):
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        mel = preprocess_single_window(rec.file_path)
        return torch.from_numpy(mel), torch.tensor(rec.label, dtype=torch.long)
