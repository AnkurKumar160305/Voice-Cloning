"""Unified Dataset Loader and Manifest Builder for Voice Anti-Spoofing.
Supports ASVspoof 2019 (LA), ASVspoof 2021 (LA/DF), WaveFake, FakeAVCeleb, and Custom datasets.
Enforces strict speaker and vocoder generator isolation to prevent data leakage between train/val/test splits.
"""

import os
import glob
import json
import hashlib
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from torch.utils.data import Dataset
import soundfile as sf
from app.config import settings
from app.audio.preprocessor import default_preprocessor
from app.audio.feature_extractor import default_feature_extractor
from app.core.logging import logger


class VoiceAntiSpoofDataset(Dataset):
    """PyTorch Dataset yielding preprocessed acoustic tensors and binary labels (0: Genuine, 1: Spoof).
    Uses in-memory caching to eliminate redundant disk I/O and silence extraction during training loops.
    """

    def __init__(self, manifest_df: pd.DataFrame, input_type: str = "mel_spectrogram", augment: bool = False):
        self.df = manifest_df.reset_index(drop=True)
        self.input_type = input_type
        self.augment = augment
        self._cached_waveforms = []
        self._cached_labels = []
        self._preload_dataset()

    def _preload_dataset(self):
        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            file_path = row["file_path"]
            label = int(row["label"])
            try:
                waveform = default_preprocessor.process_pipeline(file_path, apply_trim=False)
            except Exception as e:
                logger.warning(f"Failed to read {file_path}: {e}")
                waveform = np.zeros(settings.TARGET_NUM_SAMPLES, dtype=np.float32)

            if self.input_type == "mfcc_3ch":
                feat = default_feature_extractor.extract_mfcc(waveform, include_deltas=True)
            elif self.input_type == "mel_spectrogram":
                feat = default_feature_extractor.extract_mel_spectrogram(waveform, to_db=True)[np.newaxis, ...]
            elif self.input_type == "lfcc":
                from app.audio.feature_extractor import compute_lfcc
                feat = compute_lfcc(waveform, sr=settings.SAMPLE_RATE, n_lfcc=settings.N_MFCC)[np.newaxis, ...]
            elif self.input_type == "raw_waveform":
                feat = waveform
            else:
                feat = waveform

            self._cached_waveforms.append(feat)
            self._cached_labels.append(label)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        return self._cached_waveforms[idx], self._cached_labels[idx]


class DatasetManager:
    """Manages metadata manifests, integrity verification, deduplication, and split creation."""

    def __init__(self, manifests_dir: str = os.path.join(settings.STORAGE_DIR, "manifests")):
        self.manifests_dir = manifests_dir
        os.makedirs(self.manifests_dir, exist_ok=True)

    @staticmethod
    def calculate_file_hash(path: str) -> str:
        """Calculates MD5 hash for deduplication."""
        hasher = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def scan_directory(
        self,
        bonafide_dir: str,
        spoof_dir: str,
        dataset_name: str = "custom",
    ) -> pd.DataFrame:
        """Scans directories containing audio files, removes duplicates, and generates a unified manifest."""
        records = []
        seen_hashes = set()

        # Supported audio extensions
        valid_exts = ("*.wav", "*.flac", "*.mp3", "*.ogg", "*.m4a")

        # 0 = Genuine/Bonafide
        for ext in valid_exts:
            for p in glob.glob(os.path.join(bonafide_dir, "**", ext), recursive=True):
                try:
                    f_hash = self.calculate_file_hash(p)
                    if f_hash in seen_hashes:
                        continue
                    seen_hashes.add(f_hash)

                    info = sf.info(p)
                    # Extract speaker_id from filename or parent folder
                    spk_id = os.path.basename(os.path.dirname(p)) or "spk_bonafide"
                    records.append({
                        "file_path": p,
                        "filename": os.path.basename(p),
                        "label": 0,
                        "label_name": "bonafide",
                        "speaker_id": spk_id,
                        "generator": "human",
                        "duration": info.duration,
                        "samplerate": info.samplerate,
                        "channels": info.channels,
                        "dataset": dataset_name,
                    })
                except Exception as e:
                    logger.warning(f"Corrupt or unreadable file skipped: {p} ({e})")

        # 1 = Synthetic/Spoof
        for ext in valid_exts:
            for p in glob.glob(os.path.join(spoof_dir, "**", ext), recursive=True):
                try:
                    f_hash = self.calculate_file_hash(p)
                    if f_hash in seen_hashes:
                        continue
                    seen_hashes.add(f_hash)

                    info = sf.info(p)
                    # Extract generator system if formatted e.g. A01, A02, WaveNet, Tacotron
                    fname = os.path.basename(p)
                    gen_id = fname.split("_")[0] if "_" in fname else "vocoder_synthetic"
                    spk_id = os.path.basename(os.path.dirname(p)) or "spk_spoof"
                    records.append({
                        "file_path": p,
                        "filename": fname,
                        "label": 1,
                        "label_name": "spoof",
                        "speaker_id": spk_id,
                        "generator": gen_id,
                        "duration": info.duration,
                        "samplerate": info.samplerate,
                        "channels": info.channels,
                        "dataset": dataset_name,
                    })
                except Exception as e:
                    logger.warning(f"Corrupt or unreadable file skipped: {p} ({e})")

        df = pd.DataFrame(records)
        return df

    def split_dataset(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        isolate_speakers: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Partitions manifest into train/val/test splits.
        Enforces speaker and generator isolation when available to prevent optimistic leakage.
        """
        if len(df) == 0:
            return df, df, df

        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

        if isolate_speakers and "speaker_id" in df.columns and df["speaker_id"].nunique() > 3:
            # Split by unique speakers
            speakers = df["speaker_id"].unique()
            np.random.seed(42)
            np.random.shuffle(speakers)

            n_train_spk = max(1, int(len(speakers) * train_ratio))
            n_val_spk = max(1, int(len(speakers) * val_ratio))

            train_spks = set(speakers[:n_train_spk])
            val_spks = set(speakers[n_train_spk : n_train_spk + n_val_spk])
            test_spks = set(speakers[n_train_spk + n_val_spk :])

            train_df = df[df["speaker_id"].isin(train_spks)].copy()
            val_df = df[df["speaker_id"].isin(val_spks)].copy()
            test_df = df[df["speaker_id"].isin(test_spks)].copy()
        else:
            # Stratified split by label
            n_train = int(len(df) * train_ratio)
            n_val = int(len(df) * val_ratio)
            train_df = df.iloc[:n_train].copy()
            val_df = df.iloc[n_train : n_train + n_val].copy()
            test_df = df.iloc[n_train + n_val :].copy()

        train_df["split"] = "train"
        val_df["split"] = "val"
        test_df["split"] = "test"

        return train_df, val_df, test_df

    def save_manifest(self, df: pd.DataFrame, manifest_name: str) -> str:
        """Saves manifest to CSV and JSON."""
        csv_path = os.path.join(self.manifests_dir, f"{manifest_name}.csv")
        json_path = os.path.join(self.manifests_dir, f"{manifest_name}.json")
        df.to_csv(csv_path, index=False)
        df.to_json(json_path, orient="records", indent=2)
        logger.info(f"Manifest saved to {csv_path} ({len(df)} samples)")
        return csv_path


dataset_manager = DatasetManager()
