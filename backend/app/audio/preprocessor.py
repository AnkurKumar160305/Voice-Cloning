"""Production-Grade Audio Preprocessing Pipeline.
Guarantees identical mathematical preprocessing across training, evaluation, and live inference.
Handles loading, mono conversion, 16kHz resampling, silence removal, normalization, padding, and segmentation.
"""

import io
import numpy as np
import librosa
import soundfile as sf
from typing import Tuple, List, Optional, Union
from app.config import settings
from app.core.logging import logger


class AudioPreprocessor:
    """Preprocesses raw audio waveforms for deepfake and voice cloning detection."""

    def __init__(
        self,
        sample_rate: int = settings.SAMPLE_RATE,
        target_duration: float = settings.AUDIO_DURATION_SECONDS,
        target_num_samples: int = settings.TARGET_NUM_SAMPLES,
        silence_top_db: float = settings.SILENCE_DB_THRESHOLD,
    ):
        self.sample_rate = sample_rate
        self.target_duration = target_duration
        self.target_num_samples = target_num_samples
        self.silence_top_db = silence_top_db

    def load_audio(
        self,
        source: Union[str, bytes, io.BytesIO, np.ndarray],
        sr: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """Loads audio from file path, memory bytes, or raw array and ensures 1D float32."""
        sr = sr or self.sample_rate

        if isinstance(source, np.ndarray):
            y = source.astype(np.float32)
            # Ensure mono
            if y.ndim > 1:
                y = np.mean(y, axis=0) if y.shape[0] < y.shape[1] else np.mean(y, axis=1)
            return y, sr

        if isinstance(source, bytes):
            source = io.BytesIO(source)

        try:
            # First try soundfile for fast decoding
            y, file_sr = sf.read(source, dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            if file_sr != sr:
                y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
            return y, sr
        except Exception:
            # Fall back to librosa
            if isinstance(source, io.BytesIO):
                source.seek(0)
            y, _ = librosa.load(source, sr=sr, mono=True, dtype=np.float32)
            return y, sr

    def normalize_amplitude(self, y: np.ndarray, target_db: float = -20.0) -> np.ndarray:
        """Peak and RMS normalization to prevent volume-based bias in classification."""
        if len(y) == 0:
            return y
        max_abs = np.max(np.abs(y))
        if max_abs > 1e-6:
            # Scale to [-1.0, 1.0] peak
            y = y / max_abs
            # Target RMS adjustment
            rms = np.sqrt(np.mean(y**2) + 1e-9)
            target_rms = 10.0 ** (target_db / 20.0)
            gain = target_rms / (rms + 1e-9)
            y = np.clip(y * gain, -1.0, 1.0)
        return y.astype(np.float32)

    def trim_silence(self, y: np.ndarray) -> np.ndarray:
        """Trims leading and trailing silence below top_db threshold."""
        if len(y) == 0:
            return y
        try:
            trimmed, _ = librosa.effects.trim(y, top_db=self.silence_top_db)
            if len(trimmed) > 0:
                return trimmed
        except Exception as e:
            logger.debug(f"Silence trimming bypassed: {e}")
        return y

    def pad_or_truncate(self, y: np.ndarray, target_len: Optional[int] = None) -> np.ndarray:
        """Pads with reflection or zero, or truncates to exact sample count."""
        target_len = target_len or self.target_num_samples
        current_len = len(y)

        if current_len == target_len:
            return y
        elif current_len > target_len:
            # Centered truncation
            start = (current_len - target_len) // 2
            return y[start : start + target_len]
        else:
            # Reflection or repeat padding
            pad_len = target_len - current_len
            if current_len > 0:
                repeats = (target_len // current_len) + 1
                tiled = np.tile(y, repeats)[:target_len]
                return tiled
            return np.zeros(target_len, dtype=np.float32)

    def segment_audio(
        self,
        y: np.ndarray,
        window_size: Optional[int] = None,
        hop_size: Optional[int] = None,
    ) -> List[np.ndarray]:
        """Segments longer recordings into overlapping fixed-duration evaluation chunks."""
        window_size = window_size or self.target_num_samples
        hop_size = hop_size or (window_size // 2)

        if len(y) <= window_size:
            return [self.pad_or_truncate(y, window_size)]

        segments = []
        for start in range(0, len(y) - window_size + 1, hop_size):
            segments.append(y[start : start + window_size])

        # Tail segment if remainder exists
        if (len(y) - window_size) % hop_size != 0:
            segments.append(self.pad_or_truncate(y[-window_size:], window_size))

        return segments

    def process_pipeline(
        self,
        source: Union[str, bytes, io.BytesIO, np.ndarray],
        apply_trim: bool = True,
        apply_norm: bool = True,
        apply_pad_trunc: bool = True,
    ) -> np.ndarray:
        """Executes the standard end-to-end preprocessing pipeline."""
        y, _ = self.load_audio(source)
        if apply_trim:
            y = self.trim_silence(y)
        if apply_norm:
            y = self.normalize_amplitude(y)
        if apply_pad_trunc:
            y = self.pad_or_truncate(y)
        return y


default_preprocessor = AudioPreprocessor()
