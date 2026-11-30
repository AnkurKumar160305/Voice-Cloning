"""Audio validation, preprocessing, segmentation, and Mel spectrogram extraction.
Used identically across training, evaluation, and real-time/upload inference.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import BinaryIO, List, Tuple, Union

import librosa
import numpy as np
import soundfile as sf

# Ensure ffmpeg from imageio-ffmpeg is discoverable for MP3 decoding
_FFMPEG_EXE = None
try:
    import imageio_ffmpeg
    _FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass

from src.config import (
    HOP_LENGTH,
    MIN_AUDIO_SECONDS,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    SILENCE_RMS_THRESHOLD,
    SUPPORTED_EXTENSIONS,
    WINDOW_HOP_SAMPLES,
    WINDOW_SAMPLES,
)

AudioSource = Union[str, Path, bytes, BinaryIO]


class AudioValidationError(ValueError):
    """Raised when an audio input is unsupported, corrupted, too short, or silent."""


def validate_extension(filename_or_path: Union[str, Path]) -> str:
    """Ensure the audio file has an allowed extension (.wav or .flac)."""
    ext = Path(str(filename_or_path)).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise AudioValidationError(
            f"Unsupported audio format '{ext or 'unknown'}'. Supported formats: {supported}."
        )
    return ext


def _convert_mp3_to_wav_bytes(raw_bytes: bytes) -> bytes:
    """Convert MP3 bytes to WAV bytes using the bundled ffmpeg from imageio-ffmpeg."""
    import subprocess
    if not _FFMPEG_EXE:
        raise AudioValidationError(
            "MP3 decoding requires ffmpeg. Install it with: pip install imageio-ffmpeg"
        )
    try:
        result = subprocess.run(
            [_FFMPEG_EXE, "-i", "pipe:0", "-f", "wav", "-acodec", "pcm_f32le", "pipe:1"],
            input=raw_bytes,
            capture_output=True,
            timeout=30,
        )
        if result.returncode != 0:
            raise AudioValidationError(f"ffmpeg MP3 decode failed: {result.stderr[:200]}")
        return result.stdout
    except subprocess.TimeoutExpired:
        raise AudioValidationError("MP3 decoding timed out.")


def _read_raw_audio(source: AudioSource, filename: str | None = None) -> Tuple[np.ndarray, int]:
    """Read waveform and sample rate from a path, bytes, or file-like object."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise AudioValidationError(f"Audio file not found: {path}")
        validate_extension(path)
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            return np.asarray(data, dtype=np.float32), int(sr)
        except Exception:
            try:
                data, sr = librosa.load(str(path), sr=None, mono=False)
                return np.asarray(data, dtype=np.float32), int(sr)
            except Exception as exc:
                raise AudioValidationError(f"Failed to decode audio file '{path.name}': {exc}") from exc

    if filename:
        validate_extension(filename)

    if isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raw_bytes = source.read()

    if not raw_bytes:
        raise AudioValidationError("Audio input is empty.")

    # Convert MP3 to WAV in-memory via ffmpeg before decoding
    ext = Path(filename).suffix.lower() if filename else ""
    if ext == ".mp3":
        raw_bytes = _convert_mp3_to_wav_bytes(raw_bytes)

    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32), int(sr)
    except Exception:
        try:
            data, sr = librosa.load(io.BytesIO(raw_bytes), sr=None, mono=False)
            return np.asarray(data, dtype=np.float32), int(sr)
        except Exception as exc:
            raise AudioValidationError(f"Failed to decode audio stream: {exc}") from exc


def load_and_clean_audio(source: AudioSource, filename: str | None = None) -> Tuple[np.ndarray, int]:
    """Load, validate, convert to mono, resample to 16 kHz, trim silence, and normalize."""
    y, sr = _read_raw_audio(source, filename=filename)

    if y.size == 0:
        raise AudioValidationError("Audio contains zero samples.")

    if not np.all(np.isfinite(y)):
        raise AudioValidationError("Audio contains NaN or Inf values.")

    # Convert multi-channel audio to mono
    if y.ndim == 2:
        # soundfile returns (samples, channels); librosa may return (channels, samples)
        if y.shape[0] <= 8 and y.shape[1] > y.shape[0]:
            y = np.mean(y, axis=0)
        else:
            y = np.mean(y, axis=1)
    elif y.ndim > 2:
        raise AudioValidationError(f"Unexpected audio array shape: {y.shape}")

    y = y.astype(np.float32, copy=False)

    if sr <= 0:
        raise AudioValidationError(f"Invalid sample rate: {sr}")

    # Check raw duration before resampling/trimming
    raw_duration = len(y) / float(sr)
    if raw_duration < MIN_AUDIO_SECONDS:
        raise AudioValidationError(
            f"Audio is too short ({raw_duration:.2f}s). Minimum required duration is {MIN_AUDIO_SECONDS:.2f}s."
        )

    # Resample to target 16 kHz
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)

    # Check energy before trimming
    rms_raw = float(np.sqrt(np.mean(np.square(y))))
    if rms_raw < SILENCE_RMS_THRESHOLD:
        raise AudioValidationError(
            "Audio appears to be silent or has insufficient signal energy."
        )

    # Trim leading and trailing silence
    y_trimmed, _ = librosa.effects.trim(y, top_db=30)
    if len(y_trimmed) < int(MIN_AUDIO_SECONDS * SAMPLE_RATE):
        raise AudioValidationError(
            "Audio contains too little non-silent speech after silence trimming."
        )

    rms_trimmed = float(np.sqrt(np.mean(np.square(y_trimmed))))
    if rms_trimmed < SILENCE_RMS_THRESHOLD:
        raise AudioValidationError("Trimmed audio segment is silent.")

    # Peak amplitude normalization
    peak = float(np.max(np.abs(y_trimmed)))
    if peak > 0.0:
        y_trimmed = (y_trimmed / peak).astype(np.float32)

    return y_trimmed, SAMPLE_RATE


def pad_or_truncate_zero(y: np.ndarray, target_length: int = WINDOW_SAMPLES) -> np.ndarray:
    """Zero-pad short audio to target_length or truncate longer audio.
    Never tiles or repeats audio samples.
    """
    if len(y) < target_length:
        pad_width = target_length - len(y)
        return np.pad(y, (0, pad_width), mode="constant", constant_values=0.0).astype(np.float32)
    if len(y) > target_length:
        return y[:target_length].astype(np.float32)
    return y.astype(np.float32)


def segment_audio(
    y: np.ndarray,
    window_samples: int = WINDOW_SAMPLES,
    hop_samples: int = WINDOW_HOP_SAMPLES,
) -> List[np.ndarray]:
    """Segment audio into fixed-length windows.
    Short audio is zero-padded to a single window; long audio is split into overlapping windows.
    """
    if len(y) <= window_samples:
        return [pad_or_truncate_zero(y, window_samples)]

    windows: List[np.ndarray] = []
    start = 0
    while start + window_samples <= len(y):
        windows.append(y[start : start + window_samples].astype(np.float32))
        start += hop_samples

    # Cover trailing speech if the last full window didn't reach the end
    if (len(y) - window_samples) % hop_samples != 0:
        windows.append(y[-window_samples:].astype(np.float32))

    return windows


def extract_mel_spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Compute standardized log-Mel spectrogram of shape (N_MELS, T)."""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mean = float(np.mean(mel_db))
    std = float(np.std(mel_db))
    mel_norm = (mel_db - mean) / (std + 1e-6)
    return mel_norm.astype(np.float32)


def preprocess_single_window(source: AudioSource, filename: str | None = None) -> np.ndarray:
    """Preprocess audio into a single (1, N_MELS, T) tensor-ready numpy array (for training)."""
    y, sr = load_and_clean_audio(source, filename=filename)
    y_win = pad_or_truncate_zero(y, WINDOW_SAMPLES)
    mel = extract_mel_spectrogram(y_win, sr=sr)
    return mel[np.newaxis, :, :]


def preprocess_for_inference(
    source: AudioSource, filename: str | None = None
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Preprocess audio into overlapping Mel spectrogram windows for evaluation/inference.

    Returns:
        waveform: cleaned 1D mono waveform at 16 kHz
        full_mel: Mel spectrogram of the full cleaned waveform (for visualization)
        mel_windows: list of (1, N_MELS, T) arrays for each 2-second window
    """
    y, sr = load_and_clean_audio(source, filename=filename)
    full_mel = extract_mel_spectrogram(y, sr=sr)
    segments = segment_audio(y, WINDOW_SAMPLES, WINDOW_HOP_SAMPLES)
    mel_windows = [extract_mel_spectrogram(seg, sr=sr)[np.newaxis, :, :] for seg in segments]
    return y, full_mel, mel_windows
