"""Audio Data Augmentation Module.
Provides realistic cybersecurity stress augmentations: additive noise, background noise,
time stretching, pitch shifting, and codec compression artifacts.
"""

import numpy as np
import librosa
from typing import Optional


class AudioAugmenter:
    """Applies stochastic audio augmentations for robust deep learning training."""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def add_gaussian_noise(self, y: np.ndarray, snr_db_range: tuple = (10, 30)) -> np.ndarray:
        """Injects additive white Gaussian noise at a random SNR level."""
        snr_db = np.random.uniform(snr_db_range[0], snr_db_range[1])
        signal_power = np.mean(y**2) + 1e-12
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.random.normal(0, np.sqrt(noise_power), len(y))
        return (y + noise).astype(np.float32)

    def pitch_shift(self, y: np.ndarray, n_steps_range: tuple = (-2.0, 2.0)) -> np.ndarray:
        """Shifts pitch by fractional semitones."""
        steps = np.random.uniform(n_steps_range[0], n_steps_range[1])
        try:
            return librosa.effects.pitch_shift(y, sr=self.sample_rate, n_steps=steps).astype(np.float32)
        except Exception:
            return y

    def time_stretch(self, y: np.ndarray, rate_range: tuple = (0.85, 1.15)) -> np.ndarray:
        """Stretches audio playback speed without altering pitch."""
        rate = np.random.uniform(rate_range[0], rate_range[1])
        try:
            stretched = librosa.effects.time_stretch(y, rate=rate)
            # Re-pad or truncate to match original length
            if len(stretched) > len(y):
                return stretched[: len(y)].astype(np.float32)
            else:
                return np.pad(stretched, (0, len(y) - len(stretched))).astype(np.float32)
        except Exception:
            return y

    def simulate_codec_compression(self, y: np.ndarray, bit_depth: int = 8) -> np.ndarray:
        """Simulates lossy transmission / low bit-depth VoIP telephony compression."""
        # Quantization
        levels = 2 ** (bit_depth - 1)
        quantized = np.round(y * levels) / levels
        return quantized.astype(np.float32)

    def apply_random_augmentation(self, y: np.ndarray, p: float = 0.5) -> np.ndarray:
        """Applies a randomly sampled combination of augmentations during training."""
        if np.random.rand() > p:
            return y

        aug_choice = np.random.choice(["noise", "pitch", "stretch", "codec"])
        if aug_choice == "noise":
            return self.add_gaussian_noise(y)
        elif aug_choice == "pitch":
            return self.pitch_shift(y)
        elif aug_choice == "stretch":
            return self.time_stretch(y)
        elif aug_choice == "codec":
            return self.simulate_codec_compression(y)
        return y


default_augmenter = AudioAugmenter()
