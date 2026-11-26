"""Acoustic Feature Extraction Module for Voice Spoofing & Deepfake Detection.
Extracts MFCCs (with deltas), Linear Frequency Cepstral Coefficients (LFCC),
Mel Spectrograms, Spectral Centroid, Bandwidth, Zero Crossing Rate, and Chroma.
"""

import numpy as np
import librosa
from scipy.fftpack import dct
from typing import Dict, Any, Tuple
from app.config import settings


def compute_lfcc(
    y: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 512,
    num_filters: int = 40,
    n_lfcc: int = 40,
) -> np.ndarray:
    """Computes Linear Frequency Cepstral Coefficients (LFCC).
    LFCCs use linearly spaced filterbanks across the full Nyquist spectrum,
    making them exceptionally sensitive to high-frequency artifacts left by neural vocoders.
    """
    # Linear STFT power spectrum
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2
    n_bins = stft.shape[0]
    
    # Construct linearly spaced triangular filterbank
    linear_freqs = np.linspace(0, sr / 2, num_filters + 2)
    fft_freqs = np.linspace(0, sr / 2, n_bins)
    
    filterbank = np.zeros((num_filters, n_bins))
    for i in range(num_filters):
        f_m_minus = linear_freqs[i]
        f_m = linear_freqs[i + 1]
        f_m_plus = linear_freqs[i + 2]
        
        # Rising slope
        up_idx = np.logical_and(fft_freqs >= f_m_minus, fft_freqs <= f_m)
        filterbank[i, up_idx] = (fft_freqs[up_idx] - f_m_minus) / (f_m - f_m_minus + 1e-9)
        # Falling slope
        down_idx = np.logical_and(fft_freqs > f_m, fft_freqs <= f_m_plus)
        filterbank[i, down_idx] = (f_m_plus - fft_freqs[down_idx]) / (f_m_plus - f_m + 1e-9)
        
    # Apply filterbank and log compression
    filtered_energy = np.dot(filterbank, stft)
    log_energy = np.log(np.maximum(filtered_energy, 1e-10))
    
    # Discrete Cosine Transform (Type II, Ortho)
    lfcc = dct(log_energy, type=2, axis=0, norm="ortho")[:n_lfcc, :]
    return lfcc.astype(np.float32)


class FeatureExtractor:
    """Comprehensive acoustic feature extractor for forensic analysis and neural inputs."""

    def __init__(
        self,
        sr: int = settings.SAMPLE_RATE,
        n_mfcc: int = settings.N_MFCC,
        n_fft: int = settings.N_FFT,
        hop_length: int = settings.HOP_LENGTH,
        n_mels: int = settings.N_MELS,
    ):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

    def extract_mfcc(self, y: np.ndarray, include_deltas: bool = True) -> np.ndarray:
        """Extracts MFCCs (e.g. 40 coeffs) optionally stacked with delta and delta-delta."""
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=self.sr,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        if include_deltas:
            delta = librosa.feature.delta(mfcc)
            delta2 = librosa.feature.delta(mfcc, order=2)
            # Stack into shape (3, n_mfcc, time)
            return np.stack([mfcc, delta, delta2], axis=0).astype(np.float32)
        return mfcc[np.newaxis, ...].astype(np.float32)

    def extract_mel_spectrogram(self, y: np.ndarray, to_db: bool = True) -> np.ndarray:
        """Extracts log-mel spectrogram (n_mels, time)."""
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        if to_db:
            mel = librosa.power_to_db(mel, ref=np.max)
        return mel.astype(np.float32)

    def extract_forensic_features(self, y: np.ndarray) -> Dict[str, Any]:
        """Calculates scalar statistics and acoustic indicators for the forensic dashboard."""
        # Spectral Centroid
        centroid = librosa.feature.spectral_centroid(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)[0]
        # Spectral Bandwidth
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)[0]
        # Spectral Rolloff
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)[0]
        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=self.hop_length)[0]
        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length)
        # LFCC
        lfcc = compute_lfcc(y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, n_lfcc=13)
        # Amplitude stats
        rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]

        return {
            "spectral_centroid_mean": float(np.mean(centroid)),
            "spectral_centroid_std": float(np.std(centroid)),
            "spectral_bandwidth_mean": float(np.mean(bandwidth)),
            "spectral_rolloff_mean": float(np.mean(rolloff)),
            "zero_crossing_rate_mean": float(np.mean(zcr)),
            "rms_energy_mean": float(np.mean(rms)),
            "chroma_energy_mean": float(np.mean(chroma)),
            "lfcc_variance": float(np.var(lfcc)),
            "duration_seconds": float(len(y) / self.sr),
            "peak_amplitude": float(np.max(np.abs(y))),
            # Downsampled summaries for visual rendering
            "centroid_contour": [float(v) for v in centroid[:: max(1, len(centroid) // 64)]],
            "bandwidth_contour": [float(v) for v in bandwidth[:: max(1, len(bandwidth) // 64)]],
            "rms_contour": [float(v) for v in rms[:: max(1, len(rms) // 64)]],
        }

    def prepare_model_inputs(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """Prepares standard tensor inputs for Model A, Model B, and Model C."""
        # Model A: 3-channel MFCC (Static, Delta, Delta2)
        mfcc_3ch = self.extract_mfcc(y, include_deltas=True)
        # Model B: Mel spectrogram + LFCC fusion or Mel Spec (1, n_mels, time)
        mel_spec = self.extract_mel_spectrogram(y, to_db=True)[np.newaxis, ...]
        lfcc = compute_lfcc(y, sr=self.sr, n_lfcc=self.n_mfcc)[np.newaxis, ...]
        
        return {
            "raw_waveform": y.astype(np.float32),
            "mfcc_3ch": mfcc_3ch,        # (3, 40, T)
            "mel_spectrogram": mel_spec, # (1, 80, T)
            "lfcc": lfcc,                # (1, 40, T)
        }


default_feature_extractor = FeatureExtractor()
