# Deepfake Speech Detection with Mel Spectrogram CNNs

## Acoustic & Spectral Artifacts
Synthetic and cloned speech often exhibits subtle differences from natural human speech:
- **Over-smoothed spectral envelopes:** Generative models sometimes suppress natural micro-variations in vocal tract resonances (formants) and aspiration noise.
- **High-frequency anomalies:** Neural vocoders may introduce unnatural periodicity, checkerboard artifacts, or energy roll-off in upper Mel frequency bands.
- **Unnatural silence and transitions:** Abrupt energy drops between phonemes or overly uniform pitch contours can distinguish TTS/VC from spontaneous human speech.

## Mel Spectrogram CNN Architecture
VOICEGUARD AI transforms 16 kHz mono audio into 128-bin log-Mel spectrograms over 2-second windows. A 4-block 2D Convolutional Neural Network (Conv2d, BatchNorm2d, ReLU, MaxPool2d, Dropout2d) extracts local time-frequency patterns across harmonic and formant regions, followed by adaptive average pooling and fully connected layers to output calibrated probabilities for Bonafide (0) vs. Spoof (1).

## Windowing & Calibration
Short recordings are zero-padded rather than tiled so artificial repetition artifacts are not introduced. Longer recordings are segmented into overlapping 2-second windows, and window-level probabilities are averaged to produce a recording-level authenticity score.
