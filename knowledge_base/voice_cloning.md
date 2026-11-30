# Voice Cloning & Audio Impersonation Attacks

## Overview
Voice cloning impersonation attacks use deep generative models to synthesize speech that mimics a target victim's vocal timbre, prosody, and speaking style. Attackers exploit these synthetic recordings to bypass voice-based authentication, deceive call-center agents, or execute social engineering fraud.

## Primary Attack Techniques
1. **Text-to-Speech (TTS) Synthesis:** Converts arbitrary text into spoken audio conditioned on a target speaker embedding. Modern zero-shot TTS models can clone a voice from only a few seconds of reference audio.
2. **Voice Conversion (VC):** Transforms an attacker's live or pre-recorded speech so it sounds like the target speaker while preserving the attacker's words and timing.
3. **Neural Vocoders:** Waveform generation networks (such as WaveNet, WaveGlow, MelGAN, and HiFi-GAN) reconstruct raw audio from acoustic features. Even high-fidelity vocoders can leave subtle high-frequency phase or harmonic artifacts.

## Security Implications
Because attackers can harvest target voice samples from public videos, podcasts, or voicemails, voice-only verification without anti-spoofing countermeasures is vulnerable to replay and synthetic impersonation.
