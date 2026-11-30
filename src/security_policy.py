"""Deterministic security policy engine for VOICEGUARD AI.
Maps CNN authenticity predictions to risk levels, security actions, and verification workflows.
Clearly distinguishes synthetic speech detection from speaker identity verification.
"""

from __future__ import annotations

from typing import Dict


IDENTITY_DISCLAIMER = (
    "Note: VOICEGUARD AI detects whether speech is human-generated or AI-synthesized. "
    "It does not verify the biometric identity of the claimed speaker."
)


def evaluate_security_policy(
    verdict: str,
    genuine_prob: float,
    synthetic_prob: float,
) -> Dict[str, str]:
    """Return deterministic security recommendations based on the authoritative CNN verdict."""
    if verdict == "Synthetic":
        return {
            "risk_level": "High Risk",
            "security_action": "Hold Authentication & Block Voice-Authorized Action",
            "recommended_verification": (
                "Require out-of-band Multi-Factor Authentication (MFA), such as a hardware token, "
                "push notification, or verified callback to a registered number before proceeding."
            ),
            "attack_characteristics": (
                f"High synthetic speech probability ({synthetic_prob * 100:.1f}%). "
                "Acoustic patterns may reflect neural vocoder artifacts, phase discontinuities, "
                "or unnatural spectral smoothing typical of TTS or voice-conversion cloning."
            ),
            "identity_disclaimer": IDENTITY_DISCLAIMER,
        }

    if verdict == "Uncertain":
        return {
            "risk_level": "Medium Risk (Uncertain)",
            "security_action": "Request Re-Recording & Apply Step-Up Verification",
            "recommended_verification": (
                "Ask the user to re-record a longer phrase in a quiet environment, and pair voice "
                "checks with a secondary verification factor (OTP or security challenge)."
            ),
            "attack_characteristics": (
                f"Borderline prediction probabilities (Genuine: {genuine_prob * 100:.1f}%, "
                f"Synthetic: {synthetic_prob * 100:.1f}%). Background noise, short duration, "
                "or audio compression may be obscuring acoustic cues."
            ),
            "identity_disclaimer": IDENTITY_DISCLAIMER,
        }

    return {
        "risk_level": "Low Risk",
        "security_action": "Allow Interaction & Continue Passive Monitoring",
        "recommended_verification": (
            "No synthetic spoofing indicators detected. For high-value transactions, still "
            "pair voice interaction with standard account-level authentication."
        ),
        "attack_characteristics": (
            f"Strong genuine human speech probability ({genuine_prob * 100:.1f}%). "
            "Spectral dynamics are consistent with natural human vocal tract articulation."
        ),
        "identity_disclaimer": IDENTITY_DISCLAIMER,
    }
