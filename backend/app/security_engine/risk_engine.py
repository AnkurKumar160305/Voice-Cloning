"""Risk-Based Cybersecurity Decision Engine.
Evaluates synthetic speech probabilities, biometric matches, and acoustic anomalies
to classify threat severity and dictate automated security enforcement actions.
"""

from typing import Dict, Any, Optional
from app.config import settings
from app.core.logging import logger, log_audit_event


class RiskEngine:
    """Enforces dynamic policy thresholds and calculates comprehensive risk scores."""

    def __init__(
        self,
        th_low: float = settings.RISK_THRESHOLD_LOW,
        th_medium: float = settings.RISK_THRESHOLD_MEDIUM,
        th_high: float = settings.RISK_THRESHOLD_HIGH,
    ):
        self.th_low = th_low
        self.th_medium = th_medium
        self.th_high = th_high

    def update_thresholds(self, th_low: float, th_medium: float, th_high: float):
        """Allows runtime administrator reconfiguration of security thresholds."""
        if not (0.0 <= th_low < th_medium < th_high <= 1.0):
            raise ValueError("Thresholds must strictly satisfy: 0.0 <= low < medium < high <= 1.0")
        self.th_low = th_low
        self.th_medium = th_medium
        self.th_high = th_high
        logger.info(f"Risk thresholds updated: LOW<{th_low}, MED<{th_medium}, HIGH<{th_high}")

    def evaluate_risk(
        self,
        prob_synthetic: float,
        acoustic_features: Optional[Dict[str, Any]] = None,
        speaker_verification_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Calculates risk level, security actions, and compliance flags."""
        base_risk_score = float(prob_synthetic)
        risk_factors = []

        # Acoustic anomaly penalties
        if acoustic_features:
            lfcc_var = acoustic_features.get("lfcc_variance", 0.0)
            if lfcc_var > 450.0:
                risk_factors.append("High LFCC variance indicates vocoder spectral modulation")
            
            centroid_mean = acoustic_features.get("spectral_centroid_mean", 0.0)
            if centroid_mean > 3200.0 or centroid_mean < 800.0:
                risk_factors.append("Atypical spectral centroid frequency distribution")

        # Speaker verification penalty
        speaker_mismatch = False
        if speaker_verification_result:
            if not speaker_verification_result.get("authenticated", True):
                speaker_mismatch = True
                risk_factors.append(f"Speaker biometric mismatch for claimed identity: {speaker_verification_result.get('claimed_speaker_id')}")
                # Elevate risk if genuine voice tries to impersonate another enrolled user
                base_risk_score = max(base_risk_score, 0.70)

        # Classify Threat Level & Security Action
        if base_risk_score < self.th_low and not speaker_mismatch:
            risk_level = "LOW"
            action = "CONTINUE_MONITORING"
            description = "Audio exhibits human speech acoustic properties. Authentication permitted."
            requires_mfa = False
            hold_auth = False
            reject_auth = False
        elif base_risk_score < self.th_medium:
            risk_level = "MEDIUM"
            action = "REQUEST_MFA_VERIFICATION"
            description = "Borderline acoustic anomalies detected. Secondary verification required."
            requires_mfa = True
            hold_auth = False
            reject_auth = False
        elif base_risk_score < self.th_high:
            risk_level = "HIGH"
            action = "HOLD_AUTHENTICATION"
            description = "Significant synthetic voice indicators detected. Authentication placed on security hold."
            requires_mfa = True
            hold_auth = True
            reject_auth = False
        else:
            risk_level = "CRITICAL"
            action = "REJECT_AND_LOG_ATTACK"
            description = "Severe voice cloning impersonation detected. Authentication rejected and security incident logged."
            requires_mfa = False
            hold_auth = False
            reject_auth = True

        return {
            "risk_score": round(base_risk_score * 100.0, 1),  # 0 to 100 percentage
            "risk_level": risk_level,
            "recommended_action": action,
            "description": description,
            "requires_mfa": requires_mfa,
            "hold_authentication": hold_auth,
            "reject_authentication": reject_auth,
            "risk_factors": risk_factors,
            "active_thresholds": {
                "low": self.th_low,
                "medium": self.th_medium,
                "high": self.th_high,
            },
        }


risk_engine = RiskEngine()
