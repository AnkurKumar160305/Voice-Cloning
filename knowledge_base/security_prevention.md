# Security Prevention & Impersonation Response Policy

## Anti-Spoofing vs. Speaker Identity Verification
Synthetic speech detection determines **whether** an audio sample is genuine human speech or AI-generated. It does **not** verify **who** is speaking. A genuine human voice could still belong to an unauthorized human caller, so anti-spoofing must be paired with identity verification.

## Risk-Based Response Actions
1. **High Risk (Synthetic / Cloned Voice Detected):**
   - Immediately hold voice-based authentication and block sensitive transactions.
   - Trigger out-of-band Multi-Factor Authentication (MFA), such as a hardware token, mobile push approval, or verified callback.
   - Log the incident for fraud investigation.
2. **Medium Risk (Uncertain / Borderline Prediction):**
   - Request a fresh voice recording in a quiet environment to eliminate noise or compression ambiguity.
   - Require step-up verification (e.g., one-time passcode or knowledge-based challenge).
3. **Low Risk (Genuine Human Speech Detected):**
   - Allow normal interaction and continue passive monitoring.
   - Maintain standard account-level authentication for privileged operations.
