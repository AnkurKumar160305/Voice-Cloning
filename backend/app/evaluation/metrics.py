"""Production Cybersecurity & Biometric Evaluation Engine.
Calculates all 16 required academic anti-spoofing classification metrics:
1. Accuracy
2. Precision
3. Recall
4. F1-score
5. Specificity
6. Sensitivity
7. Balanced Accuracy
8. Matthews Correlation Coefficient (MCC)
9. Cohen's Kappa
10. ROC-AUC
11. PR-AUC (Average Precision)
12. False Acceptance Rate (FAR)
13. False Rejection Rate (FRR)
14. Equal Error Rate (EER) with linear spline interpolation
15. Log Loss (Cross-Entropy Loss)
16. Brier Score

Positive Class (1): Synthetic / Spoof.
Negative Class (0): Bonafide / Genuine.
"""

import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from scipy.interpolate import interp1d
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    matthews_corrcoef,
    cohen_kappa_score,
    balanced_accuracy_score,
    log_loss,
    brier_score_loss,
)


def compute_eer(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    num_thresholds: int = 1000,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Computes Equal Error Rate (EER) and operating threshold using exact linear interpolation.
    
    In Voice Anti-Spoofing & Biometrics (ASVspoof standard):
    - False Acceptance Rate (FAR): Spoof samples incorrectly classified as Bonafide (Miss Rate / P_miss)
      or Bonafide classified as Spoof depending on scoring orientation.
      With score = P(Spoof):
        FRR(threshold) = P(score < threshold | Spoof)  [Spoofs missed / rejected]
        FAR(threshold) = P(score >= threshold | Bonafide) [Bonafide falsely flagged as Spoof]
    - EER is the exact point where FAR == FRR.
    """
    thresholds = np.linspace(0.0, 1.0, num_thresholds)
    
    bonafide_scores = y_scores[y_true == 0]
    spoof_scores = y_scores[y_true == 1]
    
    n_bonafide = max(1, len(bonafide_scores))
    n_spoof = max(1, len(spoof_scores))
    
    far_list = []
    frr_list = []
    
    for th in thresholds:
        # FAR: Genuine voices incorrectly flagged as synthetic (False Alarm)
        far = np.sum(bonafide_scores >= th) / n_bonafide
        # FRR: Synthetic voices incorrectly passed as genuine (Missed Detection)
        frr = np.sum(spoof_scores < th) / n_spoof
        far_list.append(far)
        frr_list.append(frr)
        
    far_arr = np.array(far_list)
    frr_arr = np.array(frr_list)
    
    # Find intersection where (FAR - FRR) crosses zero
    diff = far_arr - frr_arr
    zero_crossings = np.where(np.diff(np.sign(diff)))[0]
    
    if len(zero_crossings) > 0:
        idx = zero_crossings[0]
        # Linear interpolation
        th1, th2 = thresholds[idx], thresholds[idx + 1]
        far1, far2 = far_arr[idx], far_arr[idx + 1]
        frr1, frr2 = frr_arr[idx], frr_arr[idx + 1]
        
        # Solve for intersection: far1 + m_far * t = frr1 + m_frr * t
        d_far = far2 - far1
        d_frr = frr2 - frr1
        denom = d_far - d_frr
        
        if abs(denom) > 1e-9:
            alpha = (frr1 - far1) / denom
            optimal_threshold = float(th1 + alpha * (th2 - th1))
            eer = float(far1 + alpha * d_far)
        else:
            optimal_threshold = float(th1)
            eer = float((far1 + frr1) / 2.0)
    else:
        # Closest point fallback
        idx = np.argmin(np.abs(diff))
        optimal_threshold = float(thresholds[idx])
        eer = float((far_arr[idx] + frr_arr[idx]) / 2.0)
        
    return float(np.clip(eer, 0.0, 1.0)), float(np.clip(optimal_threshold, 0.0, 1.0)), thresholds, far_arr, frr_arr


class ComprehensiveEvaluator:
    """Calculates all 16 metrics and generates confusion matrices from actual ground truth and predictions."""

    @staticmethod
    def evaluate(
        y_true: np.ndarray,
        y_scores: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Args:
            y_true: Array of ground-truth binary labels (0 = bonafide, 1 = spoof)
            y_scores: Predicted probabilities for the positive class (1: synthetic/spoof)
            threshold: Operating decision threshold (defaults to calculated EER threshold or 0.5)
        """
        y_true = np.asarray(y_true, dtype=int)
        y_scores = np.asarray(y_scores, dtype=float)
        
        # Calculate EER and optimal threshold
        eer, eer_threshold, thresholds, far_arr, frr_arr = compute_eer(y_true, y_scores)
        operating_threshold = threshold if threshold is not None else eer_threshold
        
        # Binary predictions at operating threshold
        y_pred = (y_scores >= operating_threshold).astype(int)
        
        # Confusion Matrix: tn, fp, fn, tp
        # TN: Bonafide predicted as Bonafide
        # FP: Bonafide predicted as Spoof (False Alarm)
        # FN: Spoof predicted as Bonafide (Missed Impersonation)
        # TP: Spoof predicted as Spoof (Caught Impersonation)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        
        # 1. Accuracy
        acc = float(accuracy_score(y_true, y_pred))
        # 2. Precision
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        # 3. Recall (Sensitivity)
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        # 4. F1-score
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        # 5. Specificity (True Negative Rate)
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        # 6. Sensitivity (True Positive Rate)
        sensitivity = rec
        # 7. Balanced Accuracy
        bal_acc = float(balanced_accuracy_score(y_true, y_pred))
        # 8. Matthews Correlation Coefficient (MCC)
        mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0
        # 9. Cohen's Kappa
        kappa = float(cohen_kappa_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0
        # 10. ROC-AUC
        try:
            roc_auc = float(roc_auc_score(y_true, y_scores)) if len(np.unique(y_true)) > 1 else 0.5
        except Exception:
            roc_auc = 0.5
        # 11. PR-AUC (Average Precision)
        try:
            pr_auc = float(average_precision_score(y_true, y_scores)) if len(np.unique(y_true)) > 1 else 0.5
        except Exception:
            pr_auc = 0.5
        # 12. False Acceptance Rate at operating threshold
        far = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
        # 13. False Rejection Rate at operating threshold
        frr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
        # 14. EER (already computed)
        # 15. Log Loss
        try:
            ll = float(log_loss(y_true, np.clip(y_scores, 1e-7, 1 - 1e-7)))
        except Exception:
            ll = 0.0
        # 16. Brier Score
        brier = float(brier_score_loss(y_true, y_scores))
        
        # ROC and PR curves data for visualization
        fpr_curve, tpr_curve, _ = roc_curve(y_true, y_scores) if len(np.unique(y_true)) > 1 else ([0, 1], [0, 1], [])
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_scores) if len(np.unique(y_true)) > 1 else ([1, 0], [0, 1], [])
        
        return {
            "summary_metrics": {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "specificity": round(specificity, 4),
                "sensitivity": round(sensitivity, 4),
                "balanced_accuracy": round(bal_acc, 4),
                "mcc": round(mcc, 4),
                "cohens_kappa": round(kappa, 4),
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "far": round(far, 4),
                "frr": round(frr, 4),
                "eer": round(eer, 4),
                "log_loss": round(ll, 4),
                "brier_score": round(brier, 4),
            },
            "threshold_used": round(operating_threshold, 4),
            "eer_threshold": round(eer_threshold, 4),
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "matrix": cm.tolist(),
            },
            "sample_counts": {
                "total": len(y_true),
                "bonafide": int(np.sum(y_true == 0)),
                "spoof": int(np.sum(y_true == 1)),
            },
            "curves": {
                "roc": {
                    "fpr": [float(v) for v in fpr_curve[:: max(1, len(fpr_curve) // 50)]],
                    "tpr": [float(v) for v in tpr_curve[:: max(1, len(tpr_curve) // 50)]],
                },
                "pr": {
                    "precision": [float(v) for v in prec_curve[:: max(1, len(prec_curve) // 50)]],
                    "recall": [float(v) for v in rec_curve[:: max(1, len(rec_curve) // 50)]],
                },
                "far_frr": {
                    "thresholds": [float(v) for v in thresholds[::20]],
                    "far": [float(v) for v in far_arr[::20]],
                    "frr": [float(v) for v in frr_arr[::20]],
                },
            },
        }


evaluator = ComprehensiveEvaluator()
