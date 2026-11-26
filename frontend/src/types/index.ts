export type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';

export interface DashboardStats {
  overview: {
    total_analyzed: number;
    genuine_count: number;
    synthetic_count: number;
    synthetic_rate_pct: number;
    attacks_logged: number;
    active_alerts_count: number;
  };
  risk_distribution: Record<RiskLevel, number>;
  recent_attacks: AttackIncident[];
  active_alerts: SecurityAlert[];
  active_model: {
    model_id: string;
    model_name: string;
    accuracy: number;
    eer: number;
    f1_score: number;
  };
}

export interface AttackIncident {
  incident_id: string;
  timestamp: string;
  severity: RiskLevel;
  risk_score: number;
  action_taken: string;
  model_id: string;
  prob_synthetic: number;
  confidence: number;
  claimed_identity: string;
  client_ip: string;
  audio_filename: string;
  risk_factors: string[];
  forensic_summary?: {
    spectral_centroid?: number;
    bandwidth?: number;
    lfcc_variance?: number;
    duration?: number;
  };
  status: 'OPEN' | 'UNDER_REVIEW' | 'MITIGATED' | 'FALSE_POSITIVE';
  resolution_notes?: string;
}

export interface SecurityAlert {
  alert_id: string;
  incident_id: string;
  timestamp: string;
  severity: RiskLevel;
  title: string;
  message: string;
  acknowledged: boolean;
}

export interface ModelInfo {
  model_id: string;
  name: string;
  architecture: string;
  input_type: string;
  description: string;
  is_active: boolean;
  checkpoint_exists: boolean;
  checkpoint_size_mb: number;
  device: string;
}

export interface EvaluationMetrics {
  summary_metrics: {
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    specificity: number;
    sensitivity: number;
    balanced_accuracy: number;
    mcc: number;
    cohens_kappa: number;
    roc_auc: number;
    pr_auc: number;
    far: number;
    frr: number;
    eer: number;
    log_loss: number;
    brier_score: number;
  };
  threshold_used: number;
  eer_threshold: number;
  confusion_matrix: {
    true_negative: number;
    false_positive: number;
    false_negative: number;
    true_positive: number;
    matrix: number[][];
  };
  sample_counts: {
    total: number;
    bonafide: number;
    spoof: number;
  };
  curves: {
    roc: { fpr: number[]; tpr: number[] };
    pr: { precision: number[]; recall: number[] };
    far_frr: { thresholds: number[]; far: number[]; frr: number[] };
  };
  report_files?: {
    confusion_matrix_png?: string;
    roc_curve_png?: string;
    far_frr_png?: string;
  };
  average_latency_ms?: number;
}

export interface PredictionResult {
  prediction_id: string;
  filename: string;
  prediction_label: 'GENUINE' | 'SYNTHETIC';
  is_synthetic: boolean;
  prob_synthetic: number;
  prob_genuine: number;
  confidence: number;
  model_id: string;
  model_name: string;
  risk_level: RiskLevel;
  risk_score: number;
  recommended_action: string;
  risk_evaluation: {
    risk_score: number;
    risk_level: RiskLevel;
    recommended_action: string;
    description: string;
    requires_mfa: boolean;
    hold_authentication: boolean;
    reject_authentication: boolean;
    risk_factors: string[];
  };
  forensic_features: {
    spectral_centroid_mean: number;
    spectral_bandwidth_mean: number;
    spectral_rolloff_mean: number;
    zero_crossing_rate_mean: number;
    rms_energy_mean: number;
    chroma_energy_mean: number;
    lfcc_variance: number;
    duration_seconds: number;
    peak_amplitude: number;
    centroid_contour: number[];
    bandwidth_contour: number[];
    rms_contour: number[];
  };
  speaker_verification?: {
    claimed_speaker_id: string;
    similarity_score: number;
    threshold: number;
    biometric_match: boolean;
    is_synthetic: boolean;
    authenticated: boolean;
    security_status: string;
    audit_message: string;
  };
  latency_ms: {
    inference_ms: number;
    total_pipeline_ms: number;
  };
}
