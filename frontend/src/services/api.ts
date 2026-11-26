import { DashboardStats, AttackIncident, SecurityAlert, ModelInfo, EvaluationMetrics, PredictionResult } from '../types';

const API_BASE = '/api';

export const api = {
  // Dashboard & Metrics
  async getDashboardStats(): Promise<DashboardStats> {
    const res = await fetch(`${API_BASE}/dashboard/stats`);
    if (!res.ok) throw new Error('Failed to load dashboard metrics');
    return res.json();
  },

  // Audio Analysis
  async analyzeAudio(file: File, modelId?: string, claimedSpeakerId?: string): Promise<PredictionResult> {
    const formData = new FormData();
    formData.append('file', file);
    if (modelId) formData.append('model_id', modelId);
    if (claimedSpeakerId) formData.append('claimed_speaker_id', claimedSpeakerId);

    const res = await fetch(`${API_BASE}/audio/analyze`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Analysis failed' }));
      throw new Error(err.detail || 'Audio analysis failed');
    }
    return res.json();
  },

  async getPredictions(limit = 50): Promise<{ total: number; items: PredictionResult[] }> {
    const res = await fetch(`${API_BASE}/audio/predictions?limit=${limit}`);
    if (!res.ok) throw new Error('Failed to load predictions');
    return res.json();
  },

  async getPredictionDetail(id: string): Promise<PredictionResult> {
    const res = await fetch(`${API_BASE}/audio/predictions/${id}`);
    if (!res.ok) throw new Error('Failed to load prediction details');
    return res.json();
  },

  // Models
  async getModels(): Promise<{ active_model: string; models: ModelInfo[] }> {
    const res = await fetch(`${API_BASE}/models`);
    if (!res.ok) throw new Error('Failed to load models');
    return res.json();
  },

  async setActiveModel(modelId: string): Promise<void> {
    const res = await fetch(`${API_BASE}/models/active?model_id=${modelId}`, { method: 'POST' });
    if (!res.ok) throw new Error('Failed to set active model');
  },

  async getModelMetrics(modelId?: string): Promise<EvaluationMetrics> {
    const url = modelId ? `${API_BASE}/models/metrics?model_id=${modelId}` : `${API_BASE}/models/metrics`;
    const res = await fetch(url);
    if (!res.ok) throw new Error('Failed to load evaluation metrics');
    return res.json();
  },

  async getModelComparison(): Promise<any[]> {
    const res = await fetch(`${API_BASE}/models/comparison`);
    if (!res.ok) throw new Error('Failed to load model comparison');
    return res.json();
  },

  async startTraining(modelId: string, epochs: number, lr: number): Promise<any> {
    const res = await fetch(`${API_BASE}/models/train`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_id: modelId, epochs, learning_rate: lr }),
    });
    if (!res.ok) throw new Error('Failed to start training');
    return res.json();
  },

  // Security & Attacks
  async getAttacks(limit = 50, severity?: string): Promise<AttackIncident[]> {
    const url = severity ? `${API_BASE}/attacks?limit=${limit}&severity=${severity}` : `${API_BASE}/attacks?limit=${limit}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error('Failed to load attacks');
    return res.json();
  },

  async getAttackDetail(id: string): Promise<AttackIncident> {
    const res = await fetch(`${API_BASE}/attacks/${id}`);
    if (!res.ok) throw new Error('Failed to load attack incident');
    return res.json();
  },

  async updateIncidentStatus(id: string, status: string, notes?: string): Promise<void> {
    const res = await fetch(`${API_BASE}/attacks/${id}/status`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status, notes }),
    });
    if (!res.ok) throw new Error('Failed to update incident');
  },

  async getAlerts(): Promise<SecurityAlert[]> {
    const res = await fetch(`${API_BASE}/alerts`);
    if (!res.ok) throw new Error('Failed to load alerts');
    return res.json();
  },

  async acknowledgeAlert(alertId: string): Promise<void> {
    await fetch(`${API_BASE}/alerts/${alertId}/ack`, { method: 'POST' });
  },

  async getAuditLogs(limit = 100): Promise<any[]> {
    const res = await fetch(`${API_BASE}/security/audit-logs?limit=${limit}`);
    if (!res.ok) throw new Error('Failed to load audit logs');
    return res.json();
  },

  async updateThresholds(low: number, medium: number, high: number): Promise<void> {
    const res = await fetch(`${API_BASE}/security/thresholds`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ low, medium, high }),
    });
    if (!res.ok) throw new Error('Failed to update thresholds');
  },

  async enrollSpeaker(speakerId: string): Promise<any> {
    const res = await fetch(`${API_BASE}/security/speaker-enroll`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speaker_id: speakerId }),
    });
    if (!res.ok) throw new Error('Failed to enroll speaker profile');
    return res.json();
  },
};
