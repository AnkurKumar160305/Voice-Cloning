import React, { useState, useEffect } from 'react';
import {
  Settings as SettingsIcon,
  Save,
  CheckCircle2,
  Sliders,
  Shield,
  UserPlus,
  Database,
  Lock,
  ExternalLink,
} from 'lucide-react';
import { api } from '../services/api';
import { ModelInfo } from '../types';

export const Settings: React.FC = () => {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [activeModel, setActiveModel] = useState('model_b_cnn_bilstm_attn');
  const [lowTh, setLowTh] = useState(0.35);
  const [medTh, setMedTh] = useState(0.60);
  const [highTh, setHighTh] = useState(0.85);
  const [retentionDays, setRetentionDays] = useState(90);
  const [requireConsent, setRequireConsent] = useState(true);
  const [newSpeakerId, setNewSpeakerId] = useState('');
  const [enrollMsg, setEnrollMsg] = useState<string | null>(null);
  const [saveMsg, setSaveMsg] = useState<string | null>(null);

  useEffect(() => {
    loadSettings();
  }, []);

  const loadSettings = async () => {
    try {
      const data = await api.getModels();
      setModels(data.models);
      setActiveModel(data.active_model);
    } catch (e) {
      console.error(e);
    }
  };

  const handleModelChange = async (e: React.ChangeEvent<HTMLSelectElement>) => {
    const val = e.target.value;
    setActiveModel(val);
    try {
      await api.setActiveModel(val);
      setSaveMsg(`Active model successfully updated to ${val}`);
      setTimeout(() => setSaveMsg(null), 3000);
    } catch (err: any) {
      setSaveMsg(`Failed to update active model: ${err.message}`);
    }
  };

  const handleSaveThresholds = async () => {
    try {
      await api.updateThresholds(lowTh, medTh, highTh);
      setSaveMsg('Security risk thresholds updated successfully.');
      setTimeout(() => setSaveMsg(null), 3000);
    } catch (err: any) {
      setSaveMsg(`Error updating thresholds: ${err.message}`);
    }
  };

  const handleEnrollSpeaker = async () => {
    if (!newSpeakerId.trim()) return;
    try {
      await api.enrollSpeaker(newSpeakerId.trim());
      setEnrollMsg(`Speaker profile '${newSpeakerId}' successfully enrolled in biometric registry.`);
      setNewSpeakerId('');
      setTimeout(() => setEnrollMsg(null), 4000);
    } catch (err: any) {
      setEnrollMsg(`Enrollment failed: ${err.message}`);
    }
  };

  return (
    <div className="space-y-6 max-w-4xl">
      {/* Header */}
      <div className="p-6 rounded-2xl bg-[#111726]/80 border border-slate-800/80">
        <span className="text-xs font-mono uppercase text-cyan-400 tracking-wider flex items-center gap-2">
          <SettingsIcon className="w-3.5 h-3.5" /> SYSTEM CONFIGURATION & SECURITY POLICIES
        </span>
        <h2 className="text-xl font-bold text-white mt-1">Platform Settings & Threshold Management</h2>
        <p className="text-xs text-slate-400 mt-1">
          Configure real-time detection thresholds, active neural backbone, biometrics enrollment, and data governance policies.
        </p>
      </div>

      {saveMsg && (
        <div className="p-3.5 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 text-xs font-mono flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{saveMsg}</span>
        </div>
      )}

      {/* Model Selection Card */}
      <div className="p-5 rounded-xl bg-[#111726]/80 border border-slate-800 space-y-4">
        <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 flex items-center gap-2">
          <Lock className="w-4 h-4 text-cyan-400" /> Active Detection Backbone
        </h3>
        <div>
          <label className="text-xs font-mono text-slate-400 block mb-1.5">PRIMARY PRODUCTION MODEL</label>
          <select
            value={activeModel}
            onChange={handleModelChange}
            className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
          >
            {models.map((m) => (
              <option key={m.model_id} value={m.model_id}>
                {m.name} ({m.architecture})
              </option>
            ))}
          </select>
          <span className="text-[11px] text-slate-500 mt-1 block">
            This model powers all live WebSocket microphone streams and upload inferences.
          </span>
        </div>
      </div>

      {/* Risk Threshold Sliders */}
      <div className="p-5 rounded-xl bg-[#111726]/80 border border-slate-800 space-y-5">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 flex items-center gap-2">
            <Sliders className="w-4 h-4 text-cyan-400" /> Dynamic Risk Boundary Thresholds
          </h3>
          <button
            onClick={handleSaveThresholds}
            className="px-3.5 py-1.5 rounded-lg bg-cyan-400 hover:bg-cyan-300 text-black text-xs font-bold flex items-center gap-1.5 transition-colors"
          >
            <Save className="w-3.5 h-3.5" /> Save Thresholds
          </button>
        </div>

        {/* Low to Med */}
        <div className="space-y-1.5">
          <div className="flex justify-between text-xs font-mono">
            <span className="text-emerald-400">LOW RISK BOUNDARY (Continue Monitoring)</span>
            <span className="text-white font-bold">&lt; {(lowTh * 100).toFixed(0)}%</span>
          </div>
          <input
            type="range"
            min="0.10"
            max="0.50"
            step="0.05"
            value={lowTh}
            onChange={(e) => setLowTh(Number(e.target.value))}
            className="w-full accent-cyan-400"
          />
        </div>

        {/* Med to High */}
        <div className="space-y-1.5">
          <div className="flex justify-between text-xs font-mono">
            <span className="text-amber-400">MEDIUM RISK BOUNDARY (Request MFA Step-Up)</span>
            <span className="text-white font-bold">{(lowTh * 100).toFixed(0)}% - {(medTh * 100).toFixed(0)}%</span>
          </div>
          <input
            type="range"
            min="0.40"
            max="0.75"
            step="0.05"
            value={medTh}
            onChange={(e) => setMedTh(Number(e.target.value))}
            className="w-full accent-amber-400"
          />
        </div>

        {/* High to Critical */}
        <div className="space-y-1.5">
          <div className="flex justify-between text-xs font-mono">
            <span className="text-red-400">CRITICAL THREAT BOUNDARY (Immediate Rejection)</span>
            <span className="text-white font-bold">&gt; {(highTh * 100).toFixed(0)}%</span>
          </div>
          <input
            type="range"
            min="0.70"
            max="0.95"
            step="0.05"
            value={highTh}
            onChange={(e) => setHighTh(Number(e.target.value))}
            className="w-full accent-red-400"
          />
        </div>
      </div>

      {/* Speaker Biometric Enrollment Console */}
      <div className="p-5 rounded-xl bg-[#111726]/80 border border-slate-800 space-y-4">
        <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 flex items-center gap-2">
          <UserPlus className="w-4 h-4 text-purple-400" /> Speaker Biometric Enrollment (Stage 2)
        </h3>
        <p className="text-xs text-slate-400">
          Enrolls genuine voice identity baselines. Even if audio is verified as genuine speech, it must match
          the enrolled speaker template to pass biometric authentication.
        </p>

        <div className="flex gap-3">
          <input
            type="text"
            placeholder="New Speaker ID (e.g. director_jane_doe)"
            value={newSpeakerId}
            onChange={(e) => setNewSpeakerId(e.target.value)}
            className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
          />
          <button
            onClick={handleEnrollSpeaker}
            className="px-4 py-2 rounded-lg bg-purple-600 hover:bg-purple-500 text-white text-xs font-bold transition-colors shrink-0"
          >
            Enroll Voice Profile
          </button>
        </div>

        {enrollMsg && (
          <div className="p-3 rounded-lg bg-purple-500/10 border border-purple-500/30 text-xs font-mono text-purple-300">
            {enrollMsg}
          </div>
        )}

        <div className="pt-2 text-[11px] font-mono text-slate-500">
          Enrolled default reference profiles: <span className="text-slate-300">executive_ceo_01, user_vip</span>
        </div>
      </div>

      {/* Data Governance & Privacy */}
      <div className="p-5 rounded-xl bg-[#111726]/80 border border-slate-800 space-y-4">
        <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 flex items-center gap-2">
          <Database className="w-4 h-4 text-emerald-400" /> Data Governance & Audio Privacy
        </h3>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs font-mono">
          <div className="p-3.5 rounded-lg bg-slate-900 border border-slate-800 flex items-center justify-between">
            <div>
              <div className="text-white font-bold">Data Retention Period</div>
              <div className="text-[10px] text-slate-500">Auto-purge raw audio archives</div>
            </div>
            <span className="text-cyan-400 font-bold">{retentionDays} Days</span>
          </div>

          <div className="p-3.5 rounded-lg bg-slate-900 border border-slate-800 flex items-center justify-between">
            <div>
              <div className="text-white font-bold">Explicit Consent Gate</div>
              <div className="text-[10px] text-slate-500">Mandate biometric consent</div>
            </div>
            <span className="text-emerald-400 font-bold">ENFORCED</span>
          </div>
        </div>
      </div>
    </div>
  );
};
