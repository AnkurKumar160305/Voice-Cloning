import React, { useState, useEffect } from 'react';
import {
  Activity,
  Layers,
  FileAudio,
  TrendingUp,
  Cpu,
  Info,
} from 'lucide-react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
} from 'recharts';
import { api } from '../services/api';
import { PredictionResult } from '../types';

export const AudioForensics: React.FC = () => {
  const [predictions, setPredictions] = useState<PredictionResult[]>([]);
  const [selectedPred, setSelectedPred] = useState<PredictionResult | null>(null);

  useEffect(() => {
    loadRecent();
  }, []);

  const loadRecent = async () => {
    try {
      const data = await api.getPredictions(10);
      setPredictions(data.items);
      if (data.items.length > 0) {
        setSelectedPred(data.items[0]);
      }
    } catch (e) {
      console.error(e);
    }
  };

  // Convert contours into time-series chart data
  const contourData = selectedPred?.forensic_features?.centroid_contour
    ? selectedPred.forensic_features.centroid_contour.map((val, idx) => ({
        frame: idx,
        centroid: Math.round(val),
        bandwidth: Math.round(selectedPred.forensic_features.bandwidth_contour?.[idx] || 0),
        rms: Number(((selectedPred.forensic_features.rms_contour?.[idx] || 0) * 1000).toFixed(1)),
      }))
    : [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="p-6 rounded-2xl bg-[#111726]/80 border border-slate-800/80 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <span className="text-xs font-mono uppercase text-cyan-400 tracking-wider flex items-center gap-2">
            <Activity className="w-3.5 h-3.5" /> DEEP ACOUSTIC ARTIFACT ANALYSIS
          </span>
          <h2 className="text-xl font-bold text-white mt-1">Audio Forensic Spectrogram & Contour Inspector</h2>
          <p className="text-xs text-slate-400 mt-1 max-w-xl">
            Inspects vocoder synthesis signatures: linear frequency spectral roll-off, phase discontinuity,
            unnatural harmonic tracking, and high-frequency dispersion patterns.
          </p>
        </div>
      </div>

      {/* Selector & Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Left: Recent Audios List */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-4 space-y-3">
          <span className="text-xs font-mono text-slate-400 uppercase tracking-wider block">
            RECENT SCANNED AUDIO
          </span>
          <div className="space-y-2 max-h-[500px] overflow-y-auto">
            {predictions.map((p) => (
              <button
                key={p.prediction_id}
                onClick={() => setSelectedPred(p)}
                className={`w-full p-3 rounded-lg text-left border transition-all text-xs ${
                  selectedPred?.prediction_id === p.prediction_id
                    ? 'bg-cyan-500/10 border-cyan-500/40 text-white'
                    : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:border-slate-700'
                }`}
              >
                <div className="font-bold truncate text-slate-200">{p.filename}</div>
                <div className="flex items-center justify-between mt-1 text-[11px] font-mono">
                  <span className={p.is_synthetic ? 'text-red-400 font-bold' : 'text-emerald-400 font-bold'}>
                    {p.prediction_label}
                  </span>
                  <span className="text-slate-500">{p.risk_level}</span>
                </div>
              </button>
            ))}
            {predictions.length === 0 && (
              <div className="text-xs text-slate-500 py-6 text-center">
                No analyzed files yet. Upload audio in Upload Analysis tab.
              </div>
            )}
          </div>
        </div>

        {/* Right: Forensic Contours & Detail */}
        <div className="lg:col-span-3 space-y-6">
          {selectedPred ? (
            <>
              {/* Contours Chart */}
              <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5">
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h3 className="text-sm font-semibold text-white">
                      Time-Varying Spectral Contours: {selectedPred.filename}
                    </h3>
                    <p className="text-xs text-slate-400">
                      Spectral Centroid (Hz) and Spectral Bandwidth (Hz) frame progression
                    </p>
                  </div>
                  <span className="text-xs font-mono px-2 py-0.5 rounded bg-slate-800 text-cyan-400 border border-slate-700">
                    64 Temporal Frames
                  </span>
                </div>

                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={contourData}>
                      <XAxis dataKey="frame" stroke="#475569" fontSize={11} />
                      <YAxis stroke="#475569" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0a0d14',
                          borderColor: '#334155',
                          borderRadius: '8px',
                          fontSize: '12px',
                        }}
                      />
                      <Line
                        type="monotone"
                        dataKey="centroid"
                        stroke="#00f0ff"
                        dot={false}
                        strokeWidth={2}
                        name="Centroid (Hz)"
                      />
                      <Line
                        type="monotone"
                        dataKey="bandwidth"
                        stroke="#8b5cf6"
                        dot={false}
                        strokeWidth={2}
                        name="Bandwidth (Hz)"
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Forensic Feature Breakdown Cards */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div className="p-4 rounded-xl bg-[#111726]/80 border border-slate-800">
                  <span className="text-[11px] font-mono text-slate-500">LFCC VARIANCE</span>
                  <div className="text-lg font-bold font-mono text-cyan-400 mt-1">
                    {selectedPred.forensic_features?.lfcc_variance?.toFixed(2) || '0.00'}
                  </div>
                  <span className="text-[10px] text-slate-400 mt-0.5 block">High bands vocoder check</span>
                </div>

                <div className="p-4 rounded-xl bg-[#111726]/80 border border-slate-800">
                  <span className="text-[11px] font-mono text-slate-500">SPECTRAL CENTROID</span>
                  <div className="text-lg font-bold font-mono text-white mt-1">
                    {selectedPred.forensic_features?.spectral_centroid_mean?.toFixed(1) || '0.0'} Hz
                  </div>
                  <span className="text-[10px] text-slate-400 mt-0.5 block">Energy center of mass</span>
                </div>

                <div className="p-4 rounded-xl bg-[#111726]/80 border border-slate-800">
                  <span className="text-[11px] font-mono text-slate-500">SPECTRAL BANDWIDTH</span>
                  <div className="text-lg font-bold font-mono text-white mt-1">
                    {selectedPred.forensic_features?.spectral_bandwidth_mean?.toFixed(1) || '0.0'} Hz
                  </div>
                  <span className="text-[10px] text-slate-400 mt-0.5 block">Frequency spread</span>
                </div>

                <div className="p-4 rounded-xl bg-[#111726]/80 border border-slate-800">
                  <span className="text-[11px] font-mono text-slate-500">ZERO CROSSING RATE</span>
                  <div className="text-lg font-bold font-mono text-emerald-400 mt-1">
                    {selectedPred.forensic_features?.zero_crossing_rate_mean?.toFixed(4) || '0.0000'}
                  </div>
                  <span className="text-[10px] text-slate-400 mt-0.5 block">Noisiness / Voicing ratio</span>
                </div>
              </div>

              {/* Acoustic Explanation Panel */}
              <div className="p-5 rounded-xl bg-[#111726]/80 border border-slate-800 text-xs space-y-2">
                <div className="font-bold text-white flex items-center gap-2">
                  <Info className="w-4 h-4 text-cyan-400" />
                  Forensic Deepfake Detection Mechanics
                </div>
                <p className="text-slate-300 leading-relaxed">
                  Genuine human speech is generated by non-linear physical interactions between the subglottal pressure,
                  vocal fold collisions, and resonant oral-nasal cavities. In contrast, neural vocoders (HiFi-GAN, WaveGlow,
                  Vocos, DiffWave) synthesize waveforms from discretized acoustic frames, leaving microscopic periodic
                  glitches in the high-frequency spectrum, phase cancellation artifacts, and unnatural temporal regularity
                  detected by our Linear Frequency Cepstral Coefficients (LFCC) and BiLSTM Attention layers.
                </p>
              </div>
            </>
          ) : (
            <div className="p-12 text-center text-slate-500 font-mono">
              Select an analyzed audio sample to inspect acoustic forensics.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
