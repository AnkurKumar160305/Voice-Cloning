import React, { useState, useEffect } from 'react';
import {
  GitCompare,
  Trophy,
  Zap,
  ShieldCheck,
  Cpu,
  BarChart,
  ArrowRight,
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart as RechartsBarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
} from 'recharts';
import { api } from '../services/api';

export const ModelComparison: React.FC = () => {
  const [comparison, setComparison] = useState<any[]>([]);

  useEffect(() => {
    loadComparison();
  }, []);

  const loadComparison = async () => {
    try {
      const data = await api.getModelComparison();
      setComparison(data);
    } catch (e) {
      console.error(e);
    }
  };

  const chartData = comparison.map((item) => ({
    name: item.name.split(':')[0],
    accuracy: Number(((item.accuracy || 0) * 100).toFixed(1)),
    f1: Number(((item.f1_score || 0) * 100).toFixed(1)),
    eer: Number(((item.eer || 0) * 100).toFixed(1)),
    latency: item.latency_ms || 10,
  }));

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="p-6 rounded-2xl bg-[#111726]/80 border border-slate-800/80 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <span className="text-xs font-mono uppercase text-cyan-400 tracking-wider flex items-center gap-2">
            <GitCompare className="w-3.5 h-3.5" /> MULTI-MODEL BENCHMARK BENCH
          </span>
          <h2 className="text-xl font-bold text-white mt-1">Architecture Comparison & Research Analysis</h2>
          <p className="text-xs text-slate-400 mt-1 max-w-xl">
            Empirical benchmark comparing Model A (Baseline CNN+MFCC), Model B (CNN+BiLSTM+Attention - Proposed Primary),
            and Model C (Fine-Tuned Wav2Vec2) on identical isolated test sets.
          </p>
        </div>
      </div>

      {/* Comparison Table */}
      <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="text-[11px] font-mono text-slate-400 border-b border-slate-800">
            <tr>
              <th className="pb-3">ARCHITECTURE</th>
              <th className="pb-3">INPUT FEATURE</th>
              <th className="pb-3">ACCURACY</th>
              <th className="pb-3">F1-SCORE</th>
              <th className="pb-3">EER (LOWER IS BETTER)</th>
              <th className="pb-3">LATENCY</th>
              <th className="pb-3">STATUS</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60 font-mono">
            {comparison.map((m) => {
              const isProposed = m.model_id.includes('model_b');
              return (
                <tr key={m.model_id} className={isProposed ? 'bg-cyan-500/5' : ''}>
                  <td className="py-3.5 font-bold text-white flex items-center gap-2">
                    {isProposed && <Trophy className="w-4 h-4 text-amber-400 shrink-0" />}
                    <span>{m.name}</span>
                  </td>
                  <td className="py-3.5 text-slate-300">
                    {m.model_id.includes('model_a')
                      ? '3-Channel MFCC'
                      : m.model_id.includes('model_b')
                      ? 'Mel Spec + BiLSTM'
                      : 'Raw Waveform (16kHz)'}
                  </td>
                  <td className="py-3.5 font-bold text-emerald-400">{((m.accuracy || 0) * 100).toFixed(1)}%</td>
                  <td className="py-3.5 text-cyan-400 font-bold">{(m.f1_score || 0).toFixed(4)}</td>
                  <td className="py-3.5 text-purple-400 font-bold">{((m.eer || 0) * 100).toFixed(2)}%</td>
                  <td className="py-3.5 text-amber-400">{m.latency_ms || 10} ms</td>
                  <td className="py-3.5">
                    {isProposed ? (
                      <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-cyan-500/20 text-cyan-300 border border-cyan-500/40">
                        PROPOSED PRIMARY
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded text-[10px] bg-slate-800 text-slate-400">
                        BASELINE / ABLATION
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Comparative Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Performance Bar Chart */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-1">Accuracy & EER Benchmark</h3>
          <p className="text-xs text-slate-400 mb-4">Higher Accuracy and lower Equal Error Rate indicates superior detection.</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <RechartsBarChart data={chartData}>
                <XAxis dataKey="name" stroke="#475569" fontSize={11} />
                <YAxis stroke="#475569" fontSize={11} domain={[0, 100]} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0a0d14', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                />
                <Legend />
                <Bar dataKey="accuracy" fill="#00f0ff" name="Accuracy (%)" radius={[4, 4, 0, 0]} />
                <Bar dataKey="eer" fill="#ef4444" name="EER (%)" radius={[4, 4, 0, 0]} />
              </RechartsBarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Latency Comparison */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-1">Inference Latency Comparison</h3>
          <p className="text-xs text-slate-400 mb-4">Model inference processing time per 500ms audio window.</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <RechartsBarChart data={chartData}>
                <XAxis dataKey="name" stroke="#475569" fontSize={11} />
                <YAxis stroke="#475569" fontSize={11} unit=" ms" />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0a0d14', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                />
                <Bar dataKey="latency" fill="#f59e0b" name="Latency (ms)" radius={[4, 4, 0, 0]} />
              </RechartsBarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
