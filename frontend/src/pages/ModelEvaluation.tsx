import React, { useState, useEffect } from 'react';
import {
  BarChart3,
  Layers,
  CheckCircle2,
  AlertTriangle,
  ArrowDownUp,
  FileText,
  Activity,
  Maximize2,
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
import { EvaluationMetrics } from '../types';

export const ModelEvaluation: React.FC = () => {
  const [selectedModel, setSelectedModel] = useState('model_b_cnn_bilstm_attn');
  const [metricsData, setMetricsData] = useState<EvaluationMetrics | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadMetrics();
  }, [selectedModel]);

  const loadMetrics = async () => {
    setLoading(true);
    try {
      const data = await api.getModelMetrics(selectedModel);
      setMetricsData(data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const sm = metricsData?.summary_metrics;
  const cm = metricsData?.confusion_matrix;

  // Prepare ROC curve data
  const rocData = metricsData?.curves?.roc?.fpr
    ? metricsData.curves.roc.fpr.map((fprVal, idx) => ({
        fpr: Number(fprVal.toFixed(3)),
        tpr: Number((metricsData.curves.roc.tpr[idx] || 0).toFixed(3)),
        baseline: Number(fprVal.toFixed(3)),
      }))
    : [];

  // Prepare FAR vs FRR data
  const farFrrData = metricsData?.curves?.far_frr?.thresholds
    ? metricsData.curves.far_frr.thresholds.map((th, idx) => ({
        threshold: Number(th.toFixed(3)),
        far: Number(((metricsData.curves.far_frr.far[idx] || 0) * 100).toFixed(2)),
        frr: Number(((metricsData.curves.far_frr.frr[idx] || 0) * 100).toFixed(2)),
      }))
    : [];

  return (
    <div className="space-y-6">
      {/* Top Header */}
      <div className="p-6 rounded-2xl bg-[#111726]/80 border border-slate-800/80 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <span className="text-xs font-mono uppercase text-cyan-400 tracking-wider flex items-center gap-2">
            <BarChart3 className="w-3.5 h-3.5" /> ACADEMIC PERFORMANCE BENCHMARKS
          </span>
          <h2 className="text-xl font-bold text-white mt-1">16-Metric Academic Classification Evaluation</h2>
          <p className="text-xs text-slate-400 mt-1 max-w-xl">
            Strict biometric evaluation on an untouched test set. Calculated using actual neural predictions,
            spline-interpolated Equal Error Rate (EER), and confusion matrices with Spoof as positive class.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <label className="text-xs font-mono text-slate-400">SELECT MODEL:</label>
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
          >
            <option value="model_b_cnn_bilstm_attn">Model B: CNN + BiLSTM + Attention (Primary)</option>
            <option value="model_a_cnn_mfcc">Model A: Baseline CNN + MFCC</option>
            <option value="model_c_wav2vec2">Model C: Wav2Vec2 / Audio Transformer</option>
          </select>
        </div>
      </div>

      {/* The 16 Classification Metrics Grid */}
      <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 space-y-4">
        <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300">
          COMPREHENSIVE 16-METRIC CLASSIFICATION REPORT
        </h3>

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 text-xs font-mono">
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">1. ACCURACY</div>
            <div className="text-base font-bold text-white mt-1">{((sm?.accuracy ?? 0) * 100).toFixed(1)}%</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">2. PRECISION</div>
            <div className="text-base font-bold text-cyan-400 mt-1">{(sm?.precision ?? 0).toFixed(4)}</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">3. RECALL</div>
            <div className="text-base font-bold text-emerald-400 mt-1">{(sm?.recall ?? 0).toFixed(4)}</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">4. F1-SCORE</div>
            <div className="text-base font-bold text-purple-400 mt-1">{(sm?.f1_score ?? 0).toFixed(4)}</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">5. SPECIFICITY</div>
            <div className="text-base font-bold text-white mt-1">{((sm?.specificity ?? 0) * 100).toFixed(1)}%</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">6. SENSITIVITY</div>
            <div className="text-base font-bold text-white mt-1">{((sm?.sensitivity ?? 0) * 100).toFixed(1)}%</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">7. BALANCED ACC</div>
            <div className="text-base font-bold text-cyan-400 mt-1">{((sm?.balanced_accuracy ?? 0) * 100).toFixed(1)}%</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">8. MCC</div>
            <div className="text-base font-bold text-amber-400 mt-1">{(sm?.mcc ?? 0).toFixed(4)}</div>
          </div>

          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">9. COHEN'S KAPPA</div>
            <div className="text-base font-bold text-white mt-1">{(sm?.cohens_kappa ?? 0).toFixed(4)}</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">10. ROC-AUC</div>
            <div className="text-base font-bold text-cyan-400 mt-1">{(sm?.roc_auc ?? 0).toFixed(4)}</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">11. PR-AUC</div>
            <div className="text-base font-bold text-emerald-400 mt-1">{(sm?.pr_auc ?? 0).toFixed(4)}</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">12. FAR (FALSE ALARM)</div>
            <div className="text-base font-bold text-red-400 mt-1">{((sm?.far ?? 0) * 100).toFixed(2)}%</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">13. FRR (MISS RATE)</div>
            <div className="text-base font-bold text-red-400 mt-1">{((sm?.frr ?? 0) * 100).toFixed(2)}%</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-cyan-500/40 bg-cyan-950/20">
            <div className="text-[10px] text-cyan-300 font-bold">14. EER (GOLD STANDARD)</div>
            <div className="text-base font-bold text-cyan-400 mt-1">{((sm?.eer ?? 0) * 100).toFixed(2)}%</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">15. LOG LOSS</div>
            <div className="text-base font-bold text-white mt-1">{(sm?.log_loss ?? 0).toFixed(4)}</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
            <div className="text-[10px] text-slate-500">16. BRIER SCORE</div>
            <div className="text-base font-bold text-white mt-1">{(sm?.brier_score ?? 0).toFixed(4)}</div>
          </div>
        </div>
      </div>

      {/* Curves & Confusion Matrix Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* ROC Curve Chart */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white">Receiver Operating Characteristic (ROC)</h3>
              <p className="text-xs text-slate-400">TPR (Sensitivity) vs FPR (1 - Specificity)</p>
            </div>
            <span className="text-xs font-mono text-cyan-400 font-bold">AUC: {sm?.roc_auc}</span>
          </div>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocData}>
                <XAxis dataKey="fpr" stroke="#475569" fontSize={11} />
                <YAxis stroke="#475569" fontSize={11} domain={[0, 1]} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0a0d14', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                />
                <Line type="monotone" dataKey="tpr" stroke="#00f0ff" strokeWidth={2} dot={false} name="Model ROC" />
                <Line type="monotone" dataKey="baseline" stroke="#ef4444" strokeWidth={1} strokeDasharray="3 3" dot={false} name="Chance" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* FAR vs FRR Curve Chart (EER Intersection) */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white">FAR vs FRR Tradeoff (EER)</h3>
              <p className="text-xs text-slate-400">Intersection defines optimal decision threshold</p>
            </div>
            <span className="text-xs font-mono text-emerald-400 font-bold">
              EER: {((sm?.eer ?? 0) * 100).toFixed(2)}%
            </span>
          </div>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={farFrrData}>
                <XAxis dataKey="threshold" stroke="#475569" fontSize={11} />
                <YAxis stroke="#475569" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0a0d14', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                />
                <Line type="monotone" dataKey="far" stroke="#f59e0b" strokeWidth={2} dot={false} name="FAR (%)" />
                <Line type="monotone" dataKey="frr" stroke="#3b82f6" strokeWidth={2} dot={false} name="FRR (%)" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Confusion Matrix Heatmap Representation */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-semibold text-white">Confusion Matrix Heatmap</h3>
            <p className="text-xs text-slate-400 mb-4">Untouched test dataset evaluation</p>

            <div className="grid grid-cols-2 gap-2 text-center font-mono">
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">TRUE NEGATIVE (TN)</div>
                <div className="text-xl font-bold text-emerald-400 mt-1">{cm?.true_negative ?? 0}</div>
                <div className="text-[10px] text-slate-500">Bonafide Correct</div>
              </div>
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">FALSE POSITIVE (FP)</div>
                <div className="text-xl font-bold text-amber-400 mt-1">{cm?.false_positive ?? 0}</div>
                <div className="text-[10px] text-slate-500">False Alarm</div>
              </div>
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">FALSE NEGATIVE (FN)</div>
                <div className="text-xl font-bold text-red-400 mt-1">{cm?.false_negative ?? 0}</div>
                <div className="text-[10px] text-slate-500">Spoof Missed</div>
              </div>
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">TRUE POSITIVE (TP)</div>
                <div className="text-xl font-bold text-cyan-400 mt-1">{cm?.true_positive ?? 0}</div>
                <div className="text-[10px] text-slate-500">Spoof Intercepted</div>
              </div>
            </div>
          </div>

          <div className="pt-3 border-t border-slate-800/80 text-[11px] font-mono text-slate-400 flex justify-between">
            <span>Operating Threshold:</span>
            <span className="text-white font-bold">{metricsData?.threshold_used}</span>
          </div>
        </div>
      </div>
    </div>
  );
};
