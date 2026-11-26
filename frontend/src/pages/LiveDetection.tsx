import React, { useState, useEffect } from 'react';
import {
  Mic,
  MicOff,
  Radio,
  ShieldAlert,
  Zap,
  Clock,
  Gauge,
  Sliders,
} from 'lucide-react';
import { WaveformVisualizer } from '../components/WaveformVisualizer';
import { RiskBadge } from '../components/RiskBadge';
import { audioStreamManager } from '../services/audioStreamer';
import { RiskLevel } from '../types';

export const LiveDetection: React.FC = () => {
  const [isRecording, setIsRecording] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [liveData, setLiveData] = useState<any>(null);
  const [latencyHistory, setLatencyHistory] = useState<number[]>([]);

  useEffect(() => {
    return () => {
      if (audioStreamManager.isRunning()) {
        audioStreamManager.stop();
      }
    };
  }, []);

  const toggleRecording = async () => {
    if (isRecording) {
      audioStreamManager.stop();
      setIsRecording(false);
    } else {
      setErrorMsg(null);
      try {
        await audioStreamManager.start(
          (packet) => {
            setLiveData(packet);
            if (packet.latency_metrics?.end_to_end_latency_ms) {
              setLatencyHistory((prev) => [...prev.slice(-15), packet.latency_metrics.end_to_end_latency_ms]);
            }
          },
          (err) => {
            setErrorMsg(err);
            setIsRecording(false);
          }
        );
        setIsRecording(true);
      } catch (err: any) {
        setErrorMsg(err.message || 'Failed to start microphone stream');
        setIsRecording(false);
      }
    }
  };

  const syntheticProb = liveData?.aggregated_probabilities?.synthetic ?? 0;
  const genuineProb = liveData?.aggregated_probabilities?.genuine ?? 1;
  const riskLevel: RiskLevel = liveData?.risk_analysis?.risk_level ?? 'LOW';
  const riskScore = liveData?.risk_analysis?.risk_score ?? 0;

  return (
    <div className="space-y-6">
      {/* Top Controls */}
      <div className="p-6 rounded-2xl bg-[#111726]/80 border border-slate-800/80 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className={`w-3 h-3 rounded-full ${isRecording ? 'bg-red-500 animate-ping' : 'bg-slate-600'}`}></span>
            <span className="text-xs font-mono uppercase tracking-widest text-slate-400">
              {isRecording ? 'MICROPHONE ACTIVE - ANALYZING CHUNKS' : 'STANDBY MODE'}
            </span>
          </div>
          <h2 className="text-lg font-bold text-white mt-1">Real-Time Voice Cloning Detection Console</h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Continuous 500ms sliding-window analysis with temporal exponential moving average (EMA) smoothing.
          </p>
        </div>

        <button
          onClick={toggleRecording}
          className={`px-6 py-3 rounded-xl font-bold text-sm flex items-center gap-2.5 transition-all shadow-lg ${
            isRecording
              ? 'bg-red-500 hover:bg-red-600 text-white shadow-red-500/20'
              : 'bg-cyan-400 hover:bg-cyan-300 text-black shadow-cyan-400/20'
          }`}
        >
          {isRecording ? <MicOff className="w-5 h-5" /> : <Mic className="w-5 h-5" />}
          {isRecording ? 'Stop Live Monitoring' : 'Start Microphone Detection'}
        </button>
      </div>

      {errorMsg && (
        <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/30 text-red-400 text-xs flex items-center gap-3">
          <ShieldAlert className="w-5 h-5 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Real-time Alert Banner if High or Critical */}
      {liveData?.alert?.is_triggered && (
        <div className="p-4 rounded-xl bg-red-600/20 border border-red-500 text-red-200 text-xs flex items-center justify-between animate-pulse">
          <div className="flex items-center gap-3">
            <ShieldAlert className="w-6 h-6 text-red-400" />
            <div>
              <div className="font-bold text-red-400 text-sm">SECURITY ALERT: VOICE CLONING IMPERSONATION DETECTED</div>
              <div>{liveData.alert.message} - Action: {liveData.risk_analysis?.recommended_action}</div>
            </div>
          </div>
          <span className="px-3 py-1 rounded-full bg-red-500 text-white font-mono font-bold text-[11px]">
            {liveData.alert.level}
          </span>
        </div>
      )}

      {/* Main Grid: Waveform & Probabilities */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column: Waveform & Gauges */}
        <div className="lg:col-span-2 space-y-6">
          {/* Waveform Visualizer Canvas */}
          <WaveformVisualizer
            isActive={isRecording}
            rms={liveData?.audio_activity?.rms_energy ?? 0}
            syntheticProb={syntheticProb}
            height={110}
          />

          {/* Probability Meters */}
          <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-white uppercase tracking-wider flex items-center gap-2">
                <Gauge className="w-4 h-4 text-cyan-400" /> Dual-Class Classification Probabilities
              </span>
              <span className="text-[11px] font-mono text-slate-400">
                Model: <span className="text-cyan-400 font-bold">{liveData?.model_name || 'CNN + BiLSTM + Attention'}</span>
              </span>
            </div>

            {/* Genuine Bar */}
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-emerald-400 font-semibold flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-emerald-400"></span> Genuine Human Speech
                </span>
                <span className="text-white font-bold">{(genuineProb * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full bg-slate-900 rounded-full h-3 overflow-hidden border border-slate-800">
                <div
                  className="bg-gradient-to-r from-emerald-600 to-emerald-400 h-full transition-all duration-300"
                  style={{ width: `${Math.min(100, genuineProb * 100)}%` }}
                ></div>
              </div>
            </div>

            {/* Synthetic Bar */}
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-red-400 font-semibold flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-red-400"></span> Synthetic / Voice-Cloned
                </span>
                <span className="text-white font-bold">{(syntheticProb * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full bg-slate-900 rounded-full h-3 overflow-hidden border border-slate-800">
                <div
                  className="bg-gradient-to-r from-red-600 to-red-400 h-full transition-all duration-300"
                  style={{ width: `${Math.min(100, syntheticProb * 100)}%` }}
                ></div>
              </div>
            </div>

            <div className="flex items-center justify-between pt-2 border-t border-slate-800/80 text-[11px] font-mono text-slate-400">
              <span>Temporal Smoothing: <span className="text-slate-200">5-Chunk EMA</span></span>
              <span>Stability Confidence: <span className="text-cyan-400 font-bold">{((liveData?.stability_score ?? 1.0) * 100).toFixed(0)}%</span></span>
            </div>
          </div>
        </div>

        {/* Right Column: Risk Enforcement & Latency */}
        <div className="space-y-6">
          {/* Security Action Card */}
          <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-white uppercase tracking-wider">Automated Risk Enforcement</span>
              <RiskBadge level={riskLevel} score={riskScore} />
            </div>

            <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
              <div className="text-[11px] font-mono text-slate-400 uppercase">Recommended Security Action</div>
              <div className="text-sm font-bold text-cyan-400 font-mono mt-1">
                {liveData?.risk_analysis?.recommended_action || 'CONTINUE_MONITORING'}
              </div>
              <p className="text-xs text-slate-300 mt-2">
                {liveData?.risk_analysis?.description || 'Awaiting continuous audio chunks to evaluate threat risk.'}
              </p>
            </div>

            <div className="space-y-2 text-xs font-mono text-slate-400">
              <div className="flex justify-between py-1 border-b border-slate-800/60">
                <span>Prediction Status:</span>
                <span className={`font-bold ${liveData?.prediction_label === 'SYNTHETIC' ? 'text-red-400' : 'text-emerald-400'}`}>
                  {liveData?.prediction_label || 'STANDBY'}
                </span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-800/60">
                <span>Peak Amplitude:</span>
                <span className="text-slate-200">{liveData?.audio_activity?.peak_amplitude ?? '0.00'}</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-800/60">
                <span>Speech Active:</span>
                <span className={liveData?.audio_activity?.is_speech_active ? 'text-emerald-400 font-bold' : 'text-slate-500'}>
                  {liveData?.audio_activity?.is_speech_active ? 'YES' : 'SILENCE'}
                </span>
              </div>
              <div className="flex justify-between py-1">
                <span>Timestamp:</span>
                <span className="text-slate-300">{liveData?.timestamp ? new Date(liveData.timestamp).toLocaleTimeString() : '--:--:--'}</span>
              </div>
            </div>
          </div>

          {/* Real-Time Latency Benchmark */}
          <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-white uppercase tracking-wider flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5 text-amber-400" /> Latency Benchmarks
              </span>
              <span className="text-[11px] font-mono text-amber-400 font-bold">
                {liveData?.latency_metrics?.end_to_end_latency_ms ? `${liveData.latency_metrics.end_to_end_latency_ms} ms` : '0 ms'}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs font-mono">
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-500">PREPROCESSING</div>
                <div className="text-sm font-bold text-slate-200 mt-0.5">
                  {liveData?.latency_metrics?.preprocessing_ms ?? 0} ms
                </div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-500">AI INFERENCE</div>
                <div className="text-sm font-bold text-cyan-400 mt-0.5">
                  {liveData?.latency_metrics?.inference_ms ?? 0} ms
                </div>
              </div>
            </div>

            <p className="text-[10px] font-mono text-slate-500 mt-2">
              End-to-end includes WebSocket framing, STFT/Mel extraction, PyTorch forward pass, and EMA smoothing.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
