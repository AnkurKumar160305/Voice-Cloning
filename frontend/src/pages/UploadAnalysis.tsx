import React, { useState } from 'react';
import {
  UploadCloud,
  FileAudio,
  Play,
  Pause,
  ShieldCheck,
  ShieldAlert,
  Download,
  UserCheck,
  Activity,
  Layers,
  Sparkles,
  Loader2,
} from 'lucide-react';
import { api } from '../services/api';
import { PredictionResult } from '../types';
import { RiskBadge } from '../components/RiskBadge';

export const UploadAnalysis: React.FC = () => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [claimedSpeaker, setClaimedSpeaker] = useState('');
  const [selectedModel, setSelectedModel] = useState('model_b_cnn_bilstm_attn');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const audioRef = React.useRef<HTMLAudioElement | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setAudioUrl(URL.createObjectURL(file));
      setResult(null);
      setErrorMsg(null);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      setSelectedFile(file);
      setAudioUrl(URL.createObjectURL(file));
      setResult(null);
      setErrorMsg(null);
    }
  };

  const runAnalysis = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setErrorMsg(null);
    try {
      const res = await api.analyzeAudio(selectedFile, selectedModel, claimedSpeaker || undefined);
      setResult(res);
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed to complete audio analysis');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const togglePlayback = () => {
    if (!audioRef.current) return;
    if (isPlaying) {
      audioRef.current.pause();
      setIsPlaying(false);
    } else {
      audioRef.current.play();
      setIsPlaying(true);
    }
  };

  const downloadReport = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Forensic_Report_${result.prediction_id}.json`;
    a.click();
  };

  return (
    <div className="space-y-6">
      {/* Upload Box */}
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
        className="p-8 rounded-2xl bg-[#111726]/80 border-2 border-dashed border-slate-700 hover:border-cyan-500/50 transition-colors flex flex-col items-center justify-center text-center cursor-pointer"
      >
        <input
          type="file"
          id="audioFileInput"
          accept="audio/wav,audio/mp3,audio/flac,audio/ogg,audio/webm"
          onChange={handleFileChange}
          className="hidden"
        />
        <label htmlFor="audioFileInput" className="cursor-pointer flex flex-col items-center">
          <div className="w-14 h-14 rounded-2xl bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 flex items-center justify-center mb-3 shadow-lg shadow-cyan-500/10">
            <UploadCloud className="w-7 h-7" />
          </div>
          <h3 className="text-base font-bold text-white">Upload Suspicious Audio Recording</h3>
          <p className="text-xs text-slate-400 mt-1 max-w-md">
            Drag and drop WAV, FLAC, MP3, or OGG recordings. System resamples to 16 kHz and extracts high-dimensional MFCC, LFCC, and Mel spectrogram tensors.
          </p>
          <span className="mt-3 px-3 py-1.5 rounded-lg bg-slate-800 text-xs font-mono text-cyan-400 border border-slate-700">
            {selectedFile ? selectedFile.name : 'Choose File (Max 25MB)'}
          </span>
        </label>
      </div>

      {/* Configuration Controls */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Model Selector */}
        <div className="p-4 rounded-xl bg-[#111726]/80 border border-slate-800">
          <label className="text-xs font-mono text-slate-400 block mb-1.5">DETECTION MODEL BACKBONE</label>
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
          >
            <option value="model_b_cnn_bilstm_attn">Model B: CNN + BiLSTM + Attention (Primary)</option>
            <option value="model_a_cnn_mfcc">Model A: Baseline CNN + MFCC</option>
            <option value="model_c_wav2vec2">Model C: Wav2Vec2 / Audio Transformer</option>
          </select>
        </div>

        {/* Claimed Speaker ID (Dual-stage verification) */}
        <div className="p-4 rounded-xl bg-[#111726]/80 border border-slate-800">
          <label className="text-xs font-mono text-slate-400 block mb-1.5">
            CLAIMED IDENTITY (OPTIONAL)
          </label>
          <input
            type="text"
            placeholder="e.g. executive_ceo_01, user_vip"
            value={claimedSpeaker}
            onChange={(e) => setClaimedSpeaker(e.target.value)}
            className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
          />
          <span className="text-[10px] text-slate-500 mt-1 block">Tests speaker biometric verification independently.</span>
        </div>

        {/* Run Button */}
        <div className="p-4 rounded-xl bg-[#111726]/80 border border-slate-800 flex items-end">
          <button
            onClick={runAnalysis}
            disabled={!selectedFile || isAnalyzing}
            className="w-full py-2.5 rounded-lg bg-cyan-400 hover:bg-cyan-300 disabled:opacity-50 text-black font-bold text-xs flex items-center justify-center gap-2 transition-all shadow-md shadow-cyan-400/20"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Executing Neural Inference...
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                Run Forensic Detection
              </>
            )}
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/30 text-red-400 text-xs">
          {errorMsg}
        </div>
      )}

      {/* Audio Player Card if file selected */}
      {audioUrl && (
        <div className="p-4 rounded-xl bg-[#111726]/80 border border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <button
              onClick={togglePlayback}
              className="w-10 h-10 rounded-full bg-cyan-500/15 border border-cyan-500/30 text-cyan-400 flex items-center justify-center hover:bg-cyan-500/25 transition-colors"
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
            </button>
            <div>
              <div className="text-xs font-bold text-white flex items-center gap-2">
                <FileAudio className="w-3.5 h-3.5 text-cyan-400" />
                {selectedFile?.name}
              </div>
              <div className="text-[11px] font-mono text-slate-500">
                {(selectedFile ? selectedFile.size / 1024 : 0).toFixed(1)} KB • {selectedFile?.type || 'audio/wav'}
              </div>
            </div>
          </div>
          <audio ref={audioRef} src={audioUrl} onEnded={() => setIsPlaying(false)} className="hidden" />
        </div>
      )}

      {/* Analysis Results Display */}
      {result && (
        <div className="space-y-6">
          {/* Main Verdict Card */}
          <div
            className={`p-6 rounded-2xl border ${
              result.is_synthetic
                ? 'bg-red-950/20 border-red-500/40'
                : 'bg-emerald-950/20 border-emerald-500/40'
            }`}
          >
            <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
              <div className="flex items-center gap-4">
                <div
                  className={`w-14 h-14 rounded-2xl flex items-center justify-center ${
                    result.is_synthetic
                      ? 'bg-red-500/20 text-red-400 border border-red-500/40'
                      : 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/40'
                  }`}
                >
                  {result.is_synthetic ? <ShieldAlert className="w-8 h-8" /> : <ShieldCheck className="w-8 h-8" />}
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-mono tracking-widest uppercase text-slate-400">
                      CLASSIFICATION VERDICT
                    </span>
                    <RiskBadge level={result.risk_level} score={result.risk_score} />
                  </div>
                  <h2 className="text-2xl font-bold tracking-tight text-white mt-0.5">
                    {result.prediction_label === 'SYNTHETIC' ? 'SYNTHETIC / VOICE-CLONED SPEECH' : 'BONAFIDE HUMAN SPEECH'}
                  </h2>
                  <p className="text-xs text-slate-300 mt-1">
                    Recommended Action: <span className="font-mono font-bold text-cyan-400">{result.recommended_action}</span>
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <button
                  onClick={downloadReport}
                  className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold flex items-center gap-2 border border-slate-700 transition-colors"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download JSON Forensics
                </button>
              </div>
            </div>

            {/* Probability Bars */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-6 pt-6 border-t border-slate-800/80">
              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="flex justify-between text-xs font-mono mb-2">
                  <span className="text-slate-400">P(Synthetic / Cloned):</span>
                  <span className="text-red-400 font-bold">{(result.prob_synthetic * 100).toFixed(2)}%</span>
                </div>
                <div className="w-full bg-slate-800 rounded-full h-2.5 overflow-hidden">
                  <div
                    className="bg-red-500 h-full rounded-full"
                    style={{ width: `${result.prob_synthetic * 100}%` }}
                  ></div>
                </div>
              </div>

              <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="flex justify-between text-xs font-mono mb-2">
                  <span className="text-slate-400">P(Bonafide Human):</span>
                  <span className="text-emerald-400 font-bold">{(result.prob_genuine * 100).toFixed(2)}%</span>
                </div>
                <div className="w-full bg-slate-800 rounded-full h-2.5 overflow-hidden">
                  <div
                    className="bg-emerald-500 h-full rounded-full"
                    style={{ width: `${result.prob_genuine * 100}%` }}
                  ></div>
                </div>
              </div>
            </div>
          </div>

          {/* Dual-Stage Speaker Biometrics Card (if claimed speaker was tested) */}
          {result.speaker_verification && (
            <div className="p-5 rounded-xl bg-[#111726]/80 border border-purple-500/30">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-xs font-mono uppercase tracking-wider text-purple-400 flex items-center gap-2">
                  <UserCheck className="w-4 h-4" /> Stage 2: Speaker Biometric Verification
                </h3>
                <span
                  className={`text-xs font-mono font-bold px-2.5 py-0.5 rounded ${
                    result.speaker_verification.authenticated
                      ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30'
                      : 'bg-red-500/10 text-red-400 border border-red-500/30'
                  }`}
                >
                  {result.speaker_verification.authenticated ? 'IDENTITY MATCH' : 'IDENTITY MISMATCH / FRAUD'}
                </span>
              </div>
              <p className="text-xs text-slate-300 font-mono">
                {result.speaker_verification.audit_message}
              </p>
              <div className="mt-3 flex items-center gap-6 text-xs font-mono text-slate-400">
                <span>Claimed ID: <span className="text-white">{result.speaker_verification.claimed_speaker_id}</span></span>
                <span>Cosine Similarity: <span className="text-cyan-400 font-bold">{result.speaker_verification.similarity_score}</span></span>
                <span>Threshold: <span className="text-slate-200">{result.speaker_verification.threshold}</span></span>
              </div>
            </div>
          )}

          {/* Acoustic Forensic Indicators */}
          <div className="p-5 rounded-xl bg-[#111726]/80 border border-slate-800">
            <h3 className="text-xs font-mono uppercase tracking-wider text-slate-400 mb-4 flex items-center gap-2">
              <Activity className="w-4 h-4 text-cyan-400" /> Extracted Acoustic Forensics
            </h3>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-xs font-mono">
              <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-slate-500 text-[11px]">SPECTRAL CENTROID</div>
                <div className="text-sm font-bold text-white mt-1">
                  {result.forensic_features.spectral_centroid_mean.toFixed(1)} Hz
                </div>
              </div>
              <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-slate-500 text-[11px]">SPECTRAL BANDWIDTH</div>
                <div className="text-sm font-bold text-white mt-1">
                  {result.forensic_features.spectral_bandwidth_mean.toFixed(1)} Hz
                </div>
              </div>
              <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-slate-500 text-[11px]">LFCC VARIANCE</div>
                <div className="text-sm font-bold text-cyan-400 mt-1">
                  {result.forensic_features.lfcc_variance.toFixed(2)}
                </div>
              </div>
              <div className="p-3 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-slate-500 text-[11px]">AUDIO DURATION</div>
                <div className="text-sm font-bold text-white mt-1">
                  {result.forensic_features.duration_seconds.toFixed(2)} sec
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
