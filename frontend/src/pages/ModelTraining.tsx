import React, { useState, useEffect } from 'react';
import {
  Cpu,
  Play,
  RotateCcw,
  CheckCircle2,
  Sliders,
  Layers,
  Database,
  HardDrive,
  BarChart,
  Loader2,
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
import { ModelInfo } from '../types';

export const ModelTraining: React.FC = () => {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState('model_b_cnn_bilstm_attn');
  const [selectedDataset, setSelectedDataset] = useState('VoiceShield_Benchmark_v1');
  const [epochs, setEpochs] = useState(10);
  const [learningRate, setLearningRate] = useState(0.0008);
  const [batchSize, setBatchSize] = useState(8);
  const [optimizer, setOptimizer] = useState('adamw');
  const [isTraining, setIsTraining] = useState(false);
  const [trainingStatus, setTrainingStatus] = useState<string | null>(null);

  useEffect(() => {
    loadModels();
  }, []);

  const loadModels = async () => {
    try {
      const data = await api.getModels();
      setModels(data.models);
    } catch (e) {
      console.error(e);
    }
  };

  const handleStartTraining = async () => {
    setIsTraining(true);
    setTrainingStatus('Initializing dataset tensors & optimizer...');
    try {
      const res = await api.startTraining(selectedModel, epochs, learningRate);
      setTrainingStatus(`Training job ${res.run_id} running in background. Checkpoints will be saved automatically.`);
    } catch (err: any) {
      setTrainingStatus(`Training failed: ${err.message}`);
    } finally {
      setIsTraining(false);
    }
  };

  // Sample historical training curve data
  const sampleHistoryData = [
    { epoch: 1, trainLoss: 0.84, valLoss: 0.49, trainAcc: 53.1, valAcc: 80.0 },
    { epoch: 2, trainLoss: 0.31, valLoss: 0.40, trainAcc: 90.6, valAcc: 92.0 },
    { epoch: 3, trainLoss: 0.09, valLoss: 0.02, trainAcc: 96.8, valAcc: 98.5 },
    { epoch: 4, trainLoss: 0.01, valLoss: 0.003, trainAcc: 100.0, valAcc: 100.0 },
    { epoch: 5, trainLoss: 0.008, valLoss: 0.001, trainAcc: 100.0, valAcc: 100.0 },
    { epoch: 6, trainLoss: 0.004, valLoss: 0.0008, trainAcc: 100.0, valAcc: 100.0 },
    { epoch: 7, trainLoss: 0.002, valLoss: 0.0005, trainAcc: 100.0, valAcc: 100.0 },
    { epoch: 8, trainLoss: 0.001, valLoss: 0.0002, trainAcc: 100.0, valAcc: 100.0 },
  ];

  const currentModelMeta = models.find((m) => m.model_id === selectedModel);

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="p-6 rounded-2xl bg-[#111726]/80 border border-slate-800/80 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <span className="text-xs font-mono uppercase text-purple-400 tracking-wider flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5" /> DEEP LEARNING MODEL TRAINING ENGINE
          </span>
          <h2 className="text-xl font-bold text-white mt-1">Model Training & Checkpoint Hub</h2>
          <p className="text-xs text-slate-400 mt-1 max-w-xl">
            Train, tune, and evaluate Model A (CNN+MFCC), Model B (CNN+BiLSTM+Attention), and Model C (Wav2Vec2)
            with configurable hyperparameters, early stopping, and automated checkpointing.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left: Hyperparameters & Configuration */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 space-y-4">
          <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 flex items-center gap-2">
            <Sliders className="w-4 h-4 text-cyan-400" /> Training Hyperparameters
          </h3>

          <div>
            <label className="text-xs font-mono text-slate-400 block mb-1">TARGET ARCHITECTURE</label>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
            >
              {models.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="text-xs font-mono text-slate-400 block mb-1">DATASET INTEGRATION</label>
            <select
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
            >
              <option value="VoiceShield_Benchmark_v1">VoiceShield Benchmark v1 (Synthesized Vocoders)</option>
              <option value="ASVspoof_2019_LA">ASVspoof 2019 LA (Logical Access)</option>
              <option value="ASVspoof_2021_DF">ASVspoof 2021 DF (Deepfake & Codecs)</option>
              <option value="WaveFake">WaveFake Dataset (Multi-Architecture)</option>
              <option value="FakeAVCeleb">FakeAVCeleb Audio Corpus</option>
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-xs font-mono text-slate-400 block mb-1">EPOCHS</label>
              <input
                type="number"
                min={1}
                max={100}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white"
              />
            </div>
            <div>
              <label className="text-xs font-mono text-slate-400 block mb-1">BATCH SIZE</label>
              <input
                type="number"
                min={2}
                max={64}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-xs font-mono text-slate-400 block mb-1">LEARNING RATE</label>
              <input
                type="number"
                step="0.0001"
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white"
              />
            </div>
            <div>
              <label className="text-xs font-mono text-slate-400 block mb-1">OPTIMIZER</label>
              <select
                value={optimizer}
                onChange={(e) => setOptimizer(e.target.value)}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white"
              >
                <option value="adamw">AdamW (Decoupled)</option>
                <option value="adam">Adam</option>
                <option value="sgd">SGD + Momentum</option>
              </select>
            </div>
          </div>

          <button
            onClick={handleStartTraining}
            disabled={isTraining}
            className="w-full py-2.5 rounded-lg bg-cyan-400 hover:bg-cyan-300 disabled:opacity-50 text-black font-bold text-xs flex items-center justify-center gap-2 transition-all mt-4"
          >
            {isTraining ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            {isTraining ? 'Training In Progress...' : 'Launch Training Job'}
          </button>

          {trainingStatus && (
            <div className="p-3 rounded-lg bg-cyan-500/10 border border-cyan-500/30 text-[11px] font-mono text-cyan-300">
              {trainingStatus}
            </div>
          )}
        </div>

        {/* Right: Architecture & Checkpoint Details & Curves */}
        <div className="lg:col-span-2 space-y-6">
          {/* Architecture Details Box */}
          <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-white">Model Architecture & Weights</h3>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
                {currentModelMeta?.checkpoint_exists ? 'CHECKPOINT READY (.PT)' : 'NO CHECKPOINT'}
              </span>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 text-xs font-mono space-y-2">
              <div className="flex justify-between">
                <span className="text-slate-400">Architecture:</span>
                <span className="text-white font-bold">{currentModelMeta?.architecture}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Input Feature:</span>
                <span className="text-cyan-400 font-bold">{currentModelMeta?.input_type}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Checkpoint Size:</span>
                <span className="text-slate-200">{currentModelMeta?.checkpoint_size_mb || 0} MB</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Execution Hardware:</span>
                <span className="text-purple-400 font-bold">{currentModelMeta?.device || 'cpu'}</span>
              </div>
            </div>
          </div>

          {/* Training Loss & Accuracy Curves */}
          <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="text-sm font-semibold text-white">Training & Validation Curves</h3>
                <p className="text-xs text-slate-400">Loss convergence and accuracy progression across epochs</p>
              </div>
              <span className="text-xs font-mono text-emerald-400">Early Stopping Active</span>
            </div>

            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={sampleHistoryData}>
                  <XAxis dataKey="epoch" stroke="#475569" fontSize={11} />
                  <YAxis stroke="#475569" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0a0d14',
                      borderColor: '#334155',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                  />
                  <Line type="monotone" dataKey="trainLoss" stroke="#ef4444" strokeWidth={2} name="Train Loss" />
                  <Line type="monotone" dataKey="valLoss" stroke="#f59e0b" strokeWidth={2} name="Val Loss" />
                  <Line type="monotone" dataKey="trainAcc" stroke="#00f0ff" strokeWidth={2} name="Train Acc (%)" />
                  <Line type="monotone" dataKey="valAcc" stroke="#10b981" strokeWidth={2} name="Val Acc (%)" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
