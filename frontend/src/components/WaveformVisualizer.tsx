import React, { useEffect, useRef } from 'react';

interface WaveformVisualizerProps {
  isActive: boolean;
  rms?: number;
  syntheticProb?: number;
  height?: number;
}

export const WaveformVisualizer: React.FC<WaveformVisualizerProps> = ({
  isActive,
  rms = 0,
  syntheticProb = 0,
  height = 80,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animationFrameId: number;
    let phase = 0;

    const render = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const width = canvas.width;
      const h = canvas.height;
      const centerY = h / 2;

      // Color dynamically alters based on spoof risk: Cyan when genuine, Magenta/Red when synthetic
      let strokeColor = '#00f0ff';
      if (syntheticProb > 0.6) {
        strokeColor = '#ef4444';
      } else if (syntheticProb > 0.35) {
        strokeColor = '#f59e0b';
      }

      ctx.lineWidth = 2;
      ctx.strokeStyle = strokeColor;
      ctx.shadowBlur = isActive ? 10 : 0;
      ctx.shadowColor = strokeColor;

      ctx.beginPath();
      const numPoints = 80;
      const amp = isActive ? Math.max(10, rms * 180) : 4;

      for (let i = 0; i < numPoints; i++) {
        const x = (i / (numPoints - 1)) * width;
        const wave = Math.sin((i * 0.2) + phase) * Math.cos((i * 0.08) - phase * 0.5);
        const y = centerY + wave * amp;
        if (i === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      // Second harmonic wave
      if (isActive) {
        ctx.beginPath();
        ctx.lineWidth = 1;
        ctx.strokeStyle = strokeColor + '66'; // 40% opacity
        for (let i = 0; i < numPoints; i++) {
          const x = (i / (numPoints - 1)) * width;
          const wave = Math.sin((i * 0.35) - phase * 1.5);
          const y = centerY + wave * (amp * 0.6);
          if (i === 0) {
            ctx.moveTo(x, y);
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
      }

      phase += isActive ? 0.08 : 0.01;
      animationFrameId = requestAnimationFrame(render);
    };

    render();

    return () => {
      cancelAnimationFrame(animationFrameId);
    };
  }, [isActive, rms, syntheticProb]);

  return (
    <div className="w-full bg-[#0a0d14]/90 border border-slate-800/80 rounded-xl p-3 flex flex-col items-center justify-center">
      <div className="w-full flex justify-between items-center px-2 mb-1 text-[11px] font-mono text-slate-400">
        <span>AUDIO STREAM REAL-TIME WAVEFORM</span>
        <span className={isActive ? 'text-emerald-400 flex items-center gap-1.5' : 'text-slate-500'}>
          <span className={`w-2 h-2 rounded-full ${isActive ? 'bg-emerald-400 animate-ping' : 'bg-slate-600'}`}></span>
          {isActive ? 'STREAM ACTIVE' : 'IDLE'}
        </span>
      </div>
      <canvas ref={canvasRef} width={600} height={height} className="w-full rounded" />
    </div>
  );
};
