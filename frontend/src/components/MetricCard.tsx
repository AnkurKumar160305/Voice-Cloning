import React from 'react';
import { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  title: string;
  value: string | number;
  subValue?: string;
  icon: LucideIcon;
  trend?: 'up' | 'down' | 'neutral';
  color?: 'cyan' | 'violet' | 'red' | 'emerald' | 'amber';
}

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  subValue,
  icon: Icon,
  color = 'cyan',
}) => {
  const colorStyles = {
    cyan: 'border-cyan-500/20 text-cyan-400 bg-cyan-500/5',
    violet: 'border-purple-500/20 text-purple-400 bg-purple-500/5',
    red: 'border-red-500/20 text-red-400 bg-red-500/5',
    emerald: 'border-emerald-500/20 text-emerald-400 bg-emerald-500/5',
    amber: 'border-amber-500/20 text-amber-400 bg-amber-500/5',
  };

  return (
    <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 hover:border-slate-700 transition-all duration-200">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">{title}</span>
        <div className={`p-2 rounded-lg border ${colorStyles[color]}`}>
          <Icon className="w-4 h-4" />
        </div>
      </div>
      <div className="mt-3 flex items-baseline gap-2">
        <div className="text-2xl font-bold font-mono tracking-tight text-white">{value}</div>
        {subValue && <span className="text-xs text-slate-400 font-mono">{subValue}</span>}
      </div>
    </div>
  );
};
