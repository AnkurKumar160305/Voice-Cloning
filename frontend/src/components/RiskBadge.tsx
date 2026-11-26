import React from 'react';
import { ShieldCheck, AlertTriangle, ShieldAlert, Ban } from 'lucide-react';
import { RiskLevel } from '../types';

interface RiskBadgeProps {
  level: RiskLevel;
  score?: number;
  showIcon?: boolean;
}

export const RiskBadge: React.FC<RiskBadgeProps> = ({ level, score, showIcon = true }) => {
  const configs = {
    LOW: {
      bg: 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400',
      icon: ShieldCheck,
      label: 'LOW RISK',
    },
    MEDIUM: {
      bg: 'bg-amber-500/10 border-amber-500/30 text-amber-400',
      icon: AlertTriangle,
      label: 'MEDIUM RISK',
    },
    HIGH: {
      bg: 'bg-orange-500/10 border-orange-500/30 text-orange-400',
      icon: ShieldAlert,
      label: 'HIGH RISK',
    },
    CRITICAL: {
      bg: 'bg-red-500/15 border-red-500/40 text-red-400 animate-pulse',
      icon: Ban,
      label: 'CRITICAL THREAT',
    },
  };

  const current = configs[level] || configs.LOW;
  const Icon = current.icon;

  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border ${current.bg}`}>
      {showIcon && <Icon className="w-3.5 h-3.5" />}
      <span>{current.label}</span>
      {score !== undefined && <span className="opacity-75 font-mono">({score}%)</span>}
    </span>
  );
};
