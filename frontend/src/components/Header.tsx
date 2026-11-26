import React from 'react';
import { Bell, Shield, Radio, Terminal } from 'lucide-react';
import { SecurityAlert } from '../types';

interface HeaderProps {
  alerts: SecurityAlert[];
  title: string;
  onOpenAlerts?: () => void;
}

export const Header: React.FC<HeaderProps> = ({ alerts, title, onOpenAlerts }) => {
  const unreadAlerts = alerts.filter((a) => !a.acknowledged);

  return (
    <header className="h-16 border-b border-slate-800/80 bg-[#0a0d14]/80 backdrop-blur sticky top-0 z-30 px-6 flex items-center justify-between">
      <div className="flex items-center gap-3">
        <h2 className="text-base font-semibold text-white tracking-tight">{title}</h2>
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
          <Radio className="w-3 h-3 animate-pulse" />
          SYSTEM ONLINE
        </span>
      </div>

      <div className="flex items-center gap-4">
        {/* Terminal status */}
        <div className="hidden md:flex items-center gap-2 text-xs font-mono text-slate-400 bg-slate-900/60 px-3 py-1.5 rounded-lg border border-slate-800">
          <Terminal className="w-3.5 h-3.5 text-cyan-400" />
          <span>API: 127.0.0.1:8000</span>
        </div>

        {/* Alerts Bell */}
        <button
          onClick={onOpenAlerts}
          className="relative p-2 rounded-lg text-slate-400 hover:text-slate-200 hover:bg-slate-900 border border-slate-800 transition-colors"
        >
          <Bell className="w-4 h-4" />
          {unreadAlerts.length > 0 && (
            <span className="absolute -top-1 -right-1 w-4 h-4 rounded-full bg-red-500 text-[10px] font-bold text-white flex items-center justify-center animate-bounce">
              {unreadAlerts.length}
            </span>
          )}
        </button>

        {/* Security Role Pill */}
        <div className="flex items-center gap-2 pl-2 border-l border-slate-800">
          <div className="w-7 h-7 rounded-full bg-purple-500/20 border border-purple-500/40 text-purple-400 flex items-center justify-center font-bold text-xs">
            <Shield className="w-3.5 h-3.5" />
          </div>
          <div className="hidden lg:block text-left">
            <div className="text-xs font-semibold text-slate-200">Security Analyst</div>
            <div className="text-[10px] font-mono text-slate-500">RBAC: Tier 3 Full</div>
          </div>
        </div>
      </div>
    </header>
  );
};
