import React from 'react';
import {
  LayoutDashboard,
  Mic,
  UploadCloud,
  Activity,
  Cpu,
  BarChart3,
  GitCompare,
  ShieldAlert,
  ScrollText,
  Settings,
} from 'lucide-react';

interface SidebarProps {
  currentPage: string;
  onSelectPage: (page: string) => void;
  activeModelName?: string;
}

export const Sidebar: React.FC<SidebarProps> = ({ currentPage, onSelectPage, activeModelName }) => {
  const menuItems = [
    { id: 'dashboard', label: 'Overview Dashboard', icon: LayoutDashboard },
    { id: 'live-detection', label: 'Live Voice Detection', icon: Mic, badge: 'REAL-TIME' },
    { id: 'upload-analysis', label: 'Upload Audio Analysis', icon: UploadCloud },
    { id: 'forensics', label: 'Audio Forensics', icon: Activity },
    { id: 'training', label: 'Model Training', icon: Cpu },
    { id: 'evaluation', label: 'Model Evaluation', icon: BarChart3 },
    { id: 'comparison', label: 'Model Comparison', icon: GitCompare },
    { id: 'attacks', label: 'Attack Intelligence', icon: ShieldAlert },
    { id: 'logs', label: 'Security Logs', icon: ScrollText },
    { id: 'settings', label: 'Settings', icon: Settings },
  ];

  return (
    <aside className="w-64 bg-[#0a0d14] border-r border-slate-800/80 flex flex-col h-screen sticky top-0 shrink-0">
      {/* Brand */}
      <div className="p-5 border-b border-slate-800/80 flex items-center gap-3">
        <div className="w-9 h-9 rounded-lg bg-gradient-to-tr from-cyan-500 to-purple-600 flex items-center justify-center font-bold text-black shadow-lg shadow-cyan-500/20">
          VS
        </div>
        <div>
          <h1 className="font-bold tracking-tight text-white text-sm flex items-center gap-1.5">
            VoiceShield <span className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/10 text-cyan-400 border border-cyan-500/30">AI</span>
          </h1>
          <p className="text-[11px] text-slate-400 font-mono">Anti-Deepfake Engine</p>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
        {menuItems.map((item) => {
          const Icon = item.icon;
          const isActive = currentPage === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onSelectPage(item.id)}
              className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-xs font-medium transition-all ${
                isActive
                  ? 'bg-cyan-500/10 text-cyan-400 border border-cyan-500/30 shadow-sm shadow-cyan-500/10'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/80'
              }`}
            >
              <div className="flex items-center gap-3">
                <Icon className={`w-4 h-4 ${isActive ? 'text-cyan-400' : 'text-slate-400'}`} />
                <span>{item.label}</span>
              </div>
              {item.badge && (
                <span className="text-[9px] font-mono px-1.5 py-0.2 rounded bg-red-500/20 text-red-400 border border-red-500/30">
                  {item.badge}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Active Model Status Pill */}
      <div className="p-4 border-t border-slate-800/80 bg-[#111726]/40">
        <div className="text-[11px] uppercase font-mono text-slate-500 mb-1">Active AI Backbone</div>
        <div className="text-xs font-semibold text-slate-200 truncate flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
          <span className="truncate">{activeModelName || 'CNN + BiLSTM + Attention'}</span>
        </div>
      </div>
    </aside>
  );
};
