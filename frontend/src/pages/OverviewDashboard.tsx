import React, { useEffect, useState } from 'react';
import {
  Mic,
  ShieldCheck,
  ShieldAlert,
  Flame,
  Radio,
  Clock,
  ArrowRight,
  TrendingUp,
} from 'lucide-react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  PieChart,
  Pie,
  Cell,
} from 'recharts';
import { MetricCard } from '../components/MetricCard';
import { RiskBadge } from '../components/RiskBadge';
import { api } from '../services/api';
import { DashboardStats } from '../types';

interface OverviewDashboardProps {
  onNavigate: (page: string) => void;
}

export const OverviewDashboard: React.FC<OverviewDashboardProps> = ({ onNavigate }) => {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 5000);
    return () => clearInterval(interval);
  }, []);

  const loadData = async () => {
    try {
      const data = await api.getDashboardStats();
      setStats(data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const riskData = stats
    ? [
        { name: 'Low Risk', value: stats.risk_distribution.LOW || 0, color: '#10b981' },
        { name: 'Medium Risk', value: stats.risk_distribution.MEDIUM || 0, color: '#f59e0b' },
        { name: 'High Risk', value: stats.risk_distribution.HIGH || 0, color: '#f97316' },
        { name: 'Critical Attack', value: stats.risk_distribution.CRITICAL || 0, color: '#ef4444' },
      ]
    : [];

  const trendData = [
    { time: '00:00', genuine: 12, synthetic: 1 },
    { time: '04:00', genuine: 8, synthetic: 0 },
    { time: '08:00', genuine: 25, synthetic: 3 },
    { time: '12:00', genuine: 38, synthetic: 7 },
    { time: '16:00', genuine: 45, synthetic: 5 },
    { time: '20:00', genuine: 30, synthetic: 4 },
  ];

  return (
    <div className="space-y-6">
      {/* Top Banner & Quick Controls */}
      <div className="p-6 rounded-2xl bg-gradient-to-r from-cyan-950/40 via-purple-950/20 to-slate-900 border border-cyan-500/20 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <span className="text-xs font-mono text-cyan-400 uppercase tracking-widest flex items-center gap-2">
            <Radio className="w-3.5 h-3.5 animate-pulse text-cyan-400" /> ACTIVE DEFENSE STATUS: ARMED
          </span>
          <h2 className="text-xl font-bold text-white mt-1">Real-Time Voice Impersonation Defense Core</h2>
          <p className="text-xs text-slate-400 mt-1 max-w-xl">
            Multi-tier deep learning detection distinguishing authentic human vocal tracts from neural vocoders,
            diffusion clones, and synthetic TTS speech streams.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={() => onNavigate('live-detection')}
            className="px-4 py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-black font-semibold text-xs flex items-center gap-2 transition-all shadow-lg shadow-cyan-500/20"
          >
            <Mic className="w-4 h-4" />
            Launch Live Monitor
          </button>
          <button
            onClick={() => onNavigate('upload-analysis')}
            className="px-4 py-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold text-xs border border-slate-700 transition-all"
          >
            Scan Audio File
          </button>
        </div>
      </div>

      {/* Top Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Total Analyzed"
          value={stats?.overview.total_analyzed ?? 0}
          subValue="Recordings"
          icon={Radio}
          color="cyan"
        />
        <MetricCard
          title="Genuine Human"
          value={stats?.overview.genuine_count ?? 0}
          subValue="Bonafide Verified"
          icon={ShieldCheck}
          color="emerald"
        />
        <MetricCard
          title="Deepfakes Intercepted"
          value={stats?.overview.synthetic_count ?? 0}
          subValue={`${stats?.overview.synthetic_rate_pct ?? 0}% Detection Rate`}
          icon={ShieldAlert}
          color="red"
        />
        <MetricCard
          title="Logged Incidents"
          value={stats?.overview.attacks_logged ?? 0}
          subValue={`${stats?.overview.active_alerts_count ?? 0} Active Alerts`}
          icon={Flame}
          color="amber"
        />
      </div>

      {/* Charts Section */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Trend Area Chart */}
        <div className="lg:col-span-2 bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white">Detection & Attack Timeline</h3>
              <p className="text-xs text-slate-400">Temporal distribution of bonafide vs synthetic traffic</p>
            </div>
            <span className="text-xs font-mono text-cyan-400 flex items-center gap-1">
              <TrendingUp className="w-3.5 h-3.5" /> 24h Window
            </span>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={trendData}>
                <defs>
                  <linearGradient id="colorGenuine" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.4} />
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="colorSynthetic" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#ef4444" stopOpacity={0.4} />
                    <stop offset="95%" stopColor="#ef4444" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <XAxis dataKey="time" stroke="#475569" fontSize={11} />
                <YAxis stroke="#475569" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0a0d14', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                />
                <Area type="monotone" dataKey="genuine" stroke="#10b981" fillOpacity={1} fill="url(#colorGenuine)" />
                <Area type="monotone" dataKey="synthetic" stroke="#ef4444" fillOpacity={1} fill="url(#colorSynthetic)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Threat Distribution Pie */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-semibold text-white">Threat Level Distribution</h3>
            <p className="text-xs text-slate-400 mb-2">Automated risk policy classifications</p>
            <div className="h-44 flex items-center justify-center">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={riskData}
                    cx="50%"
                    cy="50%"
                    innerRadius={50}
                    outerRadius={70}
                    paddingAngle={4}
                    dataKey="value"
                  >
                    {riskData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0a0d14', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 pt-2 border-t border-slate-800/80 text-[11px] font-mono">
            {riskData.map((item) => (
              <div key={item.name} className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: item.color }}></span>
                <span className="text-slate-400">{item.name}:</span>
                <span className="text-white font-bold">{item.value}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Bottom Grid: Recent Attacks & Active AI Performance */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Recent Attack Log */}
        <div className="lg:col-span-2 bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white">Recent Attack Incidents</h3>
              <p className="text-xs text-slate-400">Latest intercepted synthetic impersonation events</p>
            </div>
            <button
              onClick={() => onNavigate('attacks')}
              className="text-xs text-cyan-400 hover:text-cyan-300 flex items-center gap-1 font-medium"
            >
              View Full Incident Intel <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-[11px] font-mono text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="pb-2">INCIDENT ID</th>
                  <th className="pb-2">TIMESTAMP</th>
                  <th className="pb-2">SEVERITY</th>
                  <th className="pb-2">THREAT SCORE</th>
                  <th className="pb-2">ACTION TAKEN</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/50">
                {stats?.recent_attacks && stats.recent_attacks.length > 0 ? (
                  stats.recent_attacks.slice(0, 5).map((atk) => (
                    <tr key={atk.incident_id} className="hover:bg-slate-900/40">
                      <td className="py-2.5 font-mono text-cyan-400">{atk.incident_id}</td>
                      <td className="py-2.5 text-slate-400 flex items-center gap-1">
                        <Clock className="w-3 h-3 text-slate-500" />
                        {new Date(atk.timestamp).toLocaleTimeString()}
                      </td>
                      <td className="py-2.5">
                        <RiskBadge level={atk.severity} />
                      </td>
                      <td className="py-2.5 font-mono font-bold text-slate-200">{atk.risk_score}%</td>
                      <td className="py-2.5">
                        <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-800 text-slate-300">
                          {atk.action_taken}
                        </span>
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={5} className="py-6 text-center text-slate-500">
                      No attack incidents recorded yet. System clean.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Model Performance Snapshot */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-white">Active Neural Model</h3>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
                PROD WEIGHTS
              </span>
            </div>
            <div className="p-3.5 rounded-lg bg-slate-900/80 border border-slate-800 mb-4">
              <div className="text-sm font-bold text-white">{stats?.active_model.model_name}</div>
              <div className="text-[11px] text-slate-400 font-mono mt-0.5">{stats?.active_model.model_id}</div>
            </div>

            <div className="space-y-3 font-mono text-xs">
              <div className="flex justify-between items-center py-1.5 border-b border-slate-800/60">
                <span className="text-slate-400">Test Accuracy</span>
                <span className="text-emerald-400 font-bold">
                  {((stats?.active_model.accuracy ?? 1.0) * 100).toFixed(1)}%
                </span>
              </div>
              <div className="flex justify-between items-center py-1.5 border-b border-slate-800/60">
                <span className="text-slate-400">Equal Error Rate (EER)</span>
                <span className="text-cyan-400 font-bold">
                  {((stats?.active_model.eer ?? 0.0) * 100).toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between items-center py-1.5 border-b border-slate-800/60">
                <span className="text-slate-400">F1-Score</span>
                <span className="text-purple-400 font-bold">
                  {(stats?.active_model.f1_score ?? 1.0).toFixed(4)}
                </span>
              </div>
              <div className="flex justify-between items-center py-1.5">
                <span className="text-slate-400">Latency Profile</span>
                <span className="text-amber-400 font-bold">~3.0 ms / chunk</span>
              </div>
            </div>
          </div>

          <button
            onClick={() => onNavigate('evaluation')}
            className="w-full mt-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold border border-slate-700 transition-colors"
          >
            Inspect 16 Academic Metrics
          </button>
        </div>
      </div>
    </div>
  );
};
