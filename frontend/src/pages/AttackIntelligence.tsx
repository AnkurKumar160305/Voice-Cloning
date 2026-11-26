import React, { useState, useEffect } from 'react';
import {
  ShieldAlert,
  Flame,
  Clock,
  Filter,
  CheckCircle,
  AlertTriangle,
  Search,
  ExternalLink,
} from 'lucide-react';
import { api } from '../services/api';
import { AttackIncident, RiskLevel } from '../types';
import { RiskBadge } from '../components/RiskBadge';

export const AttackIntelligence: React.FC = () => {
  const [attacks, setAttacks] = useState<AttackIncident[]>([]);
  const [selectedSeverity, setSelectedSeverity] = useState<string>('ALL');
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedIncident, setSelectedIncident] = useState<AttackIncident | null>(null);

  useEffect(() => {
    loadAttacks();
  }, [selectedSeverity]);

  const loadAttacks = async () => {
    try {
      const data = await api.getAttacks(50, selectedSeverity === 'ALL' ? undefined : selectedSeverity);
      setAttacks(data);
      if (data.length > 0 && !selectedIncident) {
        setSelectedIncident(data[0]);
      }
    } catch (e) {
      console.error(e);
    }
  };

  const handleStatusChange = async (incidentId: string, newStatus: string) => {
    try {
      await api.updateIncidentStatus(incidentId, newStatus, 'Status updated by analyst via dashboard');
      setAttacks((prev) =>
        prev.map((a) => (a.incident_id === incidentId ? { ...a, status: newStatus as any } : a))
      );
      if (selectedIncident && selectedIncident.incident_id === incidentId) {
        setSelectedIncident((prev) => (prev ? { ...prev, status: newStatus as any } : null));
      }
    } catch (e) {
      console.error(e);
    }
  };

  const filteredAttacks = attacks.filter((atk) =>
    atk.incident_id.toLowerCase().includes(searchTerm.toLowerCase()) ||
    atk.claimed_identity.toLowerCase().includes(searchTerm.toLowerCase()) ||
    atk.client_ip.toLowerCase().includes(searchTerm.toLowerCase())
  );

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="p-6 rounded-2xl bg-[#111726]/80 border border-slate-800/80 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <span className="text-xs font-mono uppercase text-red-400 tracking-wider flex items-center gap-2">
            <Flame className="w-3.5 h-3.5" /> ATTACK THREAT INTELLIGENCE & INCIDENT LOG
          </span>
          <h2 className="text-xl font-bold text-white mt-1">Voice Cloning Impersonation Attack Registry</h2>
          <p className="text-xs text-slate-400 mt-1 max-w-xl">
            SIEM incident logs of intercepted synthetic voice attacks, high-risk authentication holds,
            and unauthorized voice impersonation attempts.
          </p>
        </div>

        {/* Filters */}
        <div className="flex items-center gap-3">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-3" />
            <input
              type="text"
              placeholder="Search ID, IP, user..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-lg pl-8 pr-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
            />
          </div>

          <select
            value={selectedSeverity}
            onChange={(e) => setSelectedSeverity(e.target.value)}
            className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
          >
            <option value="ALL">All Severities</option>
            <option value="CRITICAL">Critical Threats</option>
            <option value="HIGH">High Risk</option>
            <option value="MEDIUM">Medium Suspicion</option>
          </select>
        </div>
      </div>

      {/* Main Grid: Incident List & Detail Viewer */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Incident List */}
        <div className="lg:col-span-2 bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="text-[11px] text-slate-400 border-b border-slate-800">
              <tr>
                <th className="pb-3">INCIDENT ID</th>
                <th className="pb-3">TIMESTAMP</th>
                <th className="pb-3">SEVERITY</th>
                <th className="pb-3">CLAIMED TARGET</th>
                <th className="pb-3">STATUS</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {filteredAttacks.map((atk) => (
                <tr
                  key={atk.incident_id}
                  onClick={() => setSelectedIncident(atk)}
                  className={`cursor-pointer hover:bg-slate-900/60 ${
                    selectedIncident?.incident_id === atk.incident_id ? 'bg-cyan-500/10' : ''
                  }`}
                >
                  <td className="py-3 font-bold text-cyan-400">{atk.incident_id}</td>
                  <td className="py-3 text-slate-400">{new Date(atk.timestamp).toLocaleString()}</td>
                  <td className="py-3">
                    <RiskBadge level={atk.severity} score={atk.risk_score} />
                  </td>
                  <td className="py-3 text-white truncate max-w-[120px]">{atk.claimed_identity}</td>
                  <td className="py-3">
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                        atk.status === 'MITIGATED'
                          ? 'bg-emerald-500/10 text-emerald-400'
                          : atk.status === 'UNDER_REVIEW'
                          ? 'bg-amber-500/10 text-amber-400'
                          : 'bg-red-500/10 text-red-400'
                      }`}
                    >
                      {atk.status}
                    </span>
                  </td>
                </tr>
              ))}
              {filteredAttacks.length === 0 && (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-slate-500">
                    No matching attack incidents found.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Incident Detail Drawer */}
        <div className="bg-[#111726]/80 border border-slate-800/80 rounded-xl p-5 space-y-4">
          <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300">
            INCIDENT FORENSIC DOSSIER
          </h3>

          {selectedIncident ? (
            <div className="space-y-4 text-xs font-mono">
              <div className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-1.5">
                <div className="flex justify-between items-center">
                  <span className="text-slate-500">INCIDENT ID:</span>
                  <span className="font-bold text-cyan-400">{selectedIncident.incident_id}</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-500">SEVERITY LEVEL:</span>
                  <RiskBadge level={selectedIncident.severity} score={selectedIncident.risk_score} />
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-500">ACTION TAKEN:</span>
                  <span className="text-red-400 font-bold">{selectedIncident.action_taken}</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-500">SOURCE IP:</span>
                  <span className="text-slate-200">{selectedIncident.client_ip}</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-500">TARGET CLAIM:</span>
                  <span className="text-white font-bold">{selectedIncident.claimed_identity}</span>
                </div>
              </div>

              {/* Risk Factors */}
              <div>
                <span className="text-[11px] text-slate-400 uppercase font-bold block mb-1">
                  Triggered Threat Factors:
                </span>
                <ul className="space-y-1">
                  {selectedIncident.risk_factors && selectedIncident.risk_factors.length > 0 ? (
                    selectedIncident.risk_factors.map((rf, idx) => (
                      <li key={idx} className="p-2 rounded bg-red-950/20 border border-red-500/20 text-red-300 text-[11px]">
                        • {rf}
                      </li>
                    ))
                  ) : (
                    <li className="text-slate-500 text-[11px]">Neural model probability threshold breach (&gt;85%).</li>
                  )}
                </ul>
              </div>

              {/* Status Manager Controls */}
              <div className="pt-3 border-t border-slate-800 space-y-2">
                <span className="text-[11px] text-slate-400 uppercase font-bold block">Update Incident Status:</span>
                <div className="grid grid-cols-3 gap-2">
                  <button
                    onClick={() => handleStatusChange(selectedIncident.incident_id, 'UNDER_REVIEW')}
                    className="py-1.5 rounded bg-amber-500/20 hover:bg-amber-500/30 text-amber-300 font-bold text-[10px] border border-amber-500/30"
                  >
                    INVESTIGATE
                  </button>
                  <button
                    onClick={() => handleStatusChange(selectedIncident.incident_id, 'MITIGATED')}
                    className="py-1.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 font-bold text-[10px] border border-emerald-500/30"
                  >
                    MITIGATE
                  </button>
                  <button
                    onClick={() => handleStatusChange(selectedIncident.incident_id, 'FALSE_POSITIVE')}
                    className="py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-[10px] border border-slate-700"
                  >
                    DISMISS
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="py-12 text-center text-slate-500 text-xs">Select an incident to view details.</div>
          )}
        </div>
      </div>
    </div>
  );
};
