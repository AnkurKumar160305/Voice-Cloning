import React, { useState, useEffect } from 'react';
import {
  ScrollText,
  RefreshCw,
  Download,
  Terminal,
  Shield,
  Search,
} from 'lucide-react';
import { api } from '../services/api';

export const SecurityLogs: React.FC = () => {
  const [logs, setLogs] = useState<any[]>([]);
  const [searchTerm, setSearchTerm] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    loadLogs();
  }, []);

  const loadLogs = async () => {
    setLoading(true);
    try {
      const data = await api.getAuditLogs(100);
      setLogs(data.reverse());
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const filteredLogs = logs.filter((log) => {
    const raw = JSON.stringify(log).toLowerCase();
    return raw.includes(searchTerm.toLowerCase());
  });

  const downloadRawLogs = () => {
    const text = logs.map((l) => JSON.stringify(l)).join('\n');
    const blob = new Blob([text], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `voice_shield_audit_${new Date().toISOString().split('T')[0]}.log`;
    a.click();
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="p-6 rounded-2xl bg-[#111726]/80 border border-slate-800/80 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <span className="text-xs font-mono uppercase text-cyan-400 tracking-wider flex items-center gap-2">
            <ScrollText className="w-3.5 h-3.5" /> CYBERSECURITY SIEM AUDIT TRAIL
          </span>
          <h2 className="text-xl font-bold text-white mt-1">Structured Security Audit Events</h2>
          <p className="text-xs text-slate-400 mt-1 max-w-xl">
            Append-only compliance audit logs tracking all inference requests, risk violations, administrative overrides,
            and authentication decisions formatted for SIEM ingestion.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={loadLogs}
            disabled={loading}
            className="px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold flex items-center gap-2 border border-slate-700 transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            onClick={downloadRawLogs}
            className="px-3.5 py-2 rounded-lg bg-cyan-400 hover:bg-cyan-300 text-black text-xs font-bold flex items-center gap-2 transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            Export Log File
          </button>
        </div>
      </div>

      {/* Search Input */}
      <div className="relative">
        <Search className="w-4 h-4 text-slate-500 absolute left-3.5 top-3.5" />
        <input
          type="text"
          placeholder="Filter logs by action, IP address, severity, event type, or timestamp..."
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
          className="w-full bg-[#111726]/80 border border-slate-800 rounded-xl pl-10 pr-4 py-2.5 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
        />
      </div>

      {/* Terminal Log Console */}
      <div className="bg-[#0a0d14] border border-slate-800 rounded-xl p-4 font-mono text-xs overflow-x-auto max-h-[600px] space-y-2">
        <div className="flex items-center justify-between pb-3 border-b border-slate-800 text-[11px] text-slate-500">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-cyan-400" />
            <span>SIEM EVENT STREAM (STDOUT / JSON LOGS)</span>
          </div>
          <span>{filteredLogs.length} Records</span>
        </div>

        <div className="space-y-1.5 pt-2">
          {filteredLogs.map((log, index) => {
            const isThreat = log.risk_level === 'CRITICAL' || log.risk_level === 'HIGH';
            return (
              <div
                key={index}
                className={`p-2.5 rounded font-mono text-[11px] leading-relaxed transition-colors border ${
                  isThreat
                    ? 'bg-red-950/20 border-red-500/30 text-red-300'
                    : 'bg-slate-900/40 border-slate-800/80 text-slate-300 hover:bg-slate-900'
                }`}
              >
                <div className="flex items-center gap-3 text-slate-500 text-[10px] mb-1">
                  <span className="text-cyan-400 font-bold">{log.timestamp}</span>
                  <span className={`px-1.5 py-0.2 rounded font-bold ${
                    log.level === 'ERROR' ? 'bg-red-500 text-white' : 'bg-slate-800 text-slate-300'
                  }`}>
                    {log.level}
                  </span>
                  <span>LOGGER: {log.logger}</span>
                  {log.ip_address && <span className="text-purple-400">IP: {log.ip_address}</span>}
                  {log.risk_level && <span className="text-amber-400">RISK: {log.risk_level}</span>}
                </div>
                <div>{log.message}</div>
                {log.security_event && (
                  <div className="mt-1 text-[10px] text-slate-400 bg-black/40 p-1.5 rounded border border-slate-800/60">
                    EVENT: {log.security_event.event_type} • ACTION: {log.security_event.action} • DETAILS: {JSON.stringify(log.security_event.details)}
                  </div>
                )}
              </div>
            );
          })}
          {filteredLogs.length === 0 && (
            <div className="py-12 text-center text-slate-600">No logs found matching filter.</div>
          )}
        </div>
      </div>
    </div>
  );
};
