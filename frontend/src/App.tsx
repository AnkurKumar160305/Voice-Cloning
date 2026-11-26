import React, { useState, useEffect } from 'react';
import { Sidebar } from './components/Sidebar';
import { Header } from './components/Header';
import { OverviewDashboard } from './pages/OverviewDashboard';
import { LiveDetection } from './pages/LiveDetection';
import { UploadAnalysis } from './pages/UploadAnalysis';
import { AudioForensics } from './pages/AudioForensics';
import { ModelTraining } from './pages/ModelTraining';
import { ModelEvaluation } from './pages/ModelEvaluation';
import { ModelComparison } from './pages/ModelComparison';
import { AttackIntelligence } from './pages/AttackIntelligence';
import { SecurityLogs } from './pages/SecurityLogs';
import { Settings } from './pages/Settings';
import { api } from './services/api';
import { SecurityAlert } from './types';

export const App: React.FC = () => {
  const [currentPage, setCurrentPage] = useState<string>('dashboard');
  const [alerts, setAlerts] = useState<SecurityAlert[]>([]);
  const [activeModelName, setActiveModelName] = useState<string>('CNN + BiLSTM + Attention');

  useEffect(() => {
    loadAlertsAndModel();
    const interval = setInterval(loadAlertsAndModel, 6000);
    return () => clearInterval(interval);
  }, []);

  const loadAlertsAndModel = async () => {
    try {
      const [alertList, modelData] = await Promise.all([
        api.getAlerts().catch(() => []),
        api.getModels().catch(() => ({ active_model: '', models: [] })),
      ]);
      setAlerts(alertList);
      const activeObj = modelData.models.find((m: any) => m.model_id === modelData.active_model);
      if (activeObj) {
        setActiveModelName(activeObj.name);
      }
    } catch (e) {
      console.error(e);
    }
  };

  const getPageTitle = () => {
    switch (currentPage) {
      case 'dashboard':
        return 'Overview Dashboard';
      case 'live-detection':
        return 'Live Microphone Detection';
      case 'upload-analysis':
        return 'Upload Audio Analysis';
      case 'forensics':
        return 'Audio Acoustic Forensics';
      case 'training':
        return 'Neural Model Training';
      case 'evaluation':
        return '16-Metric Academic Evaluation';
      case 'comparison':
        return 'Architecture Benchmark Comparison';
      case 'attacks':
        return 'Attack Threat Intelligence';
      case 'logs':
        return 'Security SIEM Logs';
      case 'settings':
        return 'System & Policy Settings';
      default:
        return 'VoiceShield AI Defense Console';
    }
  };

  return (
    <div className="flex min-h-screen bg-[#0a0d14] text-slate-100 font-sans">
      <Sidebar
        currentPage={currentPage}
        onSelectPage={(page) => setCurrentPage(page)}
        activeModelName={activeModelName}
      />
      <div className="flex-1 flex flex-col min-w-0">
        <Header
          alerts={alerts}
          title={getPageTitle()}
          onOpenAlerts={() => setCurrentPage('attacks')}
        />
        <main className="flex-1 p-6 lg:p-8 overflow-y-auto">
          {currentPage === 'dashboard' && <OverviewDashboard onNavigate={(p) => setCurrentPage(p)} />}
          {currentPage === 'live-detection' && <LiveDetection />}
          {currentPage === 'upload-analysis' && <UploadAnalysis />}
          {currentPage === 'forensics' && <AudioForensics />}
          {currentPage === 'training' && <ModelTraining />}
          {currentPage === 'evaluation' && <ModelEvaluation />}
          {currentPage === 'comparison' && <ModelComparison />}
          {currentPage === 'attacks' && <AttackIntelligence />}
          {currentPage === 'logs' && <SecurityLogs />}
          {currentPage === 'settings' && <Settings />}
        </main>
      </div>
    </div>
  );
};

export default App;
