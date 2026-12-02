import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Activity,
  AlertCircle,
  Cpu,
  Database,
  Layers,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AttentionHeatmap } from '../components/AttentionHeatmap';
import { BlurText } from '../components/reactbits';
import { analyticsApi, trainingApi } from '../services/api';
import type { ModelAnalyticsResponse, TrainingJob } from '../types';

export const AnalyticsPage: React.FC = () => {
  const [viewTab, setViewTab] = useState<'analytics' | 'training'>('analytics');
  const [lang, setLang] = useState('hi');
  const [analytics, setAnalytics] = useState<ModelAnalyticsResponse | null>(null);
  const [selectedArch, setSelectedArch] = useState<'baseline' | 'bahdanau' | 'luong'>('bahdanau');
  const [selectedSampleIdx, setSelectedSampleIdx] = useState(0);
  const [compareIdx, setCompareIdx] = useState(0);
  const [loading, setLoading] = useState(true);

  // Training dashboard state
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [hasRunningJob, setHasRunningJob] = useState(false);
  const [experiments, setExperiments] = useState<
    Array<{
      language: string;
      language_name: string;
      architecture: string;
      corpus_bleu: number;
      bleu_1: number;
      bleu_2: number;
      best_train_loss: number;
      best_val_loss: number;
      epochs_completed: number;
      total_parameters: number;
      training_seconds: number;
      embedding_dim?: number;
      encoder_units?: number;
      batch_size?: number;
      learning_rate?: number;
    }>
  >([]);
  const [trainForm, setTrainForm] = useState({
    target_language: 'hi',
    architecture: 'bahdanau' as 'baseline' | 'bahdanau' | 'luong',
    epochs: 30,
    batch_size: 32,
    embedding_dim: 128,
    units: 192,
    learning_rate: 0.0015,
  });
  const [trainError, setTrainError] = useState<string | null>(null);
  const [startingTrain, setStartingTrain] = useState(false);

  const loadAnalytics = async (targetLang: string) => {
    setLoading(true);
    try {
      const res = await analyticsApi.getModelAnalytics(targetLang);
      setAnalytics(res);
      setSelectedSampleIdx(0);
      setCompareIdx(0);
      if (!res.architectures[selectedArch]?.trained) {
        const firstTrained = (['bahdanau', 'luong', 'baseline'] as const).find(
          (a) => res.architectures[a]?.trained
        );
        if (firstTrained) setSelectedArch(firstTrained);
      }
    } finally {
      setLoading(false);
    }
  };

  const loadTrainingDashboard = async () => {
    try {
      const [jobsRes, expRes] = await Promise.all([
        trainingApi.getJobs(),
        trainingApi.getExperiments(),
      ]);
      setJobs(jobsRes.jobs);
      setHasRunningJob(jobsRes.has_running_job);
      setExperiments(expRes.experiments);
    } catch {
      // ignore transient polling error
    }
  };

  useEffect(() => {
    loadAnalytics(lang);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lang]);

  useEffect(() => {
    loadTrainingDashboard();
  }, []);

  useEffect(() => {
    if (!hasRunningJob) return;
    const timer = setInterval(async () => {
      const jobsRes = await trainingApi.getJobs();
      setJobs(jobsRes.jobs);
      setHasRunningJob(jobsRes.has_running_job);
      if (!jobsRes.has_running_job) {
        loadTrainingDashboard();
        loadAnalytics(lang);
      }
    }, 2500);
    return () => clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasRunningJob, lang]);

  const handleStartTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    setTrainError(null);
    setStartingTrain(true);
    try {
      await trainingApi.startJob(trainForm);
      await loadTrainingDashboard();
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { error?: string } } })?.response?.data?.error ||
        'Failed to start training job.';
      setTrainError(msg);
    } finally {
      setStartingTrain(false);
    }
  };

  if (loading) {
    return (
      <div className="min-h-[50vh] flex items-center justify-center">
        <div className="h-10 w-10 rounded-full border-2 border-[#EF4444] border-t-[#F87171] animate-spin" />
      </div>
    );
  }

  const archData = analytics?.architectures[selectedArch];
  const comparisonRows = Object.entries(analytics?.comparison?.models || {}).map(([name, m]) => ({
    architecture: name.charAt(0).toUpperCase() + name.slice(1),
    corpus_bleu: m.corpus_bleu,
    bleu_1: m.bleu_1,
    best_val_loss: m.best_val_loss,
  }));

  const attentionSamples =
    (analytics?.architectures.bahdanau?.sample_translations?.length
      ? analytics.architectures.bahdanau.sample_translations
      : analytics?.architectures.luong?.sample_translations) || [];
  const activeSample = attentionSamples[selectedSampleIdx];
  const attentionCompareList = analytics?.attention_comparison || [];
  const activeCompare = attentionCompareList[compareIdx];

  const categoryRows = Object.entries(analytics?.dataset_stats?.categories || {}).map(
    ([category, count]) => ({ category, count })
  );
  const activeJob = jobs[0];

  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-[11px] font-mono uppercase tracking-widest text-[#F87171] mb-1">
            <Sparkles className="w-3.5 h-3.5" />
            <span>SacreBLEU & Attention Telemetry</span>
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
            <Activity className="w-7 h-7 text-[#F87171]" />
            AI Model Analytics & Training Studio
          </h1>
          <BlurText
            text="Train Seq2Seq architectures asynchronously, compare Bahdanau vs Luong attention, and inspect SacreBLEU results."
            className="text-sm text-[#9CA3AF] mt-1"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1 p-1 rounded-xl bg-[#090A0D] border border-white/10">
            <button
              type="button"
              onClick={() => setViewTab('analytics')}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                viewTab === 'analytics'
                  ? 'bg-gradient-to-r from-[#EF4444] to-[#DC2626] text-white shadow-glow'
                  : 'text-[#9CA3AF] hover:text-white'
              }`}
            >
              Evaluation & Attention
            </button>
            <button
              type="button"
              onClick={() => setViewTab('training')}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all flex items-center gap-1.5 ${
                viewTab === 'training'
                  ? 'bg-gradient-to-r from-[#EF4444] to-[#DC2626] text-white shadow-glow'
                  : 'text-[#9CA3AF] hover:text-white'
              }`}
            >
              <Sliders className="w-3.5 h-3.5" />
              Training Studio
              {hasRunningJob && (
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping" />
              )}
            </button>
          </div>

          <select
            value={lang}
            onChange={(e) => setLang(e.target.value)}
            aria-label="Analytics target language"
            className="rounded-xl bg-[#17191F] border border-white/15 px-3.5 py-2 text-xs text-white focus:outline-none focus:border-[#F87171]"
          >
            <option value="hi">English → Hindi (hi)</option>
            <option value="pa">English → Punjabi (pa)</option>
            <option value="bn">English → Bengali (bn)</option>
            <option value="ta">English → Tamil (ta)</option>
            <option value="te">English → Telugu (te)</option>
            <option value="mr">English → Marathi (mr)</option>
          </select>
        </div>
      </div>

      {viewTab === 'training' && (
        <div className="space-y-6">
          <div className="grid lg:grid-cols-12 gap-6">
            {/* Launch Training Form */}
            <form onSubmit={handleStartTraining} className="lg:col-span-5 glass-card p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-base font-semibold text-white flex items-center gap-2">
                  <Play className="w-4 h-4 text-[#F87171]" />
                  Start Background Training Job
                </h3>
                <span className="text-[11px] text-[#9CA3AF]">Async Worker</span>
              </div>

              {trainError && (
                <div className="rounded-xl border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-200">
                  {trainError}
                </div>
              )}

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div>
                  <label className="block text-[#9CA3AF] mb-1">Language</label>
                  <select
                    value={trainForm.target_language}
                    onChange={(e) =>
                      setTrainForm((f) => ({ ...f, target_language: e.target.value }))
                    }
                    className="w-full rounded-xl bg-[#101216] border border-white/15 px-3 py-2 text-white"
                  >
                    <option value="hi">Hindi (hi)</option>
                    <option value="pa">Punjabi (pa)</option>
                    <option value="bn">Bengali (bn)</option>
                    <option value="ta">Tamil (ta)</option>
                    <option value="te">Telugu (te)</option>
                    <option value="mr">Marathi (mr)</option>
                  </select>
                </div>

                <div>
                  <label className="block text-[#9CA3AF] mb-1">Architecture</label>
                  <select
                    value={trainForm.architecture}
                    onChange={(e) =>
                      setTrainForm((f) => ({
                        ...f,
                        architecture: e.target.value as 'baseline' | 'bahdanau' | 'luong',
                      }))
                    }
                    className="w-full rounded-xl bg-[#101216] border border-white/15 px-3 py-2 text-white"
                  >
                    <option value="baseline">Baseline Seq2Seq</option>
                    <option value="bahdanau">Bahdanau Attention</option>
                    <option value="luong">Luong Attention</option>
                  </select>
                </div>

                <div>
                  <label className="block text-[#9CA3AF] mb-1">Epochs (5–100)</label>
                  <input
                    type="number"
                    min={5}
                    max={100}
                    value={trainForm.epochs}
                    onChange={(e) =>
                      setTrainForm((f) => ({ ...f, epochs: Number(e.target.value) }))
                    }
                    className="w-full rounded-xl bg-[#101216] border border-white/15 px-3 py-2 text-white"
                  />
                </div>

                <div>
                  <label className="block text-[#9CA3AF] mb-1">Batch Size</label>
                  <input
                    type="number"
                    min={8}
                    max={128}
                    step={8}
                    value={trainForm.batch_size}
                    onChange={(e) =>
                      setTrainForm((f) => ({ ...f, batch_size: Number(e.target.value) }))
                    }
                    className="w-full rounded-xl bg-[#101216] border border-white/15 px-3 py-2 text-white"
                  />
                </div>

                <div>
                  <label className="block text-[#9CA3AF] mb-1">Embedding Dim</label>
                  <input
                    type="number"
                    min={32}
                    max={512}
                    step={32}
                    value={trainForm.embedding_dim}
                    onChange={(e) =>
                      setTrainForm((f) => ({ ...f, embedding_dim: Number(e.target.value) }))
                    }
                    className="w-full rounded-xl bg-[#101216] border border-white/15 px-3 py-2 text-white"
                  />
                </div>

                <div>
                  <label className="block text-[#9CA3AF] mb-1">LSTM Hidden Units</label>
                  <input
                    type="number"
                    min={64}
                    max={512}
                    step={32}
                    value={trainForm.units}
                    onChange={(e) =>
                      setTrainForm((f) => ({ ...f, units: Number(e.target.value) }))
                    }
                    className="w-full rounded-xl bg-[#101216] border border-white/15 px-3 py-2 text-white"
                  />
                </div>

                <div className="col-span-2">
                  <label className="block text-[#9CA3AF] mb-1">Learning Rate (Adam)</label>
                  <input
                    type="number"
                    min={0.0001}
                    max={0.01}
                    step={0.0001}
                    value={trainForm.learning_rate}
                    onChange={(e) =>
                      setTrainForm((f) => ({ ...f, learning_rate: Number(e.target.value) }))
                    }
                    className="w-full rounded-xl bg-[#101216] border border-white/15 px-3 py-2 text-white"
                  />
                </div>
              </div>

              <button
                type="submit"
                disabled={startingTrain || hasRunningJob}
                className="btn-primary w-full"
              >
                <Play className="w-4 h-4" />
                {hasRunningJob
                  ? 'Training Job In Progress...'
                  : startingTrain
                  ? 'Queuing...'
                  : 'Launch Training Job'}
              </button>
            </form>

            {/* Live Job Progress */}
            <div className="lg:col-span-7 glass-card p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-base font-semibold text-white">Live Job Progress & Loss</h3>
                <button
                  type="button"
                  onClick={loadTrainingDashboard}
                  className="btn-secondary !py-1.5 !px-3 text-xs"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  Refresh
                </button>
              </div>

              {activeJob ? (
                <div className="space-y-4">
                  <div className="rounded-xl bg-[#101216]/80 border border-white/10 p-4 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-white">
                        Job #{activeJob.job_id} • {activeJob.language_name} ({activeJob.architecture})
                      </span>
                      <span
                        className={`px-2.5 py-0.5 rounded-full font-medium capitalize ${
                          activeJob.status === 'completed'
                            ? 'bg-[#22C55E]/15 text-[#22C55E]'
                            : activeJob.status === 'failed'
                            ? 'bg-red-500/15 text-red-300'
                            : 'bg-[#EF4444]/20 text-[#F87171]'
                        }`}
                      >
                        {activeJob.status} ({activeJob.current_epoch}/{activeJob.total_epochs})
                      </span>
                    </div>

                    <div className="h-2.5 w-full rounded-full bg-white/10 overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-[#EF4444] to-[#F87171] transition-all"
                        style={{ width: `${activeJob.progress_pct}%` }}
                      />
                    </div>

                    {activeJob.latest_metrics?.loss !== undefined && (
                      <div className="flex flex-wrap gap-4 text-[11px] text-[#9CA3AF]">
                        <span>Train Loss: {activeJob.latest_metrics.loss?.toFixed(4)}</span>
                        <span>Val Loss: {activeJob.latest_metrics.val_loss?.toFixed(4)}</span>
                      </div>
                    )}
                    {activeJob.error && <p className="text-xs text-red-300">{activeJob.error}</p>}
                  </div>

                  {activeJob.epoch_history.length > 0 && (
                    <div className="h-48">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={activeJob.epoch_history}>
                          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                          <XAxis dataKey="epoch" stroke="#9CA3AF" fontSize={11} />
                          <YAxis stroke="#9CA3AF" fontSize={11} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: '#14161C',
                              border: '1px solid rgba(255,255,255,0.1)',
                              borderRadius: '12px',
                            }}
                          />
                          <Line type="monotone" dataKey="loss" stroke="#EF4444" dot={false} />
                          <Line type="monotone" dataKey="val_loss" stroke="#D1D5DB" dot={false} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>
              ) : (
                <div className="h-56 flex items-center justify-center text-sm text-[#9CA3AF] text-center">
                  No background training jobs started in this session yet. Configure hyperparameters on
                  the left and launch a job.
                </div>
              )}
            </div>
          </div>

          {/* All Trained Experiments Summary Table */}
          <div className="glass-card p-6 overflow-hidden">
            <h3 className="text-base font-semibold text-white mb-4">
              Trained Model Checkpoints & Hyperparameter Registry
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-[#9CA3AF] border-b border-white/10">
                  <tr>
                    <th className="pb-2.5 pr-3">Language</th>
                    <th className="pb-2.5 pr-3">Architecture</th>
                    <th className="pb-2.5 pr-3">Params</th>
                    <th className="pb-2.5 pr-3">Emb / LSTM</th>
                    <th className="pb-2.5 pr-3">Batch / LR</th>
                    <th className="pb-2.5 pr-3">Epochs</th>
                    <th className="pb-2.5 pr-3">Val Loss</th>
                    <th className="pb-2.5 pr-3">Corpus BLEU</th>
                    <th className="pb-2.5 pr-3">BLEU-1</th>
                    <th className="pb-2.5">Train Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {experiments.map((exp, idx) => (
                    <tr key={`${exp.language}-${exp.architecture}-${idx}`}>
                      <td className="py-2.5 pr-3 text-white font-medium">{exp.language_name}</td>
                      <td className="py-2.5 pr-3 uppercase font-mono text-[#F87171]">
                        {exp.architecture}
                      </td>
                      <td className="py-2.5 pr-3 text-[#D1D5DB]">
                        {exp.total_parameters?.toLocaleString()}
                      </td>
                      <td className="py-2.5 pr-3 text-[#D1D5DB]">
                        {exp.embedding_dim ?? 128} / {exp.encoder_units ?? 192}
                      </td>
                      <td className="py-2.5 pr-3 text-[#D1D5DB]">
                        {exp.batch_size ?? 32} / {exp.learning_rate ?? 0.0015}
                      </td>
                      <td className="py-2.5 pr-3 text-[#D1D5DB]">{exp.epochs_completed}</td>
                      <td className="py-2.5 pr-3 text-[#D1D5DB]">{exp.best_val_loss?.toFixed(4)}</td>
                      <td className="py-2.5 pr-3 font-semibold text-[#22C55E]">{exp.corpus_bleu}</td>
                      <td className="py-2.5 pr-3 text-white">{exp.bleu_1}</td>
                      <td className="py-2.5 text-[#9CA3AF]">{exp.training_seconds}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {viewTab === 'analytics' &&
        (!analytics?.trained_available ? (
          <div className="glass-card p-8 border-amber-500/40 flex items-start gap-4">
            <AlertCircle className="w-6 h-6 text-amber-400 shrink-0 mt-0.5" />
            <div className="space-y-2">
              <h3 className="text-lg font-bold text-white">
                Training Required for {analytics?.language_name}
              </h3>
              <p className="text-sm text-[#9CA3AF]">
                No trained Seq2Seq checkpoints or SacreBLEU evaluation logs exist yet for{' '}
                <strong>{analytics?.language_name}</strong>. Switch to the{' '}
                <strong>Model Training Dashboard</strong> tab to train a model on the processed splits.
              </p>
            </div>
          </div>
        ) : (
          <>
            {/* Summary Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="glass-card p-5">
                <div className="text-xs text-[#9CA3AF] flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-[#F87171]" />
                  Corpus BLEU ({selectedArch})
                </div>
                <div className="text-3xl font-bold text-white mt-1">
                  {archData?.evaluation?.corpus_bleu ?? 'N/A'}
                </div>
                <div className="text-[11px] text-[#9CA3AF] mt-1">
                  BLEU-1: {archData?.evaluation?.bleu_1 ?? '—'} • Test pairs:{' '}
                  {archData?.evaluation?.test_samples ?? '—'}
                </div>
              </div>

              <div className="glass-card p-5">
                <div className="text-xs text-[#9CA3AF] flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-[#EF4444]" />
                  Best Validation Loss
                </div>
                <div className="text-3xl font-bold text-white mt-1">
                  {archData?.metadata?.best_val_loss?.toFixed(4) ?? '—'}
                </div>
                <div className="text-[11px] text-[#9CA3AF] mt-1">
                  Epoch {archData?.metadata?.best_epoch ?? '—'} /{' '}
                  {archData?.metadata?.epochs_completed ?? '—'} • Time:{' '}
                  {archData?.metadata?.training_seconds ?? '—'}s
                </div>
              </div>

              <div className="glass-card p-5">
                <div className="text-xs text-[#9CA3AF] flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5 text-[#22C55E]" />
                  Architecture & Params
                </div>
                <div className="text-3xl font-bold text-white mt-1">
                  {archData?.metadata?.total_parameters?.toLocaleString() ?? '—'}
                </div>
                <div className="text-[11px] text-[#9CA3AF] mt-1">
                  Emb {archData?.metadata?.embedding_dim ?? 128} • LSTM{' '}
                  {archData?.metadata?.encoder_units ?? 192} • BS{' '}
                  {archData?.metadata?.batch_size ?? 32}
                </div>
              </div>

              <div className="glass-card p-5">
                <div className="text-xs text-[#9CA3AF] flex items-center gap-1.5">
                  <Database className="w-3.5 h-3.5 text-amber-400" />
                  Verified Corpus Pairs
                </div>
                <div className="text-3xl font-bold text-white mt-1">
                  {analytics.dataset_stats?.total_verified_pairs ?? '—'}
                </div>
                <div className="text-[11px] text-[#9CA3AF] mt-1">
                  Train {analytics.dataset_stats?.train_pairs ?? '—'} / Val{' '}
                  {analytics.dataset_stats?.validation_pairs ?? '—'} / Test{' '}
                  {analytics.dataset_stats?.test_pairs ?? '—'}
                </div>
              </div>
            </div>

            {/* Architecture Selector Tabs */}
            <div className="flex flex-wrap items-center gap-2">
              {(['baseline', 'bahdanau', 'luong'] as const).map((arch) => {
                const trained = analytics.architectures[arch]?.trained;
                return (
                  <button
                    key={arch}
                    type="button"
                    disabled={!trained}
                    onClick={() => setSelectedArch(arch)}
                    className={`px-4 py-2 rounded-xl text-xs font-semibold transition-all disabled:opacity-40 ${
                      selectedArch === arch
                        ? 'bg-[#EF4444] text-white shadow-glow'
                        : 'bg-[#1E2129] text-[#D1D5DB] border border-white/10 hover:border-white/25'
                    }`}
                  >
                    {arch === 'baseline'
                      ? 'Seq2Seq Baseline (No Attention)'
                      : arch === 'bahdanau'
                      ? 'Seq2Seq + Bahdanau Attention'
                      : 'Seq2Seq + Luong Attention'}
                  </button>
                );
              })}
            </div>

            {/* Loss Curve + Model Comparison */}
            <div className="grid lg:grid-cols-2 gap-6">
              <div className="glass-card p-6">
                <h3 className="text-base font-semibold text-white mb-4">
                  Training vs Validation Loss ({selectedArch})
                </h3>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={archData?.epochs_series || []}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                      <XAxis dataKey="epoch" stroke="#9CA3AF" fontSize={12} />
                      <YAxis stroke="#9CA3AF" fontSize={12} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#14161C',
                          border: '1px solid rgba(255,255,255,0.1)',
                          borderRadius: '12px',
                        }}
                      />
                      <Legend />
                      <Line
                        type="monotone"
                        dataKey="loss"
                        name="Train Loss"
                        stroke="#EF4444"
                        strokeWidth={2}
                        dot={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="val_loss"
                        name="Validation Loss"
                        stroke="#D1D5DB"
                        strokeWidth={2}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="glass-card p-6">
                <h3 className="text-base font-semibold text-white mb-4">
                  Architecture Comparison (SacreBLEU on Test Set)
                </h3>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={comparisonRows}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                      <XAxis dataKey="architecture" stroke="#9CA3AF" fontSize={12} />
                      <YAxis stroke="#9CA3AF" fontSize={12} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#14161C',
                          border: '1px solid rgba(255,255,255,0.1)',
                          borderRadius: '12px',
                        }}
                      />
                      <Legend />
                      <Bar dataKey="corpus_bleu" name="Corpus BLEU" fill="#EF4444" radius={[6, 6, 0, 0]} />
                      <Bar dataKey="bleu_1" name="BLEU-1 Precision" fill="#F87171" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Side-by-Side Bahdanau vs Luong Attention Comparison */}
            {attentionCompareList.length > 0 && activeCompare ? (
              <div className="glass-card p-6 space-y-5">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div>
                    <h3 className="text-base font-semibold text-white">
                      Bahdanau vs Luong Attention Alignment Comparison
                    </h3>
                    <p className="text-xs text-[#9CA3AF]">
                      Compare genuine additive (Bahdanau) and multiplicative (Luong) attention matrices on identical test inputs.
                    </p>
                  </div>
                  <select
                    value={compareIdx}
                    onChange={(e) => setCompareIdx(Number(e.target.value))}
                    className="rounded-xl bg-[#101216] border border-white/15 px-3 py-2 text-xs text-white max-w-md"
                  >
                    {attentionCompareList.map((s, idx) => (
                      <option key={idx} value={idx}>
                        {s.english}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="grid sm:grid-cols-2 gap-3 text-xs rounded-xl bg-[#101216]/80 border border-white/10 p-4">
                  <div>
                    <span className="text-[#9CA3AF]">English Input:</span>
                    <p className="text-white font-medium mt-0.5">{activeCompare.english}</p>
                  </div>
                  <div>
                    <span className="text-[#9CA3AF]">Ground Truth Reference:</span>
                    <p className="text-[#22C55E] font-medium mt-0.5">{activeCompare.reference}</p>
                  </div>
                </div>

                <div className="grid xl:grid-cols-2 gap-6">
                  <AttentionHeatmap
                    sourceTokens={activeCompare.bahdanau.source_tokens}
                    targetTokens={activeCompare.bahdanau.target_tokens}
                    attentionMatrix={activeCompare.bahdanau.attention_matrix}
                    title={`Bahdanau (Additive) → "${activeCompare.bahdanau.predicted}"`}
                  />
                  <AttentionHeatmap
                    sourceTokens={activeCompare.luong.source_tokens}
                    targetTokens={activeCompare.luong.target_tokens}
                    attentionMatrix={activeCompare.luong.attention_matrix}
                    title={`Luong (Multiplicative) → "${activeCompare.luong.predicted}"`}
                  />
                </div>
              </div>
            ) : (
              attentionSamples.length > 0 &&
              activeSample && (
                <div className="glass-card p-6 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <h3 className="text-base font-semibold text-white">
                      Real Attention Weight Visualization
                    </h3>
                    <select
                      value={selectedSampleIdx}
                      onChange={(e) => setSelectedSampleIdx(Number(e.target.value))}
                      className="rounded-xl bg-[#101216] border border-white/15 px-3 py-2 text-xs text-white max-w-md"
                    >
                      {attentionSamples.map((s, idx) => (
                        <option key={idx} value={idx}>
                          {s.english}
                        </option>
                      ))}
                    </select>
                  </div>

                  <AttentionHeatmap
                    sourceTokens={activeSample.source_tokens}
                    targetTokens={activeSample.target_tokens}
                    attentionMatrix={activeSample.attention_matrix}
                  />
                </div>
              )
            )}

            {/* Dataset Category Breakdown + Test Sample Table */}
            <div className="grid lg:grid-cols-12 gap-6">
              <div className="lg:col-span-5 glass-card p-6">
                <h3 className="text-base font-semibold text-white mb-4">
                  Dataset Category Breakdown
                </h3>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={categoryRows} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                      <XAxis type="number" stroke="#9CA3AF" fontSize={11} />
                      <YAxis dataKey="category" type="category" width={120} stroke="#9CA3AF" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#14161C',
                          border: '1px solid rgba(255,255,255,0.1)',
                          borderRadius: '12px',
                        }}
                      />
                      <Bar dataKey="count" fill="#EF4444" radius={[0, 6, 6, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="lg:col-span-7 glass-card p-6 overflow-hidden">
                <h3 className="text-base font-semibold text-white mb-4">
                  Held-Out Test Translations ({selectedArch})
                </h3>
                <div className="overflow-x-auto max-h-72 overflow-y-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="text-[#9CA3AF] border-b border-white/10">
                      <tr>
                        <th className="pb-2 pr-3">English</th>
                        <th className="pb-2 pr-3">Reference</th>
                        <th className="pb-2 pr-3">Predicted</th>
                        <th className="pb-2">Category</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/5">
                      {(archData?.sample_translations || []).map((row, idx) => (
                        <tr key={idx}>
                          <td className="py-2.5 pr-3 text-[#D1D5DB]">{row.english}</td>
                          <td className="py-2.5 pr-3 text-[#22C55E]">{row.reference}</td>
                          <td className="py-2.5 pr-3 text-white font-medium">{row.predicted}</td>
                          <td className="py-2.5 text-[#9CA3AF]">{row.category}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </>
        ))}
    </motion.div>
  );
};
