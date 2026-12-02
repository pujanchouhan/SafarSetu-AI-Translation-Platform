import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Activity,
  ArrowRight,
  Bookmark,
  Globe2,
  Languages,
  Mic,
  Send,
  ShieldAlert,
  Sparkles,
  Volume2,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BlurText, CountUp, SpotlightCard } from '../components/reactbits';
import { useAuth } from '../context/AuthContext';
import { useSpeech } from '../hooks/useSpeech';
import { analyticsApi, phrasebookApi, translationApi } from '../services/api';
import type { DashboardStatsResponse, LanguageMeta, PhraseItem, TranslationResponse } from '../types';

export const DashboardPage: React.FC = () => {
  const { user } = useAuth();
  const speech = useSpeech();
  const [stats, setStats] = useState<DashboardStatsResponse | null>(null);
  const [popularPhrases, setPopularPhrases] = useState<PhraseItem[]>([]);
  const [languages, setLanguages] = useState<LanguageMeta[]>([]);
  const [loading, setLoading] = useState(true);

  const [quickText, setQuickText] = useState('Where is the railway station?');
  const [quickLang, setQuickLang] = useState(() => localStorage.getItem('safarsetu_pref_lang') || 'hi');
  const [quickResult, setQuickResult] = useState<TranslationResponse | null>(null);
  const [quickLoading, setQuickLoading] = useState(false);

  const loadDashboard = async () => {
    try {
      const [dash, pb, langRes] = await Promise.all([
        analyticsApi.getDashboard(),
        phrasebookApi.list(),
        translationApi.getLanguages(),
      ]);
      setStats(dash);
      setPopularPhrases(pb.phrases.slice(0, 5));
      setLanguages(langRes.languages);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDashboard();
  }, []);

  const handleQuickTranslate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!quickText.trim()) return;
    setQuickLoading(true);
    try {
      const res = await translationApi.translate({
        text: quickText,
        target_language: quickLang,
        model: 'auto',
      });
      setQuickResult(res);
      loadDashboard();
    } finally {
      setQuickLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[55vh]">
        <div className="flex flex-col items-center gap-3">
          <div className="h-10 w-10 rounded-full border-2 border-[#EF4444] border-t-[#F87171] animate-spin" />
          <span className="text-xs font-mono text-[#9CA3AF]">Loading travel workspace...</span>
        </div>
      </div>
    );
  }

  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      {/* Welcome Header */}
      <div className="glass-card glow-border p-6 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-[11px] font-mono uppercase tracking-widest text-[#F87171] mb-1">
            <Sparkles className="w-3.5 h-3.5" />
            <span>SafarSetu Command Center</span>
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">
            Welcome back, {user?.username}
          </h1>
          <BlurText
            text="Real-time overview of your translations, saved phrases, neural models, and emergency tools."
            className="text-sm text-[#9CA3AF] mt-1"
          />
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <Link to="/voice" className="btn-secondary">
            <Mic className="w-4 h-4 text-[#F87171]" />
            Voice Translator
          </Link>
          <Link to="/emergency" className="btn-secondary !border-red-500/35 text-red-200 hover:bg-red-500/15">
            <ShieldAlert className="w-4 h-4 text-red-400" />
            Emergency SOS
          </Link>
          <Link to="/translator" className="btn-primary">
            <Languages className="w-4 h-4" />
            Full Translator
          </Link>
        </div>
      </div>

      {/* Stat Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          {
            label: 'Total Translations',
            value: stats?.total_translations ?? 0,
            icon: Languages,
            accent: 'text-[#FCA5A5] bg-[#EF4444]/15 border-[#EF4444]/30',
          },
          {
            label: 'Supported Languages',
            value: stats?.supported_languages_count ?? 6,
            icon: Globe2,
            accent: 'text-[#F87171] bg-[#F87171]/15 border-[#F87171]/30',
          },
          {
            label: 'Saved Phrases',
            value: stats?.saved_phrases_count ?? 0,
            icon: Bookmark,
            accent: 'text-[#22C55E] bg-[#22C55E]/15 border-[#22C55E]/30',
          },
          {
            label: 'Recent Activity',
            value: stats?.recent_activity_count ?? 0,
            icon: Activity,
            accent: 'text-[#D4D4D8] bg-[#EF4444]/15 border-[#EF4444]/30',
          },
        ].map((card) => {
          const Icon = card.icon;
          return (
            <SpotlightCard key={card.label} className="p-5">
              <div className="flex items-center justify-between">
                <div>
                  <div className="text-xs font-medium text-[#9CA3AF]">{card.label}</div>
                  <div className="text-3xl font-bold font-display text-white mt-1.5">
                    <CountUp to={card.value} />
                  </div>
                </div>
                <div className={`w-11 h-11 rounded-xl border flex items-center justify-center ${card.accent}`}>
                  <Icon className="w-5 h-5" />
                </div>
              </div>
            </SpotlightCard>
          );
        })}
      </div>

      {/* Quick Translation Widget + Voice & Emergency Shortcuts */}
      <div className="grid lg:grid-cols-12 gap-6">
        <SpotlightCard className="lg:col-span-7 p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-[#F87171]" />
              Quick Translation Widget
            </h3>
            <Link to="/translator" className="text-xs text-[#F87171] hover:underline">
              Open Dual Workspace →
            </Link>
          </div>

          <form onSubmit={handleQuickTranslate} className="space-y-3">
            <div className="flex flex-col sm:flex-row gap-2.5">
              <input
                type="text"
                value={quickText}
                onChange={(e) => setQuickText(e.target.value)}
                placeholder="Type an English travel phrase..."
                className="flex-1 rounded-xl bg-[#090A0D] border border-white/15 px-4 py-2.5 text-sm text-white focus:outline-none focus:border-[#F87171]"
              />
              <select
                value={quickLang}
                onChange={(e) => setQuickLang(e.target.value)}
                className="rounded-xl bg-[#090A0D] border border-white/15 px-3 py-2.5 text-sm text-white focus:outline-none focus:border-[#F87171]"
              >
                {(languages.length
                  ? languages
                  : [
                      { code: 'hi', name: 'Hindi' },
                      { code: 'pa', name: 'Punjabi' },
                      { code: 'bn', name: 'Bengali' },
                      { code: 'ta', name: 'Tamil' },
                      { code: 'te', name: 'Telugu' },
                      { code: 'mr', name: 'Marathi' },
                    ]
                ).map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.name}
                  </option>
                ))}
              </select>
              <button type="submit" disabled={quickLoading} className="btn-primary">
                <Send className="w-4 h-4" />
                {quickLoading ? '...' : 'Translate'}
              </button>
            </div>
          </form>

          {speech.speechError && (
            <div role="alert" className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
              {speech.speechError}
            </div>
          )}

          {quickResult && (
            <div className="rounded-xl bg-[#090A0D]/85 border border-white/10 p-4 space-y-2">
              <div className="flex items-center justify-between text-[11px] text-[#9CA3AF]">
                <span className="font-mono text-[#F87171]">{quickResult.translation_source}</span>
                <div className="flex items-center gap-2">
                  <span className="uppercase">{quickResult.target_language}</span>
                  {quickResult.translated_text && (
                    <button
                      type="button"
                      onClick={() => speech.speak(quickResult.translated_text, `${quickResult.target_language}-IN`)}
                      className="p-1 rounded-md bg-white/5 hover:bg-white/10 text-[#F87171]"
                      title="Listen"
                    >
                      <Volume2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>
              <p className="text-lg font-medium text-white">
                {quickResult.translated_text || quickResult.error}
              </p>
            </div>
          )}
        </SpotlightCard>

        <div className="lg:col-span-5 glass-card p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-[#EF4444]" />
              Rapid Shortcuts
            </h3>
            <Link to="/emergency" className="text-xs text-red-300 hover:underline">
              All SOS Cards →
            </Link>
          </div>
          <div className="grid grid-cols-2 gap-3">
            {[
              { title: 'Medical Help', sub: 'Hospital & Doctor', to: '/emergency', crimson: true },
              { title: 'Police Desk', sub: 'Theft & Passport', to: '/emergency', crimson: true },
              { title: 'Voice ASR', sub: 'Whisper & Mic', to: '/voice', crimson: false },
              { title: 'Saved Phrases', sub: 'MongoDB Bookmarks', to: '/history', crimson: false },
            ].map((item) => (
              <Link
                key={item.title}
                to={item.to}
                className={`rounded-xl border p-3.5 transition-all ${
                  item.crimson
                    ? 'border-red-500/30 bg-red-500/10 hover:bg-red-500/20'
                    : 'border-white/10 bg-[#090A0D]/80 hover:border-[#F87171]/40'
                }`}
              >
                <div className="text-sm font-semibold text-white">{item.title}</div>
                <div className={`text-xs mt-0.5 ${item.crimson ? 'text-red-200/80' : 'text-[#9CA3AF]'}`}>
                  {item.sub}
                </div>
              </Link>
            ))}
          </div>
        </div>
      </div>

      {/* Supported Languages Live Strip */}
      {languages.length > 0 && (
        <div className="glass-card p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-white">Supported Languages Status</h3>
            <Link to="/analytics" className="text-xs text-[#F87171] hover:underline">
              Inspect BLEU Metrics →
            </Link>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
            {languages.map((l) => (
              <Link
                key={l.code}
                to="/translator"
                className="rounded-xl bg-[#090A0D]/80 border border-white/10 p-3 hover:border-[#F87171]/40 transition-colors"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-white">{l.name}</span>
                  <span className="font-mono text-[#F87171] uppercase">{l.code}</span>
                </div>
                <div className="text-xs text-[#9CA3AF] mt-0.5">{l.native_name}</div>
                <div className="text-[10px] text-[#22C55E] mt-1.5">
                  {l.neural_model_available ? 'Neural Active' : 'Phrasebook'}
                </div>
              </Link>
            ))}
          </div>
        </div>
      )}

      {/* Charts */}
      <div className="grid lg:grid-cols-2 gap-6">
        <div className="glass-card p-6">
          <h3 className="text-base font-semibold text-white mb-4">Translation Activity</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={stats?.activity_series || []}>
                <defs>
                  <linearGradient id="activityGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#EF4444" stopOpacity={0.5} />
                    <stop offset="95%" stopColor="#F87171" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                <XAxis dataKey="date" stroke="#9CA3AF" fontSize={12} />
                <YAxis stroke="#9CA3AF" fontSize={12} allowDecimals={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#14161C',
                    border: '1px solid rgba(148,163,184,0.2)',
                    borderRadius: '12px',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="translations"
                  stroke="#F87171"
                  strokeWidth={2}
                  fill="url(#activityGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card p-6">
          <h3 className="text-base font-semibold text-white mb-4">Most-Used Languages</h3>
          {stats && stats.language_usage.length > 0 ? (
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={stats.language_usage}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                  <XAxis dataKey="name" stroke="#9CA3AF" fontSize={12} />
                  <YAxis stroke="#9CA3AF" fontSize={12} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#14161C',
                      border: '1px solid rgba(148,163,184,0.2)',
                      borderRadius: '12px',
                    }}
                  />
                  <Bar dataKey="count" fill="#DC2626" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-60 flex items-center justify-center text-sm text-[#9CA3AF] text-center">
              Translate sentences to populate your language usage chart.
            </div>
          )}
        </div>
      </div>

      {/* Recent Translations & Popular Phrases */}
      <div className="grid lg:grid-cols-2 gap-6">
        <div className="glass-card p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-base font-semibold text-white">Recent Translation History</h3>
            <Link to="/history" className="text-xs text-[#F87171] hover:underline">
              View All History →
            </Link>
          </div>
          {stats && stats.recent_translations.length > 0 ? (
            <div className="space-y-2.5">
              {stats.recent_translations.slice(0, 5).map((item) => (
                <div
                  key={item.id}
                  className="rounded-xl bg-[#090A0D]/80 border border-white/10 p-3.5 flex items-start justify-between gap-3"
                >
                  <div className="min-w-0">
                    <div className="text-xs text-[#9CA3AF] truncate">{item.source_text}</div>
                    <div className="text-sm font-medium text-white mt-0.5">{item.translated_text}</div>
                  </div>
                  <span className="px-2 py-0.5 rounded-md bg-white/5 text-[11px] font-mono text-[#F87171] uppercase shrink-0">
                    {item.target_language}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm text-[#9CA3AF]">No translations recorded yet.</p>
          )}
        </div>

        <div className="glass-card p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-base font-semibold text-white">Popular Travel Phrases</h3>
            <Link to="/phrasebook" className="text-xs text-[#F87171] hover:underline flex items-center gap-1">
              Full Phrasebook <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
          <div className="space-y-2.5">
            {popularPhrases.map((phrase) => (
              <div
                key={phrase.id}
                className="rounded-xl bg-[#090A0D]/80 border border-white/10 p-3.5"
              >
                <div className="flex items-center justify-between text-[11px] text-[#9CA3AF]">
                  <span>{phrase.category}</span>
                  <span>Hindi</span>
                </div>
                <div className="text-sm text-white font-medium mt-1">{phrase.english}</div>
                <div className="text-sm text-[#F87171] mt-0.5">
                  {phrase.translations.hi?.text}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </motion.div>
  );
};
