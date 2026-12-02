import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Check,
  Database,
  Palette,
  RefreshCw,
  Settings as SettingsIcon,
  Sparkles,
  User as UserIcon,
} from 'lucide-react';
import { BlurText, SpotlightCard } from '../components/reactbits';
import { useAuth } from '../context/AuthContext';
import { fetchEmergencyWithOfflineFallback, fetchPhrasebookWithOfflineFallback } from '../hooks/useOfflinePhrasebook';
import { translationApi } from '../services/api';
import type { DatabaseStatus } from '../types';

export const SettingsPage: React.FC = () => {
  const { user } = useAuth();
  const [prefLang, setPrefLang] = useState(() => localStorage.getItem('safarsetu_pref_lang') || 'hi');
  const [prefArch, setPrefArch] = useState(() => localStorage.getItem('safarsetu_pref_arch') || 'auto');
  const [themeVariant, setThemeVariant] = useState<'aurora' | 'contrast'>(
    () => (localStorage.getItem('safarsetu_theme') === 'contrast' ? 'contrast' : 'aurora')
  );
  const [saved, setSaved] = useState(false);
  const [syncMessage, setSyncMessage] = useState<string | null>(null);
  const [dbStatus, setDbStatus] = useState<DatabaseStatus | null>(null);

  useEffect(() => {
    translationApi
      .getHealth()
      .then((res) => setDbStatus(res.database || null))
      .catch(() => {});
  }, []);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    localStorage.setItem('safarsetu_pref_lang', prefLang);
    localStorage.setItem('safarsetu_pref_arch', prefArch);
    localStorage.setItem('safarsetu_theme', themeVariant);
    if (themeVariant === 'contrast') {
      document.documentElement.classList.add('theme-contrast');
    } else {
      document.documentElement.classList.remove('theme-contrast');
    }
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const handleSyncOffline = async () => {
    setSyncMessage('Syncing phrasebook & emergency packs...');
    try {
      await fetchPhrasebookWithOfflineFallback();
      await Promise.all(['hi', 'pa', 'bn', 'ta', 'te', 'mr'].map((l) => fetchEmergencyWithOfflineFallback(l)));
      setSyncMessage('Offline phrasebook & emergency packs synced for all 6 languages.');
    } catch {
      setSyncMessage('Failed to sync offline packs while backend is unreachable.');
    }
  };

  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6 max-w-4xl">
      <div>
        <div className="inline-flex items-center gap-2 text-[11px] font-mono uppercase tracking-widest text-[#F87171] mb-1">
          <Sparkles className="w-3.5 h-3.5" />
          <span>Profile & System Controls</span>
        </div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
          <SettingsIcon className="w-7 h-7 text-[#F87171]" />
          Settings & Preferences
        </h1>
        <BlurText
          text="Manage traveler profile, default regional language, NMT architecture, theme finish, and offline packs."
          className="text-sm text-[#9CA3AF] mt-1"
        />
      </div>

      {/* User Profile Card */}
      <SpotlightCard className="p-6 space-y-4">
        <div className="flex items-center gap-3">
          <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-[#EF4444] to-[#F87171] flex items-center justify-center text-white font-bold text-lg shadow-glow">
            {(user?.username || 'U').slice(0, 1).toUpperCase()}
          </div>
          <div>
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <UserIcon className="w-4 h-4 text-[#F87171]" />
              Account Profile
            </h3>
            <p className="text-xs text-[#9CA3AF]">JWT-authenticated SafarSetu traveler session</p>
          </div>
        </div>
        <div className="grid sm:grid-cols-2 gap-4 text-sm">
          <div className="rounded-xl bg-[#090A0D] border border-white/10 p-4">
            <div className="text-xs text-[#9CA3AF]">Username</div>
            <div className="text-white font-medium mt-1">{user?.username}</div>
          </div>
          <div className="rounded-xl bg-[#090A0D] border border-white/10 p-4">
            <div className="text-xs text-[#9CA3AF]">Email</div>
            <div className="text-white font-medium mt-1">{user?.email}</div>
          </div>
        </div>
      </SpotlightCard>

      {/* Database Persistence Card */}
      {dbStatus && (
        <div
          className={`glass-card p-6 space-y-2 border ${
            dbStatus.is_persistent ? 'border-[#22C55E]/35' : 'border-amber-500/35'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Database className="w-4 h-4 text-[#F87171]" />
              Database Storage Mode
            </h3>
            <span
              className={`px-3 py-1 rounded-full text-xs font-semibold ${
                dbStatus.is_persistent
                  ? 'bg-[#22C55E]/15 text-[#22C55E]'
                  : 'bg-amber-500/15 text-amber-300'
              }`}
            >
              {dbStatus.storage_label}
            </span>
          </div>
          <p className="text-xs text-[#9CA3AF] font-mono">
            Database: {dbStatus.database_name} • Target: {dbStatus.target}
          </p>
          {dbStatus.note && <p className="text-xs text-[#D1D5DB]">{dbStatus.note}</p>}
        </div>
      )}

      {/* Theme + Translation Defaults */}
      <form onSubmit={handleSave} className="glass-card p-6 space-y-5">
        <div className="flex items-center justify-between">
          <h3 className="text-base font-semibold text-white">Translation & Theme Preferences</h3>
          <Palette className="w-4 h-4 text-[#F87171]" />
        </div>

        <div className="grid sm:grid-cols-3 gap-4">
          <div>
            <label className="block text-xs text-[#9CA3AF] mb-1.5">Default Target Language</label>
            <select
              value={prefLang}
              onChange={(e) => setPrefLang(e.target.value)}
              className="w-full rounded-xl bg-[#090A0D] border border-white/15 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-[#F87171]"
            >
              <option value="hi">Hindi (हिन्दी)</option>
              <option value="pa">Punjabi (ਪੰਜਾਬੀ)</option>
              <option value="bn">Bengali (বাংলা)</option>
              <option value="ta">Tamil (தமிழ்)</option>
              <option value="te">Telugu (తెలుగు)</option>
              <option value="mr">Marathi (मराठी)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-[#9CA3AF] mb-1.5">Default NMT Architecture</label>
            <select
              value={prefArch}
              onChange={(e) => setPrefArch(e.target.value)}
              className="w-full rounded-xl bg-[#090A0D] border border-white/15 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-[#F87171]"
            >
              <option value="auto">Auto (Best Available)</option>
              <option value="bahdanau">Bahdanau Attention</option>
              <option value="bahdanau_finetuned">Bahdanau Fine-Tuned (HI)</option>
              <option value="bahdanau_original">Bahdanau Original (HI)</option>
              <option value="luong">Luong Attention</option>
              <option value="baseline">Baseline Seq2Seq</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-[#9CA3AF] mb-1.5">Surface Theme</label>
            <select
              value={themeVariant}
              onChange={(e) => setThemeVariant(e.target.value === 'contrast' ? 'contrast' : 'aurora')}
              className="w-full rounded-xl bg-[#090A0D] border border-white/15 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-[#F87171]"
            >
              <option value="aurora">Carbon Red & Graphite</option>
              <option value="contrast">Obsidian Charcoal & Red</option>
            </select>
          </div>
        </div>

        <button type="submit" className="btn-primary">
          {saved ? <Check className="w-4 h-4" /> : null}
          {saved ? 'Preferences Saved' : 'Save Preferences'}
        </button>
      </form>

      {/* Offline Emergency Pack Sync */}
      <div className="glass-card p-6 space-y-3">
        <h3 className="text-base font-semibold text-white">Offline Emergency Cache</h3>
        <p className="text-xs text-[#9CA3AF]">
          Download all 6 regional emergency packs and the travel phrasebook into browser LocalStorage
          for connectivity-free travel.
        </p>
        <button type="button" onClick={handleSyncOffline} className="btn-secondary">
          <RefreshCw className="w-4 h-4 text-[#F87171]" />
          Sync Offline Packs Now
        </button>
        {syncMessage && <p className="text-xs text-[#F87171]">{syncMessage}</p>}
      </div>
    </motion.div>
  );
};
