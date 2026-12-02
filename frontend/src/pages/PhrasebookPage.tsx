import React, { useEffect, useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Bookmark,
  BookOpen,
  Check,
  Copy,
  Search,
  Sparkles,
  Volume2,
  WifiOff,
} from 'lucide-react';
import { BlurText, SpotlightCard } from '../components/reactbits';
import { useAuth } from '../context/AuthContext';
import { fetchPhrasebookWithOfflineFallback } from '../hooks/useOfflinePhrasebook';
import { useSpeech } from '../hooks/useSpeech';
import { favoritesApi } from '../services/api';
import type { PhraseItem } from '../types';

const LANG_OPTIONS = [
  { code: 'hi', name: 'Hindi', native: 'हिन्दी', speech: 'hi-IN' },
  { code: 'pa', name: 'Punjabi', native: 'ਪੰਜਾਬੀ', speech: 'pa-IN' },
  { code: 'bn', name: 'Bengali', native: 'বাংলা', speech: 'bn-IN' },
  { code: 'ta', name: 'Tamil', native: 'தமிழ்', speech: 'ta-IN' },
  { code: 'te', name: 'Telugu', native: 'తెలుగు', speech: 'te-IN' },
  { code: 'mr', name: 'Marathi', native: 'मराठी', speech: 'mr-IN' },
];

const LOCAL_FAVS_KEY = 'safarsetu_offline_favorites';

export const PhrasebookPage: React.FC = () => {
  const { user } = useAuth();
  const speech = useSpeech();

  const [phrases, setPhrases] = useState<PhraseItem[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [selectedCategory, setSelectedCategory] = useState('All');
  const [selectedLang, setSelectedLang] = useState(() => localStorage.getItem('safarsetu_pref_lang') || 'hi');
  const [query, setQuery] = useState('');
  const [fromCache, setFromCache] = useState(false);
  const [loading, setLoading] = useState(true);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [savedIds, setSavedIds] = useState<string[]>(() => {
    try {
      return JSON.parse(localStorage.getItem(LOCAL_FAVS_KEY) || '[]');
    } catch {
      return [];
    }
  });

  useEffect(() => {
    fetchPhrasebookWithOfflineFallback()
      .then((data) => {
        setPhrases(data.phrases);
        setCategories(['All', ...data.categories]);
        setFromCache(data.fromCache);
      })
      .finally(() => setLoading(false));
  }, []);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return phrases.filter((item) => {
      if (selectedCategory !== 'All' && item.category !== selectedCategory) return false;
      const trans = item.translations[selectedLang];
      if (!trans) return false;
      if (!q) return true;
      return (
        item.english.toLowerCase().includes(q) ||
        trans.text.toLowerCase().includes(q) ||
        trans.transliteration.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q)
      );
    });
  }, [phrases, selectedCategory, selectedLang, query]);

  const activeLangObj = LANG_OPTIONS.find((l) => l.code === selectedLang) || LANG_OPTIONS[0];

  const handleCopy = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const handleFavorite = async (item: PhraseItem) => {
    const trans = item.translations[selectedLang];
    if (!trans) return;

    const nextIds = savedIds.includes(item.id)
      ? savedIds.filter((i) => i !== item.id)
      : [...savedIds, item.id];
    setSavedIds(nextIds);
    localStorage.setItem(LOCAL_FAVS_KEY, JSON.stringify(nextIds));

    if (user && !savedIds.includes(item.id)) {
      try {
        await favoritesApi.add({
          phrase: item.english,
          translated_text: trans.text,
          category: item.category,
          language: selectedLang,
        });
      } catch {
        // local bookmark still saved
      }
    }
  };

  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-[11px] font-mono uppercase tracking-widest text-[#F87171] mb-1">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Multilingual Travel Library</span>
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
            <BookOpen className="w-7 h-7 text-[#F87171]" />
            Travel Phrasebook
          </h1>
          <BlurText
            text="Verified travel expressions across 6 regional Indian scripts with Romanized pronunciation and offline caching."
            className="text-sm text-[#9CA3AF] mt-1"
          />
        </div>

        <div className="flex items-center gap-2.5 self-start sm:self-auto">
          <span className="text-xs font-mono text-[#9CA3AF]">
            {filtered.length} phrases
          </span>
          {fromCache && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-500/15 border border-amber-500/35 px-3 py-1 text-xs text-amber-200">
              <WifiOff className="w-3.5 h-3.5" />
              Offline Cache Active
            </span>
          )}
        </div>
      </div>

      {speech.speechError && (
        <div
          role="alert"
          className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-200 flex items-start justify-between gap-3"
        >
          <span>{speech.speechError}</span>
          <button
            type="button"
            onClick={() => speech.setSpeechError(null)}
            className="text-xs underline text-amber-100 shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Search & Language Filter Bar */}
      <div className="glass-card p-4 space-y-3">
        <div className="flex flex-col md:flex-row gap-3">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-[#9CA3AF] absolute left-3.5 top-3" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search English, regional script, or pronunciation..."
              className="w-full rounded-xl bg-[#090A0D] border border-white/15 pl-10 pr-4 py-2 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-[#F87171]"
            />
          </div>

          <select
            value={selectedLang}
            onChange={(e) => setSelectedLang(e.target.value)}
            aria-label="Phrasebook language"
            className="rounded-xl bg-[#090A0D] border border-white/15 px-3.5 py-2 text-sm text-white focus:outline-none focus:border-[#F87171]"
          >
            {LANG_OPTIONS.map((l) => (
              <option key={l.code} value={l.code}>
                {l.name} ({l.native})
              </option>
            ))}
          </select>

          <select
            value={selectedCategory}
            onChange={(e) => setSelectedCategory(e.target.value)}
            aria-label="Phrasebook category"
            className="rounded-xl bg-[#090A0D] border border-white/15 px-3.5 py-2 text-sm text-white focus:outline-none focus:border-[#F87171]"
          >
            {categories.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        {/* Category Pills */}
        {categories.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-1">
            {categories.map((c) => (
              <button
                key={c}
                type="button"
                onClick={() => setSelectedCategory(c)}
                className={`px-3 py-1 rounded-lg text-xs font-medium border transition-colors ${
                  selectedCategory === c
                    ? 'bg-[#EF4444]/20 border-[#F87171]/50 text-white'
                    : 'bg-[#090A0D] border-white/10 text-[#9CA3AF] hover:text-white'
                }`}
              >
                {c}
              </button>
            ))}
          </div>
        )}
      </div>

      {loading ? (
        <div className="py-16 flex justify-center">
          <div className="h-9 w-9 rounded-full border-2 border-[#EF4444] border-t-[#F87171] animate-spin" />
        </div>
      ) : filtered.length === 0 ? (
        <div className="glass-card p-12 text-center text-sm text-[#9CA3AF]">
          No phrases match your search and category filter.
        </div>
      ) : (
        <div className="grid md:grid-cols-2 gap-4">
          {filtered.map((item) => {
            const trans = item.translations[selectedLang];
            const isFav = savedIds.includes(item.id);
            return (
              <SpotlightCard
                key={item.id}
                spotlightColor={item.emergency ? 'rgba(239, 68, 68, 0.14)' : 'rgba(239, 68, 68, 0.14)'}
                className={`p-5 space-y-3 ${item.emergency ? '!border-red-500/35' : ''}`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium border ${
                      item.emergency
                        ? 'bg-red-500/15 border-red-500/35 text-red-200'
                        : 'bg-white/5 border-white/10 text-[#D1D5DB]'
                    }`}
                  >
                    {item.category}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => speech.speak(trans.text, activeLangObj.speech)}
                      title="Listen"
                      className="p-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-[#F87171] transition-colors"
                    >
                      <Volume2 className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => handleCopy(item.id, trans.text)}
                      title="Copy"
                      className="p-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-[#D1D5DB] transition-colors"
                    >
                      {copiedId === item.id ? (
                        <Check className="w-4 h-4 text-[#22C55E]" />
                      ) : (
                        <Copy className="w-4 h-4" />
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleFavorite(item)}
                      title="Save favorite"
                      className={`p-1.5 rounded-lg transition-colors ${
                        isFav
                          ? 'bg-[#EF4444]/25 text-[#FCA5A5]'
                          : 'bg-white/5 hover:bg-white/10 text-[#D1D5DB]'
                      }`}
                    >
                      <Bookmark className="w-4 h-4" />
                    </button>
                  </div>
                </div>

                <div>
                  <p className="text-sm text-[#9CA3AF]">{item.english}</p>
                  <p className="text-lg font-semibold text-white mt-1">{trans.text}</p>
                  <p className="text-xs text-[#F87171] mt-1 italic">{trans.transliteration}</p>
                </div>
              </SpotlightCard>
            );
          })}
        </div>
      )}
    </motion.div>
  );
};
