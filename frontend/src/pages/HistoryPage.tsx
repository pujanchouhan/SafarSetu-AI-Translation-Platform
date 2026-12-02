import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Bookmark,
  Calendar,
  Check,
  Copy,
  History as HistoryIcon,
  Search,
  Sparkles,
  Trash2,
  Volume2,
} from 'lucide-react';
import { BlurText, SpotlightCard } from '../components/reactbits';
import { useSpeech } from '../hooks/useSpeech';
import { favoritesApi, historyApi } from '../services/api';
import type { FavoriteItem, HistoryItem } from '../types';

export const HistoryPage: React.FC = () => {
  const speech = useSpeech();
  const [tab, setTab] = useState<'history' | 'favorites'>('history');
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [favorites, setFavorites] = useState<FavoriteItem[]>([]);
  const [searchQ, setSearchQ] = useState('');
  const [langFilter, setLangFilter] = useState('all');
  const [dateFilter, setDateFilter] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    setLoading(true);
    try {
      const [histRes, favRes] = await Promise.all([
        historyApi.list({
          language: langFilter,
          q: searchQ || undefined,
          date: dateFilter || undefined,
        }),
        favoritesApi.list(),
      ]);
      setItems(histRes.items);
      setFavorites(favRes.items);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [langFilter, dateFilter]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    loadData();
  };

  const handleDeleteHistory = async (id: string) => {
    await historyApi.remove(id);
    setItems((prev) => prev.filter((item) => item.id !== id));
  };

  const handleClearHistory = async () => {
    await historyApi.clear();
    setItems([]);
  };

  const handleCopy = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const handleSaveFavorite = async (item: HistoryItem) => {
    await favoritesApi.add({
      phrase: item.source_text,
      translated_text: item.translated_text,
      category: 'History',
      language: item.target_language,
    });
    const favRes = await favoritesApi.list();
    setFavorites(favRes.items);
  };

  const handleRemoveFavorite = async (id: string) => {
    await favoritesApi.remove(id);
    setFavorites((prev) => prev.filter((f) => f.id !== id));
  };

  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-[11px] font-mono uppercase tracking-widest text-[#F87171] mb-1">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Authenticated Activity Log</span>
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
            <HistoryIcon className="w-7 h-7 text-[#FCA5A5]" />
            Translation History & Favorites
          </h1>
          <BlurText
            text="Search, filter, replay audio, copy, or remove your saved translations."
            className="text-sm text-[#9CA3AF] mt-1"
          />
        </div>

        <div className="flex items-center gap-2 p-1 rounded-xl bg-[#090A0D] border border-white/10 self-start sm:self-auto">
          <button
            type="button"
            onClick={() => setTab('history')}
            className={`px-4 py-2 rounded-lg text-xs font-semibold transition-all ${
              tab === 'history'
                ? 'bg-gradient-to-r from-[#EF4444] to-[#DC2626] text-white shadow-glow'
                : 'text-[#9CA3AF] hover:text-white'
            }`}
          >
            History ({items.length})
          </button>
          <button
            type="button"
            onClick={() => setTab('favorites')}
            className={`px-4 py-2 rounded-lg text-xs font-semibold transition-all ${
              tab === 'favorites'
                ? 'bg-gradient-to-r from-[#EF4444] to-[#DC2626] text-white shadow-glow'
                : 'text-[#9CA3AF] hover:text-white'
            }`}
          >
            Favorites ({favorites.length})
          </button>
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

      {tab === 'history' && (
        <>
          <form
            onSubmit={handleSearchSubmit}
            className="glass-card p-4 flex flex-col md:flex-row gap-3 items-stretch md:items-center"
          >
            <div className="relative flex-1">
              <Search className="w-4 h-4 text-[#9CA3AF] absolute left-3.5 top-3" />
              <input
                type="text"
                value={searchQ}
                onChange={(e) => setSearchQ(e.target.value)}
                placeholder="Search source or translated text..."
                className="w-full rounded-xl bg-[#090A0D] border border-white/15 pl-10 pr-4 py-2 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-[#F87171]"
              />
            </div>

            <select
              value={langFilter}
              onChange={(e) => setLangFilter(e.target.value)}
              aria-label="Filter history by language"
              className="rounded-xl bg-[#090A0D] border border-white/15 px-3 py-2 text-sm text-white focus:outline-none focus:border-[#F87171]"
            >
              <option value="all">All Languages</option>
              <option value="hi">Hindi</option>
              <option value="pa">Punjabi</option>
              <option value="bn">Bengali</option>
              <option value="ta">Tamil</option>
              <option value="te">Telugu</option>
              <option value="mr">Marathi</option>
            </select>

            <div className="relative">
              <Calendar className="w-4 h-4 text-[#9CA3AF] absolute left-3 top-2.5 pointer-events-none" />
              <input
                type="date"
                value={dateFilter}
                onChange={(e) => setDateFilter(e.target.value)}
                aria-label="Filter history by date"
                className="w-full rounded-xl bg-[#090A0D] border border-white/15 pl-9 pr-3 py-2 text-sm text-white focus:outline-none focus:border-[#F87171]"
              />
            </div>

            <button type="submit" className="btn-primary !py-2">
              Filter
            </button>

            {items.length > 0 && (
              <button
                type="button"
                onClick={handleClearHistory}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-red-500/35 bg-red-500/10 px-3.5 py-2 text-xs font-semibold text-red-300 hover:bg-red-500/20"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear All
              </button>
            )}
          </form>

          {loading ? (
            <div className="py-12 flex justify-center">
              <div className="h-8 w-8 rounded-full border-2 border-[#EF4444] border-t-[#F87171] animate-spin" />
            </div>
          ) : items.length === 0 ? (
            <div className="glass-card p-12 text-center text-sm text-[#9CA3AF]">
              No translation history records match your filter.
            </div>
          ) : (
            <div className="space-y-3">
              {items.map((item) => (
                <SpotlightCard key={item.id} className="p-4 sm:p-5">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                    <div className="space-y-1 min-w-0">
                      <div className="flex flex-wrap items-center gap-2 text-xs text-[#9CA3AF]">
                        <span className="uppercase font-mono text-[#F87171] px-2 py-0.5 rounded-md bg-[#F87171]/10 border border-[#F87171]/25">
                          {item.source_language} → {item.target_language}
                        </span>
                        <span className="font-mono">{item.model_name}</span>
                        <span>•</span>
                        <span>{new Date(item.created_at).toLocaleString()}</span>
                      </div>
                      <div className="text-sm text-[#D1D5DB]">{item.source_text}</div>
                      <div className="text-base font-semibold text-white">{item.translated_text}</div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => speech.speak(item.translated_text, `${item.target_language}-IN`)}
                        className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#F87171] transition-colors"
                        title="Listen"
                      >
                        <Volume2 className="w-4 h-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() => handleCopy(item.id, item.translated_text)}
                        className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#D1D5DB] transition-colors"
                        title="Copy"
                      >
                        {copiedId === item.id ? (
                          <Check className="w-4 h-4 text-[#22C55E]" />
                        ) : (
                          <Copy className="w-4 h-4" />
                        )}
                      </button>
                      <button
                        type="button"
                        onClick={() => handleSaveFavorite(item)}
                        className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#D4D4D8] transition-colors"
                        title="Save to favorites"
                      >
                        <Bookmark className="w-4 h-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDeleteHistory(item.id)}
                        className="p-2 rounded-lg bg-red-500/10 hover:bg-red-500/20 text-red-400 transition-colors"
                        title="Delete record"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                </SpotlightCard>
              ))}
            </div>
          )}
        </>
      )}

      {tab === 'favorites' && (
        <div className="grid md:grid-cols-2 gap-4">
          {favorites.length === 0 ? (
            <div className="md:col-span-2 glass-card p-10 text-center text-sm text-[#9CA3AF]">
              You have no saved favorite translations yet.
            </div>
          ) : (
            favorites.map((fav) => (
              <SpotlightCard key={fav.id} className="p-5">
                <div className="flex items-start justify-between gap-4">
                  <div className="min-w-0">
                    <span className="text-[11px] font-mono uppercase text-[#F87171]">
                      {fav.language} • {fav.category}
                    </span>
                    <div className="text-sm text-[#9CA3AF] mt-1">{fav.phrase}</div>
                    <div className="text-base font-semibold text-white mt-1">{fav.translated_text}</div>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      onClick={() => speech.speak(fav.translated_text, `${fav.language}-IN`)}
                      className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#F87171]"
                      title="Listen"
                    >
                      <Volume2 className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => handleCopy(fav.id, fav.translated_text)}
                      className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#D1D5DB]"
                      title="Copy"
                    >
                      {copiedId === fav.id ? (
                        <Check className="w-4 h-4 text-[#22C55E]" />
                      ) : (
                        <Copy className="w-4 h-4" />
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleRemoveFavorite(fav.id)}
                      className="p-2 rounded-lg bg-red-500/10 hover:bg-red-500/20 text-red-400"
                      title="Remove favorite"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              </SpotlightCard>
            ))
          )}
        </div>
      )}
    </motion.div>
  );
};
