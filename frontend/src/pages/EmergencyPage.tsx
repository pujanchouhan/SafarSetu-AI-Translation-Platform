import React, { useEffect, useState } from 'react';
import {
  Ambulance,
  Building2,
  Bus,
  Check,
  Copy,
  HeartPulse,
  PhoneCall,
  SearchX,
  ShieldAlert,
  Siren,
  Volume2,
  WifiOff,
} from 'lucide-react';
import { fetchEmergencyWithOfflineFallback } from '../hooks/useOfflinePhrasebook';
import { useSpeech } from '../hooks/useSpeech';
import type { EmergencyGroup } from '../types';

const ACTION_ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  medical: HeartPulse,
  police: Siren,
  ambulance: Ambulance,
  lost_person: SearchX,
  accommodation: Building2,
  transportation: Bus,
};

const LANG_SPEECH_MAP: Record<string, string> = {
  hi: 'hi-IN',
  pa: 'pa-IN',
  bn: 'bn-IN',
  ta: 'ta-IN',
  te: 'te-IN',
  mr: 'mr-IN',
};

/**
 * High-contrast, zero-delay Emergency SOS interface intentionally omitting heavy entrance animations
 * so critical medical, police, lost-passport, and direction phrases render immediately.
 */
export const EmergencyPage: React.FC = () => {
  const speech = useSpeech();
  const [language, setLanguage] = useState(() => localStorage.getItem('safarsetu_pref_lang') || 'hi');
  const [groups, setGroups] = useState<EmergencyGroup[]>([]);
  const [helplines, setHelplines] = useState<Array<{ label: string; number: string }>>([]);
  const [selectedGroupId, setSelectedGroupId] = useState('medical');
  const [fromCache, setFromCache] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    fetchEmergencyWithOfflineFallback(language)
      .then((res) => {
        setGroups(res.groups);
        setHelplines(res.helplines);
        setFromCache(res.fromCache);
      })
      .finally(() => setLoading(false));
  }, [language]);

  const activeGroup = groups.find((g) => g.id === selectedGroupId) || groups[0];

  const handleCopy = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  return (
    <div className="space-y-6">
      {/* Urgent SOS Header — crisp & instant access */}
      <div className="rounded-2xl border-2 border-red-500/50 bg-gradient-to-r from-red-950/60 via-[#14161C] to-[#101216] p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1.5">
          <div className="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-red-300">
            <ShieldAlert className="w-4 h-4 text-red-400" />
            <span>Emergency Travel SOS Mode • Instant Access</span>
            {fromCache && (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/20 border border-amber-500/40 px-2 py-0.5 text-[10px] text-amber-200">
                <WifiOff className="w-3 h-3" /> Offline Cache Active
              </span>
            )}
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white">
            Immediate Emergency Assistance
          </h1>
          <p className="text-sm text-[#D1D5DB]">
            High-contrast emergency phrases for medical aid, police help, lost passport, accident assistance, directions, and urgent travel.
          </p>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <select
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            aria-label="Emergency target language"
            className="rounded-xl bg-[#090A0D] border-2 border-white/20 px-4 py-2.5 text-sm font-semibold text-white focus:outline-none focus:border-red-400"
          >
            <option value="hi">Hindi (हिन्दी)</option>
            <option value="pa">Punjabi (ਪੰਜਾਬੀ)</option>
            <option value="bn">Bengali (বাংলা)</option>
            <option value="ta">Tamil (தமிழ்)</option>
            <option value="te">Telugu (తెలుగు)</option>
            <option value="mr">Marathi (मराठी)</option>
          </select>

          <a
            href="tel:112"
            className="inline-flex items-center gap-2 rounded-xl bg-[#EF4444] px-5 py-2.5 text-sm font-bold text-white hover:bg-red-500 shadow-[0_0_24px_-4px_rgba(239,68,68,0.65)]"
          >
            <PhoneCall className="w-4 h-4" />
            Call 112
          </a>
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

      {/* National Helplines Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
        {helplines.map((h) => (
          <a
            key={h.number}
            href={`tel:${h.number}`}
            className="glass-card p-3.5 border border-white/15 hover:border-red-400/60 flex items-center justify-between transition-colors"
          >
            <div>
              <div className="text-[11px] font-medium text-[#D1D5DB]">{h.label}</div>
              <div className="text-xl font-extrabold text-white font-mono">{h.number}</div>
            </div>
            <PhoneCall className="w-4 h-4 text-red-400 shrink-0" />
          </a>
        ))}
      </div>

      {/* Category Cards */}
      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
        {groups.map((group) => {
          const Icon = ACTION_ICONS[group.id] || ShieldAlert;
          const isSelected = activeGroup?.id === group.id;
          return (
            <button
              key={group.id}
              type="button"
              onClick={() => setSelectedGroupId(group.id)}
              className={`text-left rounded-2xl p-4 sm:p-5 border-2 transition-colors ${
                isSelected
                  ? 'bg-red-500/20 border-red-400 shadow-[0_0_28px_-8px_rgba(239,68,68,0.55)]'
                  : 'bg-[#17191F] border-white/15 hover:border-white/35'
              }`}
            >
              <div className="flex items-center justify-between mb-2.5">
                <div className="w-10 h-10 rounded-xl bg-red-500/25 text-red-300 flex items-center justify-center">
                  <Icon className="w-5 h-5" />
                </div>
                <span className="text-[10px] uppercase font-mono font-bold px-2.5 py-0.5 rounded-full bg-white/10 text-white">
                  {group.urgency}
                </span>
              </div>
              <h3 className="text-base font-bold text-white">{group.title}</h3>
              <p className="text-xs text-[#D1D5DB] mt-1">{group.description}</p>
            </button>
          );
        })}
      </div>

      {/* Selected Scenario Phrases */}
      {loading ? (
        <div className="py-12 flex justify-center">
          <div className="h-9 w-9 rounded-full border-2 border-red-400 border-t-transparent animate-spin" />
        </div>
      ) : (
        activeGroup && (
          <div className="glass-card p-6 space-y-4 border-2 border-white/15">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-lg font-bold text-white">
                {activeGroup.title} — Instant Phrases
              </h2>
              <span className="text-xs font-mono text-[#F87171]">
                {activeGroup.phrases.length} phrases cached offline
              </span>
            </div>

            <div className="grid md:grid-cols-2 gap-4">
              {activeGroup.phrases.map((phrase) => (
                <div
                  key={phrase.id}
                  className="rounded-xl bg-[#090A0D] border border-white/15 p-4 flex flex-col justify-between gap-3"
                >
                  <div>
                    <p className="text-xs font-medium text-[#9CA3AF]">{phrase.english}</p>
                    <p className="text-lg sm:text-xl font-bold text-white mt-1 leading-snug">
                      {phrase.translated}
                    </p>
                    <p className="text-xs text-[#F87171] mt-1 italic">{phrase.transliteration}</p>
                  </div>
                  <div className="flex items-center gap-2 pt-2.5 border-t border-white/10">
                    <button
                      type="button"
                      onClick={() =>
                        speech.speak(phrase.translated, LANG_SPEECH_MAP[language] || 'hi-IN')
                      }
                      className="inline-flex items-center gap-1.5 rounded-xl bg-red-500 hover:bg-red-400 px-3.5 py-2 text-xs font-bold text-white"
                    >
                      <Volume2 className="w-3.5 h-3.5" />
                      Speak Aloud
                    </button>
                    <button
                      type="button"
                      onClick={() => handleCopy(phrase.id, phrase.translated)}
                      className="btn-secondary !py-2 !px-3.5 text-xs"
                    >
                      {copiedId === phrase.id ? (
                        <>
                          <Check className="w-3.5 h-3.5 text-[#22C55E]" />
                          Copied
                        </>
                      ) : (
                        <>
                          <Copy className="w-3.5 h-3.5" />
                          Copy
                        </>
                      )}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )
      )}
    </div>
  );
};
