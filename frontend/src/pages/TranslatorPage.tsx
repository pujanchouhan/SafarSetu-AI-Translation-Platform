import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertCircle,
  ArrowLeftRight,
  Bookmark,
  Check,
  ClipboardPaste,
  Copy,
  Info,
  Languages,
  Mic,
  MicOff,
  Share2,
  Sparkles,
  Trash2,
  Volume2,
} from 'lucide-react';
import { AttentionHeatmap } from '../components/AttentionHeatmap';
import { BlurText, SpotlightCard, StarBorder } from '../components/reactbits';
import { useAuth } from '../context/AuthContext';
import { useSpeech } from '../hooks/useSpeech';
import { favoritesApi, translationApi } from '../services/api';
import type { LanguageMeta, TranslationResponse } from '../types';

const EXAMPLE_SENTENCES = [
  'Where is the railway station?',
  'I need a doctor immediately.',
  'How much is the taxi fare?',
  'Please give me drinking water.',
  'I lost my passport.',
  'Is there a room available tonight?',
];

export const TranslatorPage: React.FC = () => {
  const { user } = useAuth();
  const speech = useSpeech();

  const [languages, setLanguages] = useState<LanguageMeta[]>([]);
  const [targetLang, setTargetLang] = useState<string>(
    () => localStorage.getItem('safarsetu_pref_lang') || 'hi'
  );
  const [selectedModel, setSelectedModel] = useState<string>(
    () => localStorage.getItem('safarsetu_pref_arch') || 'auto'
  );
  const [sourceText, setSourceText] = useState<string>('Where is the railway station?');
  const [result, setResult] = useState<TranslationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [copied, setCopied] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [swapNotice, setSwapNotice] = useState<string | null>(null);

  useEffect(() => {
    translationApi
      .getLanguages()
      .then((data) => setLanguages(data.languages))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (speech.transcript) {
      setSourceText(speech.transcript);
    }
  }, [speech.transcript]);

  const activeLangMeta = languages.find((l) => l.code === targetLang);
  const trainedArchs = activeLangMeta?.trained_architectures || [];

  const handleTranslate = async (textOverride?: string) => {
    const query = (textOverride ?? sourceText).trim();
    if (!query) {
      setError('Please enter an English sentence to translate.');
      return;
    }
    setError(null);
    setSuggestions([]);
    setSavedNotice(null);
    setLoading(true);
    try {
      const baseArch = selectedModel.replace(/_(finetuned|original)$/, '');
      const archToUse =
        selectedModel === 'auto' || trainedArchs.includes(selectedModel) || trainedArchs.includes(baseArch)
          ? selectedModel
          : 'auto';
      const data = await translationApi.translate({
        text: query,
        target_language: targetLang,
        source_language: 'en',
        model: archToUse,
        save_history: true,
      });
      setResult(data);
      if (data.suggestions && data.suggestions.length > 0) {
        setSuggestions(data.suggestions);
      }
      if (!data.success && data.error) {
        setError(data.error);
      } else if (!data.translated_text) {
        setError('No translation could be produced for this input. Try one of the suggested travel phrases.');
      }
    } catch (err: unknown) {
      const errData = (err as { response?: { data?: { error?: string; suggestions?: string[] } } })
        ?.response?.data;
      const msg =
        errData?.error ||
        'Unable to reach translation server. Verify Flask backend is running.';
      setError(msg);
      if (errData?.suggestions) {
        setSuggestions(errData.suggestions);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = async () => {
    if (!result?.translated_text) return;
    await navigator.clipboard.writeText(result.translated_text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handlePaste = async () => {
    try {
      const clip = await navigator.clipboard.readText();
      if (clip) setSourceText(clip.slice(0, 400));
    } catch {
      setError('Clipboard read permission was denied by your browser.');
    }
  };

  const handleSaveFavorite = async () => {
    if (!result?.translated_text) return;
    if (!user) {
      setSavedNotice('Sign in to save translations to your MongoDB favorites.');
      return;
    }
    try {
      await favoritesApi.add({
        phrase: sourceText,
        translated_text: result.translated_text,
        category: result.phrasebook_match?.category || 'Translator',
        language: targetLang,
      });
      setSavedNotice('Saved to favorites!');
    } catch {
      setSavedNotice('Could not save favorite.');
    }
  };

  const handleShare = async () => {
    if (!result?.translated_text) return;
    const shareBody = `${sourceText}\n→ ${result.translated_text}`;
    if (navigator.share) {
      try {
        await navigator.share({ title: 'SafarSetu Translation', text: shareBody });
        return;
      } catch {
        // fallback to clipboard
      }
    }
    await navigator.clipboard.writeText(shareBody);
    setSavedNotice('Translation copied for sharing.');
  };

  const handleSwapInfo = () => {
    setSwapNotice(
      'SafarSetu Seq2Seq models are trained for English → Regional Indian languages. Choose your target script on the output panel.'
    );
    setTimeout(() => setSwapNotice(null), 4000);
  };

  const handleSpeak = () => {
    if (!result?.translated_text) return;
    speech.speak(result.translated_text, activeLangMeta?.speech_lang || 'hi-IN');
  };

  const charPercent = Math.min((sourceText.length / 400) * 100, 100);

  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      {/* Header + Architecture Switch */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-[11px] font-mono uppercase tracking-widest text-[#F87171] mb-1">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Seq2Seq Encoder–Decoder Engine</span>
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
            <Languages className="w-7 h-7 text-[#F87171]" />
            AI Neural Translator
          </h1>
          <BlurText
            text="Translate English travel sentences using Seq2Seq LSTM with Bahdanau / Luong Attention or curated fallback."
            className="text-sm text-[#9CA3AF] mt-1"
          />
        </div>

        <div className="flex items-center gap-2.5 self-start md:self-auto">
          <span className="text-xs font-mono text-[#9CA3AF]">Model</span>
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            aria-label="Model Architecture"
            className="rounded-xl bg-[#17191F] border border-white/15 px-3.5 py-2 text-xs font-medium text-white focus:outline-none focus:border-[#F87171]"
          >
            <option value="auto">Auto (Best Evaluated)</option>
            <option value="bahdanau" disabled={trainedArchs.length > 0 && !trainedArchs.includes('bahdanau')}>
              Seq2Seq + Bahdanau Attention
            </option>
            {targetLang === 'hi' && (
              <>
                <option value="bahdanau_finetuned">Bahdanau (Fine-Tuned Travel)</option>
                <option value="bahdanau_original">Bahdanau (Original Baseline)</option>
              </>
            )}
            <option value="luong" disabled={trainedArchs.length > 0 && !trainedArchs.includes('luong')}>
              Seq2Seq + Luong Attention
            </option>
            <option value="baseline" disabled={trainedArchs.length > 0 && !trainedArchs.includes('baseline')}>
              Baseline Seq2Seq (No Attention)
            </option>
          </select>
        </div>
      </div>

      {/* Honest Model Availability Banner */}
      {activeLangMeta && (
        <div
          className={`rounded-xl border px-4 py-3 text-xs flex flex-wrap items-center justify-between gap-2 ${
            activeLangMeta.neural_model_available
              ? 'bg-[#22C55E]/10 border-[#22C55E]/30 text-emerald-200'
              : 'bg-amber-500/10 border-amber-500/30 text-amber-200'
          }`}
        >
          <div className="flex items-center gap-2">
            <Info className="w-4 h-4 shrink-0" />
            {activeLangMeta.neural_model_available ? (
              <span>
                Neural NMT is <strong>trained and active</strong> for{' '}
                <strong>{activeLangMeta.name}</strong> ({activeLangMeta.trained_architectures.join(', ')}).
              </span>
            ) : (
              <span>
                No trained neural NMT checkpoint is available for{' '}
                <strong>{activeLangMeta.name}</strong> yet. Curated Travel Phrasebook matching ({activeLangMeta.phrasebook_count} verified phrases) is active.
              </span>
            )}
          </div>
          <span className="font-mono text-[11px] opacity-80">Script: {activeLangMeta.script}</span>
        </div>
      )}

      {swapNotice && (
        <div className="rounded-xl border border-[#F87171]/30 bg-[#F87171]/10 px-4 py-2.5 text-xs text-[#F87171]">
          {swapNotice}
        </div>
      )}

      {speech.speechError && (
        <div
          role="alert"
          className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200 flex items-start justify-between gap-3"
        >
          <span>{speech.speechError}</span>
          <button
            type="button"
            onClick={() => speech.setSpeechError(null)}
            className="underline text-amber-100 shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Dual-Pane Workspace */}
      <div className="grid lg:grid-cols-11 gap-4 items-stretch">
        {/* LEFT PANEL: Source */}
        <SpotlightCard className="lg:col-span-5 p-5 flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <select
                value="en"
                disabled
                aria-label="Source language"
                className="rounded-xl bg-[#090A0D] border border-white/15 px-3 py-2 text-sm font-medium text-white"
              >
                <option value="en">English (Source)</option>
              </select>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={handlePaste}
                  title="Paste from clipboard"
                  className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#D1D5DB] transition-colors"
                >
                  <ClipboardPaste className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSourceText('');
                    setResult(null);
                    setError(null);
                  }}
                  title="Clear input"
                  className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#D1D5DB] transition-colors"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() =>
                    speech.isListening
                      ? speech.stopListening()
                      : speech.startListening('en-IN', (finalTxt) => handleTranslate(finalTxt))
                  }
                  title="Voice input"
                  className={`p-2 rounded-lg transition-colors ${
                    speech.isListening
                      ? 'bg-red-500/20 text-red-400 border border-red-500/40 animate-pulse'
                      : 'bg-white/5 hover:bg-white/10 text-[#F87171]'
                  }`}
                >
                  {speech.isListening ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
                </button>
              </div>
            </div>

            <textarea
              rows={5}
              maxLength={400}
              value={sourceText}
              onChange={(e) => setSourceText(e.target.value)}
              placeholder="Enter an English sentence for travel, railway, medical, or daily communication..."
              className="w-full rounded-xl bg-[#090A0D]/85 border border-white/10 p-4 text-base text-white placeholder:text-slate-500 focus:outline-none focus:border-[#F87171] resize-none transition-colors"
            />
          </div>

          <div className="space-y-3">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs text-[#9CA3AF]">
                <span className="font-mono">{sourceText.length} / 400 characters</span>
                {speech.isListening && (
                  <span className="text-red-300 font-medium animate-pulse">Listening...</span>
                )}
              </div>
              <div className="h-1 w-full rounded-full bg-white/10 overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-[#EF4444] to-[#F87171] transition-all duration-200"
                  style={{ width: `${charPercent}%` }}
                />
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {EXAMPLE_SENTENCES.map((ex) => (
                <button
                  key={ex}
                  type="button"
                  onClick={() => {
                    setSourceText(ex);
                    handleTranslate(ex);
                  }}
                  className="text-[11px] px-2.5 py-1 rounded-lg bg-[#090A0D]/90 border border-white/10 text-[#D1D5DB] hover:border-[#F87171]/60 hover:text-white transition-colors"
                >
                  {ex}
                </button>
              ))}
            </div>
          </div>
        </SpotlightCard>

        {/* CENTER ACTION COLUMN */}
        <div className="lg:col-span-1 flex lg:flex-col items-center justify-center gap-3 py-1">
          <button
            type="button"
            onClick={handleSwapInfo}
            title="Swap languages info"
            className="p-3 rounded-xl border border-white/15 bg-[#17191F] text-[#D1D5DB] hover:border-[#F87171]/50 transition-colors"
          >
            <ArrowLeftRight className="w-4 h-4" />
          </button>
          <StarBorder color="#F87171" speed="4.5s">
            <button
              type="button"
              disabled={loading}
              onClick={() => handleTranslate()}
              className="btn-primary !px-4 !py-3 text-xs sm:text-sm whitespace-nowrap"
            >
              {loading ? (
                <div className="w-4 h-4 rounded-full border-2 border-white border-t-transparent animate-spin" />
              ) : (
                <>
                  <Sparkles className="w-4 h-4" />
                  <span>Translate</span>
                </>
              )}
            </button>
          </StarBorder>
        </div>

        {/* RIGHT PANEL: Target Output */}
        <SpotlightCard className="lg:col-span-5 p-5 flex flex-col justify-between space-y-4 glow-border">
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <select
                value={targetLang}
                onChange={(e) => setTargetLang(e.target.value)}
                aria-label="Target language"
                className="rounded-xl bg-[#090A0D] border border-white/15 px-3 py-2 text-sm font-medium text-white focus:outline-none focus:border-[#F87171]"
              >
                {(languages.length
                  ? languages
                  : [
                      { code: 'hi', name: 'Hindi', native_name: 'हिन्दी', neural_model_available: true },
                      { code: 'pa', name: 'Punjabi', native_name: 'ਪੰਜਾਬੀ', neural_model_available: true },
                      { code: 'bn', name: 'Bengali', native_name: 'বাংলা', neural_model_available: true },
                      { code: 'ta', name: 'Tamil', native_name: 'தமிழ்', neural_model_available: true },
                      { code: 'te', name: 'Telugu', native_name: 'తెలుగు', neural_model_available: true },
                      { code: 'mr', name: 'Marathi', native_name: 'मराठी', neural_model_available: true },
                    ]
                ).map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.name} ({l.native_name}) {l.neural_model_available ? '• Neural' : '• Phrasebook'}
                  </option>
                ))}
              </select>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={handleSpeak}
                  disabled={!result?.translated_text}
                  title="Listen"
                  className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#F87171] disabled:opacity-40 transition-colors"
                >
                  <Volume2 className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={handleCopy}
                  disabled={!result?.translated_text}
                  title="Copy translation"
                  className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#D1D5DB] disabled:opacity-40 transition-colors"
                >
                  {copied ? <Check className="w-4 h-4 text-[#22C55E]" /> : <Copy className="w-4 h-4" />}
                </button>
                <button
                  type="button"
                  onClick={handleSaveFavorite}
                  disabled={!result?.translated_text}
                  title="Save translation"
                  className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#D1D5DB] disabled:opacity-40 transition-colors"
                >
                  <Bookmark className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={handleShare}
                  disabled={!result?.translated_text}
                  title="Share translation"
                  className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-[#D1D5DB] disabled:opacity-40 transition-colors"
                >
                  <Share2 className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="min-h-[146px] rounded-xl bg-[#090A0D]/85 border border-white/10 p-4 flex flex-col justify-between">
              {loading ? (
                <div className="space-y-3 my-auto">
                  <div className="flex items-center gap-3 text-sm text-[#F87171]">
                    <div className="w-5 h-5 rounded-full border-2 border-[#EF4444] border-t-[#F87171] animate-spin" />
                    <span>Running Seq2Seq inference...</span>
                  </div>
                  <div className="h-3 w-4/5 rounded-full bg-white/10 animate-pulse" />
                  <div className="h-3 w-3/5 rounded-full bg-white/10 animate-pulse" />
                </div>
              ) : error ? (
                <div className="space-y-3 my-auto">
                  <div className="flex items-start gap-2.5 text-sm text-amber-300">
                    <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
                    <span>{error}</span>
                  </div>
                  {suggestions.length > 0 && (
                    <div className="space-y-1.5 pt-2 border-t border-white/10">
                      <span className="text-[11px] text-[#9CA3AF]">Try a travel phrase:</span>
                      <div className="flex flex-wrap gap-1.5">
                        {suggestions.map((s) => (
                          <button
                            key={s}
                            type="button"
                            onClick={() => {
                              setSourceText(s);
                              handleTranslate(s);
                            }}
                            className="text-[11px] px-2.5 py-1 rounded-lg bg-[#17191F] border border-white/10 text-[#F87171] hover:border-[#F87171]/60"
                          >
                            {s}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              ) : result?.translated_text ? (
                <div className="space-y-2.5">
                  <p className="text-xl sm:text-2xl font-semibold text-white leading-relaxed">
                    {result.translated_text}
                  </p>
                  {result.transliteration && (
                    <p className="text-xs text-[#F87171] italic">
                      Pronunciation: {result.transliteration}
                    </p>
                  )}
                  {result.oov_warning && (
                    <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200 flex items-start gap-2">
                      <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                      <span>{result.oov_warning}</span>
                    </div>
                  )}
                  {result.low_confidence && suggestions.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {suggestions.slice(0, 3).map((s) => (
                        <button
                          key={s}
                          type="button"
                          onClick={() => {
                            setSourceText(s);
                            handleTranslate(s);
                          }}
                          className="text-[11px] px-2 py-0.5 rounded-md bg-white/5 text-[#D1D5DB] hover:text-white"
                        >
                          Try: {s}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-sm text-slate-500 my-auto">
                  Translated regional output will appear here.
                </p>
              )}
            </div>
          </div>

          <div className="space-y-2 text-xs">
            {result && (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span
                  className={`px-2.5 py-1 rounded-full font-medium border ${
                    result.is_predefined_phrasebook
                      ? 'bg-amber-500/10 border-amber-500/30 text-amber-300'
                      : result.checkpoint_variant === 'finetuned'
                      ? 'bg-[#F87171]/12 border-[#F87171]/35 text-[#F87171]'
                      : 'bg-[#EF4444]/15 border-[#EF4444]/35 text-[#D1D5DB]'
                  }`}
                >
                  {result.translation_source}
                </span>
                {result.oov_tokens && result.oov_tokens.length > 0 && (
                  <span className="text-amber-300 font-mono">
                    OOV: {result.oov_tokens.join(', ')}
                  </span>
                )}
              </div>
            )}
            {result?.fallback_reason && (
              <p className="text-[11px] text-[#9CA3AF]">{result.fallback_reason}</p>
            )}
            {savedNotice && <p className="text-[#22C55E] font-medium">{savedNotice}</p>}
          </div>
        </SpotlightCard>
      </div>

      {/* Real Attention Alignment Heatmap */}
      {result && result.attention_matrix && result.attention_matrix.length > 0 && (
        <div className="glass-card p-6">
          <AttentionHeatmap
            sourceTokens={result.source_tokens}
            targetTokens={result.target_tokens}
            attentionMatrix={result.attention_matrix}
            title={`Real Decoder Attention Weights (${result.architecture || result.model_name})`}
          />
        </div>
      )}
    </motion.div>
  );
};
