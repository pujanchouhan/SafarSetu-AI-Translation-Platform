import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Activity,
  ArrowRight,
  BookOpen,
  Compass,
  Cpu,
  Globe2,
  Languages,
  Menu,
  Mic,
  ShieldAlert,
  Sparkles,
  WifiOff,
  X,
  Zap,
} from 'lucide-react';
import {
  AnimatedContent,
  AuroraBackground,
  BlurText,
  CountUp,
  ShinyText,
  SplitText,
  SpotlightCard,
  StarBorder,
} from '../components/reactbits';
import { translationApi } from '../services/api';
import type { LanguageMeta, TranslationResponse } from '../types';

const PREVIEW_PHRASES = [
  'Where is the railway station?',
  'I need medical help.',
  'Is there a room available tonight?',
];

const PREVIEW_SAMPLES: Record<
  string,
  { name: string; native: string; script: string; sample: string; roman: string }
> = {
  hi: {
    name: 'Hindi',
    native: 'हिन्दी',
    script: 'Devanagari',
    sample: 'रेलवे स्टेशन कहाँ है?',
    roman: 'Relve steshan kahaan hai?',
  },
  pa: {
    name: 'Punjabi',
    native: 'ਪੰਜਾਬੀ',
    script: 'Gurmukhi',
    sample: 'ਕਿਰਪਾ ਕਰਕੇ ਮੇਰੀ ਮਦਦ ਕਰੋ',
    roman: 'Kirpa karke meri madad karo',
  },
  bn: {
    name: 'Bengali',
    native: 'বাংলা',
    script: 'Bengali',
    sample: 'সবচেয়ে কাছের হাসপাতাল কোথায়?',
    roman: 'Shobcheye kacher haspatal kothay?',
  },
  ta: {
    name: 'Tamil',
    native: 'தமிழ்',
    script: 'Tamil',
    sample: 'ரயில் நிலையம் எங்கே உள்ளது?',
    roman: 'Rayil nilaiyam enge ullathu?',
  },
  te: {
    name: 'Telugu',
    native: 'తెలుగు',
    script: 'Telugu',
    sample: 'దయచేసి నాకు సహాయం చేయండి',
    roman: 'Dayachesi naaku sahaayam cheyandi',
  },
  mr: {
    name: 'Marathi',
    native: 'मराठी',
    script: 'Devanagari',
    sample: 'मला डॉक्टरांची गरज आहे',
    roman: 'Mala doctoranchi garaj ahe',
  },
};

export const LandingPage: React.FC = () => {
  const [languages, setLanguages] = useState<LanguageMeta[]>([]);
  const [selectedLang, setSelectedLang] = useState<string>('hi');
  const [previewPhrase, setPreviewPhrase] = useState<string>(PREVIEW_PHRASES[0]);
  const [livePreview, setLivePreview] = useState<TranslationResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);

  useEffect(() => {
    translationApi
      .getLanguages()
      .then((res) => setLanguages(res.languages))
      .catch(() => {});
  }, []);

  const runLivePreview = async (phrase: string, langCode: string) => {
    setPreviewPhrase(phrase);
    setSelectedLang(langCode);
    setPreviewLoading(true);
    try {
      const res = await translationApi.translate({
        text: phrase,
        target_language: langCode,
        model: 'auto',
        save_history: false,
      });
      setLivePreview(res);
    } catch {
      setLivePreview(null);
    } finally {
      setPreviewLoading(false);
    }
  };

  const activeStaticPreview = PREVIEW_SAMPLES[selectedLang] || PREVIEW_SAMPLES.hi;
  const displayedOutput = livePreview?.translated_text || activeStaticPreview.sample;
  const displayedSource = livePreview?.translation_source || 'Bahdanau Attention • Neural Preview';

  return (
    <div className="min-h-screen bg-[#090A0D] text-[#F9FAFB] relative overflow-x-hidden">
      <AuroraBackground />

      {/* Top Glass Navigation */}
      <header className="sticky top-0 z-40 border-b border-white/10 bg-[#090A0D]/75 backdrop-blur-2xl">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <Link to="/" className="flex items-center gap-3 group">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-[#EF4444] via-[#DC2626] to-[#F87171] flex items-center justify-center shadow-glow transition-transform group-hover:scale-105">
              <Compass className="w-5 h-5 text-white" />
            </div>
            <div className="flex items-baseline gap-2.5">
              <span className="font-display font-bold text-lg tracking-tight text-white">
                SafarSetu
              </span>
              <span className="hidden lg:inline text-[11px] font-mono uppercase tracking-widest text-[#F87171]/90">
                Neural Travel AI
              </span>
            </div>
          </Link>

          <nav className="hidden md:flex items-center gap-7 text-sm text-[#9CA3AF]">
            <a href="#features" className="hover:text-white transition-colors">
              Features
            </a>
            <a href="#how-it-works" className="hover:text-white transition-colors">
              Pipeline
            </a>
            <a href="#languages" className="hover:text-white transition-colors">
              Languages
            </a>
            <Link to="/analytics" className="hover:text-white transition-colors">
              Model Analytics
            </Link>
            <Link to="/emergency" className="text-red-300 hover:text-red-200 transition-colors">
              Emergency SOS
            </Link>
          </nav>

          <div className="hidden sm:flex items-center gap-2.5">
            <Link to="/auth" className="btn-secondary !py-2 !px-4 text-xs sm:text-sm">
              Sign In
            </Link>
            <Link to="/translator" className="btn-primary !py-2 !px-4 text-xs sm:text-sm">
              Start Translating
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <button
            type="button"
            aria-label="Toggle menu"
            onClick={() => setMobileMenuOpen((v) => !v)}
            className="sm:hidden p-2 rounded-xl border border-white/10 bg-[#17191F] text-white"
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>

        {mobileMenuOpen && (
          <div className="sm:hidden border-t border-white/10 bg-[#101216]/95 px-4 py-4 space-y-3 text-sm">
            <div className="flex flex-col gap-2 text-[#D1D5DB]">
              <a href="#features" onClick={() => setMobileMenuOpen(false)} className="py-1.5">
                Features
              </a>
              <a href="#languages" onClick={() => setMobileMenuOpen(false)} className="py-1.5">
                Languages
              </a>
              <Link to="/emergency" onClick={() => setMobileMenuOpen(false)} className="py-1.5 text-red-300">
                Emergency SOS
              </Link>
              <Link to="/analytics" onClick={() => setMobileMenuOpen(false)} className="py-1.5">
                Model Analytics
              </Link>
            </div>
            <div className="flex gap-2 pt-2 border-t border-white/10">
              <Link to="/auth" className="btn-secondary flex-1 justify-center text-xs">
                Sign In
              </Link>
              <Link to="/translator" className="btn-primary flex-1 justify-center text-xs">
                Start Translating
              </Link>
            </div>
          </div>
        )}
      </header>

      {/* Hero Section */}
      <section className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-14 pb-20 lg:pt-20 lg:pb-24">
        <div className="grid lg:grid-cols-12 gap-10 lg:gap-12 items-center">
          <div className="lg:col-span-7 space-y-6">
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.4 }}
              className="inline-flex items-center gap-2.5 rounded-full border border-[#EF4444]/35 bg-[#17191F]/90 px-4 py-1.5 text-xs font-medium shadow-glow"
            >
              <Sparkles className="w-3.5 h-3.5 text-[#F87171]" />
              <ShinyText text="Seq2Seq Neural Translator • Travel & Emergency AI" />
            </motion.div>

            <h1 className="font-display text-4xl sm:text-5xl lg:text-[3.5rem] font-extrabold tracking-tight leading-[1.08] text-white">
              <SplitText
                text="Break Language Barriers. Explore Without Limits."
                highlightWords={['Barriers.', 'Limits.']}
              />
            </h1>

            <BlurText
              text="Your AI-powered travel companion for translating conversations, navigating unfamiliar languages, and accessing emergency assistance anywhere."
              className="text-base sm:text-lg text-[#9CA3AF] max-w-2xl leading-relaxed"
              delay={0.22}
            />

            <motion.div
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.45, delay: 0.34 }}
              className="flex flex-wrap items-center gap-3.5 pt-2"
            >
              <StarBorder color="#F87171" speed="5s">
                <Link to="/translator" className="btn-primary !px-6 !py-3.5 text-sm sm:text-base">
                  Start Translating
                  <ArrowRight className="w-4 h-4" />
                </Link>
              </StarBorder>
              <a href="#features" className="btn-secondary !px-6 !py-3.5 text-sm sm:text-base">
                Explore Features
              </a>
              <Link
                to="/emergency"
                className="inline-flex items-center gap-2 rounded-xl border border-red-500/40 bg-red-500/10 px-5 py-3.5 text-sm font-semibold text-red-200 hover:bg-red-500/20 transition-all"
              >
                <ShieldAlert className="w-4 h-4 text-red-400" />
                Emergency SOS
              </Link>
            </motion.div>

            {/* Telemetry Stats */}
            <div className="grid grid-cols-3 gap-4 pt-6 border-t border-white/10 max-w-lg">
              <div>
                <div className="text-2xl sm:text-3xl font-bold font-display text-white">
                  <CountUp to={6} />
                </div>
                <div className="text-xs text-[#9CA3AF] mt-0.5">Regional Indian Languages</div>
              </div>
              <div>
                <div className="text-2xl sm:text-3xl font-bold font-display text-[#F87171]">
                  <CountUp to={3} />
                </div>
                <div className="text-xs text-[#9CA3AF] mt-0.5">Seq2Seq Attention Models</div>
              </div>
              <div>
                <div className="text-2xl sm:text-3xl font-bold font-display text-[#22C55E]">
                  Offline
                </div>
                <div className="text-xs text-[#9CA3AF] mt-0.5">Emergency Safety Pack</div>
              </div>
            </div>
          </div>

          {/* Interactive Language Bridge & Floating Regional Cards */}
          <motion.div
            initial={{ opacity: 0, scale: 0.97, y: 16 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: 0.55, delay: 0.16 }}
            className="lg:col-span-5"
          >
            <SpotlightCard className="glow-border p-5 sm:p-6 space-y-5">
              <div className="flex items-center justify-between border-b border-white/10 pb-3.5">
                <div className="flex items-center gap-2">
                  <span className="w-2.5 h-2.5 rounded-full bg-[#22C55E] animate-pulse" />
                  <span className="text-xs font-semibold text-[#E5E7EB]">
                    SafarSetu Neural Bridge
                  </span>
                </div>
                <span className="px-2.5 py-0.5 rounded-full bg-[#EF4444]/15 border border-[#EF4444]/30 text-[11px] font-mono text-[#F87171]">
                  Live Interactive Preview
                </span>
              </div>

              {/* Phrase Picker */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-[#9CA3AF]">
                  <span>Source (English)</span>
                  <span className="font-mono text-[#FCA5A5]">Click to preview</span>
                </div>
                <div className="rounded-xl bg-[#090A0D]/85 border border-white/10 p-3.5 text-sm font-medium text-white">
                  “{previewPhrase}”
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {PREVIEW_PHRASES.map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => runLivePreview(p, selectedLang)}
                      className={`text-[11px] px-2.5 py-1 rounded-lg border transition-all ${
                        previewPhrase === p
                          ? 'bg-[#EF4444]/20 border-[#F87171]/50 text-white'
                          : 'bg-[#101216] border-white/10 text-[#9CA3AF] hover:text-white'
                      }`}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>

              {/* Signal Conduit */}
              <div className="flex items-center gap-2">
                <div className="h-px flex-1 bg-gradient-to-r from-transparent via-[#EF4444] to-[#F87171]" />
                <motion.div
                  animate={{ y: [0, -2, 0] }}
                  transition={{ repeat: Infinity, duration: 2.2 }}
                  className="px-3 py-1 rounded-full bg-[#14161C] border border-[#F87171]/35 text-[11px] font-mono text-[#F87171]"
                >
                  Encoder → Attention → Decoder
                </motion.div>
                <div className="h-px flex-1 bg-gradient-to-l from-transparent via-[#EF4444] to-[#F87171]" />
              </div>

              {/* Target Translation Preview Output */}
              <div className="rounded-xl bg-gradient-to-br from-[#17191F] to-[#101216] border border-[#F87171]/25 p-4 space-y-1.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-[#F87171]">
                    {activeStaticPreview.name} ({activeStaticPreview.native})
                  </span>
                  <span className="text-[#9CA3AF] font-mono">{displayedSource}</span>
                </div>
                <p className="text-lg font-semibold text-white leading-snug">
                  {previewLoading ? 'Translating via Seq2Seq...' : displayedOutput}
                </p>
                {!livePreview && (
                  <p className="text-xs text-[#9CA3AF] italic">{activeStaticPreview.roman}</p>
                )}
              </div>

              {/* Interactive Floating Language Pills */}
              <div className="grid grid-cols-3 gap-2">
                {Object.entries(PREVIEW_SAMPLES).map(([code, meta]) => {
                  const active = selectedLang === code;
                  return (
                    <motion.button
                      key={code}
                      type="button"
                      whileHover={{ y: -2 }}
                      whileTap={{ scale: 0.97 }}
                      onClick={() => runLivePreview(previewPhrase, code)}
                      className={`rounded-xl p-2.5 text-left border transition-all ${
                        active
                          ? 'border-[#F87171]/60 bg-[#F87171]/12 shadow-glow-crimson'
                          : 'border-white/10 bg-[#101216]/75 hover:border-white/25'
                      }`}
                    >
                      <div className="text-xs font-semibold text-white">{meta.name}</div>
                      <div className="text-[11px] text-[#F87171] truncate">{meta.native}</div>
                    </motion.button>
                  );
                })}
              </div>
            </SpotlightCard>
          </motion.div>
        </div>
      </section>

      {/* Capabilities Grid */}
      <section id="features" className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16">
        <AnimatedContent className="text-center max-w-2xl mx-auto mb-12 space-y-3">
          <div className="inline-flex items-center gap-2 text-xs font-mono uppercase tracking-widest text-[#F87171]">
            Platform Capabilities
          </div>
          <h2 className="font-display text-3xl sm:text-4xl font-bold text-white">
            Engineered for Real-World Travel Across India
          </h2>
          <p className="text-sm sm:text-base text-[#9CA3AF]">
            Custom Sequence-to-Sequence neural networks paired with local Whisper ASR and offline-cached emergency packs.
          </p>
        </AnimatedContent>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5">
          {[
            {
              icon: Languages,
              title: 'Seq2Seq Neural Translator',
              desc: 'LSTM Encoder–Decoder with Bahdanau additive & Luong multiplicative attention plus token-level alignment heatmaps.',
              to: '/translator',
            },
            {
              icon: Mic,
              title: 'Voice-to-Regional Speech',
              desc: 'Record via MediaRecorder or Web Speech API, transcribe with local faster-whisper, and inspect TTS voice availability.',
              to: '/voice',
            },
            {
              icon: ShieldAlert,
              title: 'Emergency SOS Assistant',
              desc: 'High-contrast, zero-delay medical, police, lost-passport, and direction phrases with click-to-dial national helplines.',
              to: '/emergency',
            },
            {
              icon: BookOpen,
              title: 'Curated Travel Phrasebook',
              desc: 'Verified travel phrases across Greetings, Trains, Hotels, Restaurants, Shopping, and Medical with phonetic guides.',
              to: '/phrasebook',
            },
            {
              icon: Zap,
              title: 'Transparent OOV Safety Fallback',
              desc: 'Automatically switches to curated phrasebook matching on high out-of-vocabulary inputs with clear attribution.',
              to: '/translator',
            },
            {
              icon: Activity,
              title: 'SacreBLEU & Loss Telemetry',
              desc: 'Live evaluation metrics, validation loss curves, and fine-tuned vs baseline comparison charts.',
              to: '/analytics',
            },
          ].map((feat, idx) => {
            const Icon = feat.icon;
            return (
              <AnimatedContent key={feat.title} delay={idx * 0.05}>
                <Link to={feat.to} className="block h-full">
                  <SpotlightCard className="p-6 h-full hover:border-[#EF4444]/45 transition-all">
                    <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-[#EF4444]/20 to-[#F87171]/15 border border-[#EF4444]/30 flex items-center justify-center text-[#F87171] mb-4">
                      <Icon className="w-5 h-5" />
                    </div>
                    <h3 className="text-base font-semibold text-white mb-2 flex items-center justify-between">
                      <span>{feat.title}</span>
                      <ArrowRight className="w-4 h-4 text-[#71717A] group-hover:text-[#F87171] transition-colors" />
                    </h3>
                    <p className="text-sm text-[#9CA3AF] leading-relaxed">{feat.desc}</p>
                  </SpotlightCard>
                </Link>
              </AnimatedContent>
            );
          })}
        </div>
      </section>

      {/* Architecture Pipeline */}
      <section id="how-it-works" className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-14">
        <AnimatedContent>
          <div className="glass-card p-6 sm:p-10 glow-border">
            <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-widest text-[#F87171] mb-2">
              <Cpu className="w-4 h-4" />
              <span>Neural Machine Translation Pipeline</span>
            </div>
            <h2 className="font-display text-2xl sm:text-3xl font-bold text-white mb-8">
              How SafarSetu Translates Every Sentence
            </h2>

            <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {[
                {
                  step: '01',
                  title: 'Normalize & Frame',
                  body: 'Unicode NFC cleaning, word tokenization, <SOS>/<EOS> boundaries, and zero-padding masks.',
                },
                {
                  step: '02',
                  title: 'LSTM Encoder',
                  body: 'Dense token embeddings feed an LSTM encoder capturing English sequence context.',
                },
                {
                  step: '03',
                  title: 'Attention Alignment',
                  body: 'Bahdanau or Luong attention aligns every target token dynamically against source states.',
                },
                {
                  step: '04',
                  title: 'Decode & Fallback Gate',
                  body: 'Runs fine-tuned or baseline checkpoints with repetition guards and curated phrasebook fallback.',
                },
              ].map((item) => (
                <div
                  key={item.step}
                  className="rounded-xl bg-[#090A0D]/80 border border-white/10 p-5 hover:border-[#EF4444]/35 transition-colors"
                >
                  <span className="font-mono text-xs text-[#FCA5A5] font-semibold">
                    STEP {item.step}
                  </span>
                  <h3 className="text-base font-semibold text-white mt-2 mb-1.5">{item.title}</h3>
                  <p className="text-xs text-[#9CA3AF] leading-relaxed">{item.body}</p>
                </div>
              ))}
            </div>
          </div>
        </AnimatedContent>
      </section>

      {/* Supported Regional Languages */}
      <section id="languages" className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-14">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-8">
          <div>
            <h2 className="font-display text-3xl font-bold text-white">
              Supported Regional Languages
            </h2>
            <p className="text-sm text-[#9CA3AF] mt-1">
              Live status of trained Seq2Seq checkpoints and offline phrasebook packs.
            </p>
          </div>
          <Link to="/translator" className="text-sm font-medium text-[#F87171] hover:underline">
            Open AI Translator →
          </Link>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {(languages.length > 0
            ? languages
            : Object.entries(PREVIEW_SAMPLES).map(([code, meta]) => ({
                code,
                name: meta.name,
                native_name: meta.native,
                script: meta.script,
                neural_model_available: true,
                trained_architectures: ['bahdanau'],
                phrasebook_available: true,
                phrasebook_count: 35,
              }))
          ).map((lang) => (
            <SpotlightCard key={lang.code} className="p-5">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <Globe2 className="w-4 h-4 text-[#F87171]" />
                    <h3 className="font-semibold text-white">{lang.name}</h3>
                    <span className="text-sm text-[#9CA3AF]">{lang.native_name}</span>
                  </div>
                  <p className="text-xs text-[#9CA3AF] mt-1">Script: {lang.script}</p>
                  <div className="flex flex-wrap gap-2 mt-3">
                    <span
                      className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium border ${
                        lang.neural_model_available
                          ? 'bg-[#22C55E]/15 text-[#22C55E] border-[#22C55E]/30'
                          : 'bg-amber-500/10 text-amber-300 border-amber-500/30'
                      }`}
                    >
                      {lang.neural_model_available ? 'Neural NMT Active' : 'Phrasebook Fallback'}
                    </span>
                    {lang.phrasebook_available && (
                      <span className="px-2.5 py-0.5 rounded-full text-[11px] bg-white/5 text-[#D1D5DB] border border-white/10">
                        Offline Ready
                      </span>
                    )}
                  </div>
                </div>
                <span className="font-mono text-xs uppercase text-[#71717A]">{lang.code}</span>
              </div>
            </SpotlightCard>
          ))}
        </div>
      </section>

      {/* Emergency Banner */}
      <section className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pb-20">
        <div className="rounded-2xl border border-red-500/35 bg-gradient-to-r from-red-500/15 via-[#14161C]/90 to-[#101216]/95 p-7 sm:p-9 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div className="space-y-2 max-w-2xl">
            <div className="inline-flex items-center gap-2 text-xs font-semibold text-red-300 uppercase tracking-wider">
              <WifiOff className="w-4 h-4" />
              <span>Instant Offline-Capable Travel Safety</span>
            </div>
            <h3 className="text-2xl font-display font-bold text-white">
              Emergency Phrase Assistance
            </h3>
            <p className="text-sm text-[#D1D5DB]">
              One-tap access to urgent medical, police, accident, lost passport, and direction phrases across all 6 regional Indian languages plus verified helplines (112, 100, 108, 1363).
            </p>
          </div>
          <Link
            to="/emergency"
            className="inline-flex items-center gap-2 rounded-xl bg-[#EF4444] px-6 py-3.5 text-sm font-semibold text-white hover:bg-red-500 transition-colors shrink-0 shadow-[0_0_24px_-4px_rgba(239,68,68,0.5)]"
          >
            <ShieldAlert className="w-4 h-4" />
            Open Emergency Assistant
          </Link>
        </div>
      </section>

      {/* Footer */}
      <footer className="relative z-10 border-t border-white/10 bg-[#090A0D]/90 py-10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-[#9CA3AF]">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-white">SafarSetu</span>
            <span>• Breaking Language Barriers, Connecting Journeys.</span>
          </div>
          <div className="flex flex-wrap items-center gap-6">
            <Link to="/translator" className="hover:text-white transition-colors">
              Translator
            </Link>
            <Link to="/voice" className="hover:text-white transition-colors">
              Voice
            </Link>
            <Link to="/phrasebook" className="hover:text-white transition-colors">
              Phrasebook
            </Link>
            <Link to="/analytics" className="hover:text-white transition-colors">
              Analytics
            </Link>
            <Link to="/about" className="hover:text-white transition-colors">
              About
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
};
