import React from 'react';
import { motion } from 'framer-motion';
import { Compass, Cpu, Database, Layers, ShieldAlert } from 'lucide-react';
import { BlurText, SpotlightCard } from '../components/reactbits';

export const AboutPage: React.FC = () => {
  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6 max-w-5xl">
      <SpotlightCard className="p-7 sm:p-8 space-y-4 glow-border">
        <div className="inline-flex items-center gap-2 text-xs font-mono text-[#F87171] uppercase tracking-widest">
          <Compass className="w-4 h-4" />
          <span>System Architecture</span>
        </div>
        <h1 className="font-display text-3xl sm:text-4xl font-bold text-white">
          About SafarSetu
        </h1>
        <BlurText
          text="SafarSetu (“Breaking Language Barriers, Connecting Journeys”) combines custom Sequence-to-Sequence Encoder–Decoder LSTM neural translation models (Bahdanau & Luong attention), local Whisper ASR, and offline-ready emergency assistance across 6 regional Indian languages."
          className="text-sm sm:text-base text-[#9CA3AF] leading-relaxed"
        />
      </SpotlightCard>

      <div className="grid md:grid-cols-2 gap-5">
        <SpotlightCard className="p-6 space-y-3">
          <div className="flex items-center gap-2 text-[#FCA5A5] font-semibold">
            <Cpu className="w-5 h-5" />
            <h3>Seq2Seq Encoder–Decoder Architecture</h3>
          </div>
          <p className="text-sm text-[#9CA3AF] leading-relaxed">
            English sentences undergo Unicode NFC normalization, word tokenization, and framing with{' '}
            <code>&lt;SOS&gt;</code>, <code>&lt;EOS&gt;</code>, <code>&lt;PAD&gt;</code>, and{' '}
            <code>&lt;UNK&gt;</code>. Dense embeddings feed an LSTM Encoder producing contextual hidden
            states for step-wise Decoder inference and fine-tuning.
          </p>
        </SpotlightCard>

        <SpotlightCard className="p-6 space-y-3">
          <div className="flex items-center gap-2 text-[#F87171] font-semibold">
            <Layers className="w-5 h-5" />
            <h3>Bahdanau vs Luong Attention</h3>
          </div>
          <p className="text-sm text-[#9CA3AF] leading-relaxed">
            <strong>Bahdanau (Additive)</strong> scores alignment from previous decoder hidden state
            and encoder states via a tanh feed-forward layer. <strong>Luong (Multiplicative)</strong>{' '}
            computes a learned bilinear dot product over the current decoder step, exposed live in
            the Translator alignment heatmap.
          </p>
        </SpotlightCard>

        <SpotlightCard className="p-6 space-y-3">
          <div className="flex items-center gap-2 text-[#22C55E] font-semibold">
            <Database className="w-5 h-5" />
            <h3>Curated Corpus, Fine-Tuning & SacreBLEU</h3>
          </div>
          <p className="text-sm text-[#9CA3AF] leading-relaxed">
            Trained and fine-tuned on verified English–Indic corpora (AI4Bharat IN22-Conv,
            Samanantar, OPUS-100, and curated Indian travel pairs) across Hindi, Punjabi, Bengali,
            Tamil, Telugu, and Marathi, with objective SacreBLEU gating before checkpoint promotion.
          </p>
        </SpotlightCard>

        <SpotlightCard spotlightColor="rgba(239, 68, 68, 0.14)" className="p-6 space-y-3">
          <div className="flex items-center gap-2 text-red-400 font-semibold">
            <ShieldAlert className="w-5 h-5" />
            <h3>Transparent OOV Fallback & Offline Safety</h3>
          </div>
          <p className="text-sm text-[#9CA3AF] leading-relaxed">
            When an input hits high out-of-vocabulary terms or degenerate neural decoding, SafarSetu
            performs normalized and fuzzy phrasebook matching—always clearly attributing phrasebook
            responses separately from neural translations.
          </p>
        </SpotlightCard>
      </div>
    </motion.div>
  );
};
