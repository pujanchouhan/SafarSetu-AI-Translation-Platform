import React, { useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  Cpu,
  FileAudio,
  Mic,
  MicOff,
  Pause,
  Play,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Upload,
  Volume2,
} from 'lucide-react';
import { BlurText, SpotlightCard } from '../components/reactbits';
import { useSpeech } from '../hooks/useSpeech';
import { translationApi } from '../services/api';
import type { LanguageMeta, TranslationResponse } from '../types';

const PREFERRED_AUDIO_MIME_TYPES = [
  'audio/webm;codecs=opus',
  'audio/webm',
  'audio/ogg;codecs=opus',
  'audio/ogg',
  'audio/mp4;codecs=mp4a.40.2',
  'audio/mp4',
  'audio/aac',
];

function getSupportedRecordingMimeType(): string | undefined {
  if (typeof MediaRecorder === 'undefined' || typeof MediaRecorder.isTypeSupported !== 'function') {
    return undefined;
  }
  return PREFERRED_AUDIO_MIME_TYPES.find((mime) => {
    try {
      return MediaRecorder.isTypeSupported(mime);
    } catch {
      return false;
    }
  });
}

function getAudioExtensionFromMimeType(mimeType: string): string {
  const normalized = mimeType.toLowerCase().split(';')[0].trim();
  if (normalized === 'audio/ogg' || normalized.includes('ogg')) return 'ogg';
  if (normalized === 'audio/mp4' || normalized.includes('mp4')) return 'mp4';
  if (normalized === 'audio/aac' || normalized.includes('aac')) return 'aac';
  if (normalized === 'audio/webm' || normalized.includes('webm')) return 'webm';
  if (normalized === 'audio/wav' || normalized.includes('wav')) return 'wav';
  if (normalized === 'audio/mpeg' || normalized.includes('mp3')) return 'mp3';
  return 'webm';
}

export const VoiceTranslatorPage: React.FC = () => {
  const speech = useSpeech();
  const [languages, setLanguages] = useState<LanguageMeta[]>([]);
  const [targetLang, setTargetLang] = useState(() => localStorage.getItem('safarsetu_pref_lang') || 'hi');
  const [asrMode, setAsrMode] = useState<'whisper' | 'webspeech'>('whisper');
  const [whisperStatus, setWhisperStatus] = useState<{
    installed: boolean;
    engine: string;
    model_size: string;
    allowed_extensions: string[];
    max_size_mb: number;
  } | null>(null);

  const [transcriptInput, setTranscriptInput] = useState('');
  const [asrInfo, setAsrInfo] = useState<string | null>(null);
  const [translation, setTranslation] = useState<TranslationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [isRecordingAudio, setIsRecordingAudio] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    translationApi
      .getLanguages()
      .then((res) => setLanguages(res.languages))
      .catch(() => {});
    translationApi
      .getVoiceStatus()
      .then((res) => setWhisperStatus(res))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (speech.transcript) {
      setTranscriptInput(speech.transcript);
    }
  }, [speech.transcript]);

  const activeLang = languages.find((l) => l.code === targetLang);

  const handleTranscriptTranslate = async (textToTranslate?: string) => {
    const query = (textToTranslate ?? transcriptInput).trim();
    if (!query) {
      setError('Speak into your microphone, upload an audio clip, or type a transcript first.');
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const res = await translationApi.voiceTranscribe({
        transcript: query,
        target_language: targetLang,
        model: 'auto',
        translate: true,
      });
      setAsrInfo('Browser Web Speech / Manual Transcript');
      if (res.translation) {
        setTranslation(res.translation);
        if (res.translation.translated_text) {
          speech.speak(res.translation.translated_text, activeLang?.speech_lang || 'hi-IN');
        } else if (res.translation.error) {
          setError(res.translation.error);
        }
      }
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { error?: string } } })?.response?.data?.error ||
        'Voice translation request failed.';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const submitAudioToWhisper = async (blob: Blob, filename: string) => {
    setError(null);
    setLoading(true);
    try {
      const res = await translationApi.voiceTranscribeAudio(blob, filename, targetLang, 'auto');
      setTranscriptInput(res.transcript);
      if (res.asr) {
        setAsrInfo(
          `Whisper (${res.asr.asr_engine} • ${res.asr.model_size}, ${res.asr.duration_seconds}s, lang=${res.asr.detected_language})`
        );
      }
      if (res.translation) {
        setTranslation(res.translation);
        if (res.translation.translated_text) {
          speech.speak(res.translation.translated_text, activeLang?.speech_lang || 'hi-IN');
        } else if (res.translation.error) {
          setError(res.translation.error);
        }
      }
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { error?: string } } })?.response?.data?.error ||
        'Whisper audio transcription failed.';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const toggleWhisperRecording = async () => {
    setError(null);
    if (isRecordingAudio && mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setIsRecordingAudio(false);
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setError('Microphone recording is not available in this browser. Upload an audio file instead.');
      return;
    }
    try {
      const preferredMimeType = getSupportedRecordingMimeType();
      if (typeof MediaRecorder.isTypeSupported === 'function' && !preferredMimeType) {
        setError(
          'No supported audio recording codec (WebM, OGG, MP4, or AAC) was found in this browser. Upload an audio file instead.'
        );
        return;
      }

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = preferredMimeType
        ? new MediaRecorder(stream, { mimeType: preferredMimeType })
        : new MediaRecorder(stream);
      audioChunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunksRef.current.push(e.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const chunkMimeType = audioChunksRef.current.find((chunk) => chunk.type)?.type;
        const actualMimeType = chunkMimeType || recorder.mimeType || preferredMimeType || 'audio/webm';
        const ext = getAudioExtensionFromMimeType(actualMimeType);
        const blob = new Blob(audioChunksRef.current, { type: actualMimeType });
        submitAudioToWhisper(blob, `recording.${ext}`);
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecordingAudio(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to access microphone.');
    }
  };

  const handleAudioFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    submitAudioToWhisper(file, file.name);
    e.target.value = '';
  };

  const isActiveMic = asrMode === 'whisper' ? isRecordingAudio : speech.isListening;

  const triggerMicToggle = () => {
    if (asrMode === 'whisper') {
      toggleWhisperRecording();
    } else if (speech.isListening) {
      speech.stopListening();
    } else {
      speech.startListening('en-IN', (finalTxt) => handleTranscriptTranslate(finalTxt));
    }
  };

  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-[11px] font-mono uppercase tracking-widest text-[#F87171] mb-1">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Local Whisper + Web Speech ASR</span>
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-white flex items-center gap-2.5">
            <Mic className="w-7 h-7 text-[#FCA5A5]" />
            Voice Translator
          </h1>
          <BlurText
            text="Transcribe spoken English via local faster-whisper or browser speech recognition and speak regional translations."
            className="text-sm text-[#9CA3AF] mt-1"
          />
        </div>

        <select
          value={targetLang}
          onChange={(e) => setTargetLang(e.target.value)}
          aria-label="Target language"
          className="rounded-xl bg-[#17191F] border border-white/15 px-4 py-2.5 text-sm text-white focus:outline-none focus:border-[#F87171] self-start sm:self-auto"
        >
          {(languages.length
            ? languages
            : [
                { code: 'hi', name: 'Hindi', native_name: 'हिन्दी' },
                { code: 'pa', name: 'Punjabi', native_name: 'ਪੰਜਾਬੀ' },
                { code: 'bn', name: 'Bengali', native_name: 'বাংলা' },
                { code: 'ta', name: 'Tamil', native_name: 'தமிழ்' },
                { code: 'te', name: 'Telugu', native_name: 'తెలుగు' },
                { code: 'mr', name: 'Marathi', native_name: 'मराठी' },
              ]
          ).map((l) => (
            <option key={l.code} value={l.code}>
              {l.name} ({l.native_name})
            </option>
          ))}
        </select>
      </div>

      {/* ASR Engine Switch */}
      <div className="glass-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setAsrMode('whisper')}
            className={`px-3.5 py-2 rounded-xl text-xs font-semibold flex items-center gap-2 border transition-all ${
              asrMode === 'whisper'
                ? 'bg-gradient-to-r from-[#EF4444]/25 to-[#F87171]/15 border-[#F87171]/50 text-white shadow-glow-crimson'
                : 'bg-[#090A0D] border-white/10 text-[#9CA3AF] hover:text-white'
            }`}
          >
            <Cpu className="w-4 h-4 text-[#F87171]" />
            Local Whisper ASR ({whisperStatus?.model_size || 'tiny'})
          </button>
          <button
            type="button"
            onClick={() => setAsrMode('webspeech')}
            className={`px-3.5 py-2 rounded-xl text-xs font-semibold flex items-center gap-2 border transition-all ${
              asrMode === 'webspeech'
                ? 'bg-gradient-to-r from-[#EF4444]/25 to-[#F87171]/15 border-[#F87171]/50 text-white shadow-glow-crimson'
                : 'bg-[#090A0D] border-white/10 text-[#9CA3AF] hover:text-white'
            }`}
          >
            <Mic className="w-4 h-4 text-[#FCA5A5]" />
            Browser Web Speech API
          </button>
        </div>
        <span className="text-xs font-mono text-[#9CA3AF]">
          {whisperStatus?.installed
            ? `Whisper ready (max ${whisperStatus.max_size_mb} MB • zero external keys)`
            : 'Audio upload & Web Speech active'}
        </span>
      </div>

      {asrMode === 'webspeech' && !speech.isRecognitionSupported && (
        <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-4 flex items-start gap-3 text-sm text-amber-200">
          <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5" />
          <div>
            Live SpeechRecognition is not available in this browser. Switch to{' '}
            <strong>Local Whisper ASR</strong> above to record or upload audio without browser API dependencies.
          </div>
        </div>
      )}

      {error && (
        <div role="alert" className="rounded-xl border border-red-500/35 bg-red-500/10 p-4 text-xs text-red-200">
          {error}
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

      <div className="grid lg:grid-cols-2 gap-6">
        {/* Recording & Upload Studio */}
        <SpotlightCard className="p-6 flex flex-col items-center justify-between space-y-6 glow-border">
          <div className="w-full flex items-center justify-between text-xs">
            <span className="text-[#9CA3AF] font-medium">
              {asrMode === 'whisper'
                ? 'Whisper Audio Recorder & File Drop'
                : 'Web Speech Live Stream (en-IN)'}
            </span>
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full font-mono text-[11px] border ${
                loading
                  ? 'border-[#F87171]/40 bg-[#F87171]/10 text-[#F87171]'
                  : isActiveMic
                  ? 'border-red-500/50 bg-red-500/15 text-red-300 animate-pulse'
                  : 'border-white/10 bg-[#090A0D] text-[#9CA3AF]'
              }`}
            >
              {loading ? 'Processing...' : isActiveMic ? 'Recording Live' : 'Standby'}
            </span>
          </div>

          {/* Orbital Microphone + Upload */}
          <div className="flex flex-wrap items-center justify-center gap-5 py-2">
            <div className="relative flex items-center justify-center">
              {isActiveMic && (
                <motion.span
                  animate={{ scale: [1, 1.35, 1], opacity: [0.55, 0, 0.55] }}
                  transition={{ repeat: Infinity, duration: 1.4 }}
                  className="pointer-events-none absolute inset-0 rounded-full border-2 border-red-400"
                />
              )}
              <button
                type="button"
                disabled={loading}
                onClick={triggerMicToggle}
                aria-label={isActiveMic ? 'Stop recording' : 'Start recording'}
                className={`relative w-28 h-28 rounded-full flex items-center justify-center transition-all ${
                  isActiveMic
                    ? 'bg-red-500/20 border-2 border-red-500 text-red-400 shadow-[0_0_45px_rgba(239,68,68,0.5)]'
                    : 'bg-gradient-to-br from-[#EF4444] via-[#DC2626] to-[#F87171] text-white shadow-glow hover:scale-105'
                }`}
              >
                {isActiveMic ? <MicOff className="w-10 h-10" /> : <Mic className="w-10 h-10" />}
              </button>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept=".wav,.mp3,.webm,.ogg,.m4a,.flac,.mp4,.aac,audio/*"
              onChange={handleAudioFileUpload}
              className="hidden"
            />
            <button
              type="button"
              disabled={loading}
              onClick={() => fileInputRef.current?.click()}
              className="btn-secondary !py-3 !px-5 text-xs flex-col h-28 w-28 justify-center"
            >
              <Upload className="w-5 h-5 text-[#F87171]" />
              <span>Upload Audio</span>
            </button>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              disabled={loading}
              onClick={triggerMicToggle}
              className={isActiveMic ? 'btn-secondary !border-red-500/45 text-red-200 text-xs' : 'btn-primary text-xs'}
            >
              {isActiveMic ? 'Stop Recording' : 'Start Recording'}
            </button>
          </div>

          {/* Animated Audio Waveform Bars */}
          <div className="flex items-end justify-center gap-1.5 h-12 w-full px-4">
            {Array.from({ length: 22 }).map((_, idx) => (
              <motion.div
                key={idx}
                animate={
                  isActiveMic ? { height: [8, 12 + ((idx * 17) % 34), 8] } : { height: 6 }
                }
                transition={{
                  repeat: isActiveMic ? Infinity : 0,
                  duration: 0.4 + (idx % 4) * 0.12,
                }}
                className={`w-1.5 rounded-full ${
                  isActiveMic
                    ? 'bg-gradient-to-t from-[#EF4444] to-[#F87171]'
                    : 'bg-white/15'
                }`}
              />
            ))}
          </div>

          <div className="w-full space-y-3">
            {asrInfo && (
              <div className="flex items-center gap-2 text-[11px] font-mono text-[#F87171]">
                <FileAudio className="w-3.5 h-3.5" />
                <span>{asrInfo}</span>
              </div>
            )}
            <textarea
              rows={3}
              value={transcriptInput}
              onChange={(e) => setTranscriptInput(e.target.value)}
              placeholder="Transcribed English speech appears here (or type to test)..."
              className="w-full rounded-xl bg-[#090A0D]/85 border border-white/15 p-3.5 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-[#F87171]"
            />
            <button
              type="button"
              onClick={() => handleTranscriptTranslate()}
              disabled={loading}
              className="btn-primary w-full"
            >
              <Send className="w-4 h-4" />
              {loading ? 'Transcribing & Translating...' : 'Translate Transcript & Speak'}
            </button>
          </div>
        </SpotlightCard>

        {/* Audio Translation Output Panel */}
        <SpotlightCard className="p-6 flex flex-col justify-between space-y-6 glow-border">
          <div className="space-y-3">
            <div className="flex items-center justify-between text-xs text-[#9CA3AF]">
              <span className="font-medium text-white">
                Regional Output ({activeLang?.name || targetLang.toUpperCase()})
              </span>
              <span className="font-mono text-[#F87171]">
                {translation?.translation_source || 'Awaiting speech'}
              </span>
            </div>

            <div className="min-h-[180px] rounded-xl bg-[#090A0D]/85 border border-white/10 p-5 flex flex-col justify-center">
              {loading ? (
                <div className="space-y-2.5">
                  <div className="h-3 w-4/5 rounded-full bg-white/10 animate-pulse" />
                  <div className="h-3 w-1/2 rounded-full bg-white/10 animate-pulse" />
                </div>
              ) : translation?.translated_text ? (
                <div className="space-y-2.5">
                  <p className="text-2xl font-semibold text-white leading-relaxed">
                    {translation.translated_text}
                  </p>
                  {translation.transliteration && (
                    <p className="text-xs text-[#F87171] italic">{translation.transliteration}</p>
                  )}
                </div>
              ) : (
                <p className="text-sm text-slate-500">
                  Record with your microphone or upload a WAV, MP3, WebM, OGG, MP4, or AAC clip to transcribe via local Whisper and translate.
                </p>
              )}
            </div>
          </div>

          <div className="space-y-3">
            <div className="text-xs font-mono uppercase tracking-wider text-[#9CA3AF]">
              Text-to-Speech Playback Controls
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                disabled={!translation?.translated_text}
                onClick={() =>
                  translation?.translated_text &&
                  speech.speak(translation.translated_text, activeLang?.speech_lang || 'hi-IN')
                }
                className="btn-primary !py-2 !px-4 text-xs"
              >
                <Volume2 className="w-4 h-4" />
                Play Audio
              </button>

              <button
                type="button"
                disabled={!speech.isSpeaking}
                onClick={speech.pauseOrResumeSpeech}
                className="btn-secondary !py-2 !px-4 text-xs disabled:opacity-40"
              >
                {speech.isPaused ? <Play className="w-4 h-4" /> : <Pause className="w-4 h-4" />}
                {speech.isPaused ? 'Resume' : 'Pause'}
              </button>

              <button
                type="button"
                disabled={!translation?.translated_text}
                onClick={() =>
                  translation?.translated_text &&
                  speech.speak(translation.translated_text, activeLang?.speech_lang || 'hi-IN')
                }
                className="btn-secondary !py-2 !px-4 text-xs disabled:opacity-40"
              >
                <RotateCcw className="w-4 h-4" />
                Repeat
              </button>

              <button
                type="button"
                disabled={!speech.isSpeaking}
                onClick={speech.stopSpeech}
                className="btn-secondary !py-2 !px-4 text-xs disabled:opacity-40"
              >
                <Square className="w-3.5 h-3.5" />
                Stop
              </button>
            </div>
          </div>
        </SpotlightCard>
      </div>
    </motion.div>
  );
};
