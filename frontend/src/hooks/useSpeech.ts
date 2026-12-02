import { useCallback, useEffect, useRef, useState } from 'react';

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: {
      isFinal: boolean;
      [subIndex: number]: { transcript: string };
    };
  };
}

interface SpeechRecognitionInstance {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

const REGIONAL_LANGUAGE_LABELS: Record<string, { name: string; bcp47: string }> = {
  'hi-in': { name: 'Hindi', bcp47: 'hi-IN' },
  'pa-in': { name: 'Punjabi', bcp47: 'pa-IN' },
  'bn-in': { name: 'Bengali', bcp47: 'bn-IN' },
  'ta-in': { name: 'Tamil', bcp47: 'ta-IN' },
  'te-in': { name: 'Telugu', bcp47: 'te-IN' },
  'mr-in': { name: 'Marathi', bcp47: 'mr-IN' },
};

function normalizeLangTag(tag: string): string {
  return tag.trim().toLowerCase().replace(/_/g, '-');
}

function findMatchingVoice(voices: SpeechSynthesisVoice[], requestedLang: string): SpeechSynthesisVoice | null {
  const normalizedTarget = normalizeLangTag(requestedLang);
  const baseLang = normalizedTarget.split('-')[0];
  if (!baseLang) return null;

  // Prefer exact regional locale match (e.g., hi-in) before base language match (e.g., hi).
  const exactMatch = voices.find((v) => normalizeLangTag(v.lang) === normalizedTarget);
  if (exactMatch) return exactMatch;

  const regionalPrefixMatch = voices.find((v) => normalizeLangTag(v.lang).startsWith(`${baseLang}-`));
  if (regionalPrefixMatch) return regionalPrefixMatch;

  return voices.find((v) => normalizeLangTag(v.lang) === baseLang) || null;
}

function buildMissingVoiceMessage(requestedLang: string): string {
  const normalized = normalizeLangTag(requestedLang);
  const baseLang = normalized.split('-')[0];
  const info =
    REGIONAL_LANGUAGE_LABELS[normalized] ||
    Object.values(REGIONAL_LANGUAGE_LABELS).find((entry) => entry.bcp47.toLowerCase().startsWith(`${baseLang}-`)) || {
      name: requestedLang,
      bcp47: requestedLang,
    };

  return (
    `${info.name} (${info.bcp47}) speech voice is unavailable on this device/browser, so playback was skipped instead of falling back to English. ` +
    `To enable ${info.name} audio: on Windows 11 go to Settings → Time & language → Speech → Add voices (${info.name}); ` +
    `on macOS go to System Settings → Accessibility → Spoken Content → System Voice; ` +
    `then restart Chrome/Edge or reload this page.`
  );
}

export function useSpeech() {
  const [isListening, setIsListening] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [transcript, setTranscript] = useState('');
  const [speechError, setSpeechError] = useState<string | null>(null);
  const [availableVoices, setAvailableVoices] = useState<SpeechSynthesisVoice[]>([]);
  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);

  const SpeechRecognitionCtor =
    typeof window !== 'undefined'
      ? (window as unknown as Record<string, unknown>).SpeechRecognition ||
        (window as unknown as Record<string, unknown>).webkitSpeechRecognition
      : null;

  const isRecognitionSupported = Boolean(SpeechRecognitionCtor);
  const isTTSSupported = typeof window !== 'undefined' && 'speechSynthesis' in window;

  useEffect(() => {
    if (!isTTSSupported) return;

    const refreshVoices = () => {
      try {
        setAvailableVoices(window.speechSynthesis.getVoices());
      } catch {
        setAvailableVoices([]);
      }
    };

    refreshVoices();
    window.speechSynthesis.addEventListener?.('voiceschanged', refreshVoices);
    return () => {
      window.speechSynthesis.removeEventListener?.('voiceschanged', refreshVoices);
    };
  }, [isTTSSupported]);

  const getRegionalVoiceSupport = useCallback(() => {
    const voices = isTTSSupported ? window.speechSynthesis.getVoices() : availableVoices;
    return Object.values(REGIONAL_LANGUAGE_LABELS).map((entry) => ({
      ...entry,
      available: Boolean(findMatchingVoice(voices, entry.bcp47)),
    }));
  }, [availableVoices, isTTSSupported]);

  const startListening = useCallback(
    (lang = 'en-IN', onFinalTranscript?: (text: string) => void) => {
      setSpeechError(null);
      if (!SpeechRecognitionCtor) {
        setSpeechError(
          'Browser Speech Recognition (Web Speech API) is not supported in this browser. Try Chrome or Edge, or type your sentence directly.'
        );
        return;
      }

      try {
        const Recognition = SpeechRecognitionCtor as new () => SpeechRecognitionInstance;
        const recognition = new Recognition();
        recognition.lang = lang;
        recognition.interimResults = true;
        recognition.continuous = false;

        let latestText = '';
        recognition.onresult = (event: SpeechRecognitionEventLike) => {
          let combined = '';
          for (let i = 0; i < event.results.length; i += 1) {
            combined += event.results[i][0].transcript;
          }
          latestText = combined.trim();
          setTranscript(latestText);
        };

        recognition.onerror = (event: { error: string }) => {
          setSpeechError(`Microphone recognition error: ${event.error}`);
          setIsListening(false);
        };

        recognition.onend = () => {
          setIsListening(false);
          if (latestText && onFinalTranscript) {
            onFinalTranscript(latestText);
          }
        };

        recognitionRef.current = recognition;
        setIsListening(true);
        recognition.start();
      } catch (err) {
        setSpeechError(err instanceof Error ? err.message : 'Failed to access microphone.');
        setIsListening(false);
      }
    },
    [SpeechRecognitionCtor]
  );

  const stopListening = useCallback(() => {
    if (recognitionRef.current) {
      recognitionRef.current.stop();
    }
    setIsListening(false);
  }, []);

  const speak = useCallback(
    (text: string, lang = 'hi-IN') => {
      setSpeechError(null);
      if (!isTTSSupported) {
        setSpeechError('Text-to-speech is not supported in this browser.');
        return;
      }
      if (!text.trim()) return;

      const currentVoices = window.speechSynthesis.getVoices();
      const voices = currentVoices.length > 0 ? currentVoices : availableVoices;
      const matchingVoice = findMatchingVoice(voices, lang);

      if (!matchingVoice) {
        window.speechSynthesis.cancel();
        setIsSpeaking(false);
        setIsPaused(false);
        setSpeechError(buildMissingVoiceMessage(lang));
        return;
      }

      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.voice = matchingVoice;
      utterance.lang = matchingVoice.lang || lang;
      utterance.rate = 0.95;

      utterance.onstart = () => {
        setIsSpeaking(true);
        setIsPaused(false);
      };
      utterance.onend = () => {
        setIsSpeaking(false);
        setIsPaused(false);
      };
      utterance.onerror = (event) => {
        setIsSpeaking(false);
        setIsPaused(false);
        if (event.error !== 'interrupted' && event.error !== 'canceled') {
          setSpeechError(`Speech playback failed (${event.error || 'unknown error'}).`);
        }
      };

      window.speechSynthesis.speak(utterance);
    },
    [availableVoices, isTTSSupported]
  );

  const pauseOrResumeSpeech = useCallback(() => {
    if (!isTTSSupported) return;
    if (window.speechSynthesis.paused) {
      window.speechSynthesis.resume();
      setIsPaused(false);
    } else if (window.speechSynthesis.speaking) {
      window.speechSynthesis.pause();
      setIsPaused(true);
    }
  }, [isTTSSupported]);

  const stopSpeech = useCallback(() => {
    if (!isTTSSupported) return;
    window.speechSynthesis.cancel();
    setIsSpeaking(false);
    setIsPaused(false);
  }, [isTTSSupported]);

  useEffect(() => {
    return () => {
      if (recognitionRef.current) {
        try {
          recognitionRef.current.stop();
        } catch {
          // ignore
        }
      }
      if (isTTSSupported) {
        window.speechSynthesis.cancel();
      }
    };
  }, [isTTSSupported]);

  return {
    isListening,
    isSpeaking,
    isPaused,
    transcript,
    setTranscript,
    speechError,
    setSpeechError,
    isRecognitionSupported,
    isTTSSupported,
    availableVoices,
    getRegionalVoiceSupport,
    startListening,
    stopListening,
    speak,
    pauseOrResumeSpeech,
    stopSpeech,
  };
}
