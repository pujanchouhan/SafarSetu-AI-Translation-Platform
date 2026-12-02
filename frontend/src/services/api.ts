import axios from 'axios';
import type {
  DashboardStatsResponse,
  DatabaseStatus,
  EmergencyGroup,
  FavoriteItem,
  HistoryItem,
  LanguageMeta,
  ModelAnalyticsResponse,
  PhraseItem,
  TrainingJob,
  TranslationResponse,
  User,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 20000,
  headers: {
    'Content-Type': 'application/json',
  },
});

apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem('safarsetu_token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

export const authApi = {
  register: async (username: string, email: string, password: string) => {
    const { data } = await apiClient.post<{ token: string; user: User; message: string }>(
      '/auth/register',
      { username, email, password }
    );
    return data;
  },
  login: async (email: string, password: string) => {
    const { data } = await apiClient.post<{ token: string; user: User; message: string }>(
      '/auth/login',
      { email, password }
    );
    return data;
  },
  logout: async () => {
    const { data } = await apiClient.post('/auth/logout');
    return data;
  },
  me: async () => {
    const { data } = await apiClient.get<{ user: User }>('/auth/me');
    return data.user;
  },
};

export const translationApi = {
  getLanguages: async () => {
    const { data } = await apiClient.get<{
      source_language: { code: string; name: string };
      languages: LanguageMeta[];
      architectures: string[];
    }>('/languages');
    return data;
  },
  translate: async (payload: {
    text: string;
    target_language: string;
    source_language?: string;
    model?: string;
    save_history?: boolean;
  }) => {
    const { data } = await apiClient.post<TranslationResponse>('/translate', payload, {
      validateStatus: (status) => status === 200 || status === 422,
    });
    return data;
  },
  voiceTranscribe: async (payload: {
    transcript: string;
    target_language: string;
    model?: string;
    translate?: boolean;
  }) => {
    const { data } = await apiClient.post<{
      transcript: string;
      source_language: string;
      speech_api_mode: string;
      translation?: TranslationResponse;
    }>('/voice/transcribe', payload);
    return data;
  },
  voiceTranscribeAudio: async (
    audioFile: File | Blob,
    filename: string,
    targetLanguage: string,
    model = 'auto'
  ) => {
    const formData = new FormData();
    formData.append('audio', audioFile, filename);
    formData.append('target_language', targetLanguage);
    formData.append('model', model);
    formData.append('translate', 'true');
    const { data } = await apiClient.post<{
      transcript: string;
      source_language: string;
      speech_api_mode: string;
      asr?: {
        detected_language: string;
        duration_seconds: number;
        asr_engine: string;
        model_size: string;
      };
      translation?: TranslationResponse;
    }>('/voice/transcribe', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 60000,
    });
    return data;
  },
  getVoiceStatus: async () => {
    const { data } = await apiClient.get<{
      installed: boolean;
      engine: string;
      model_size: string;
      loaded: boolean;
      requires_api_key: boolean;
      allowed_extensions: string[];
      max_size_mb: number;
    }>('/voice/status');
    return data;
  },
  getModelStatus: async () => {
    const { data } = await apiClient.get('/model/status');
    return data;
  },
  getHealth: async () => {
    const { data } = await apiClient.get<{
      status: string;
      database_mode: string;
      database?: DatabaseStatus;
      trained_neural_languages: string[];
      timestamp: string;
    }>('/health');
    return data;
  },
};

export const trainingApi = {
  getJobs: async () => {
    const { data } = await apiClient.get<{ has_running_job: boolean; jobs: TrainingJob[] }>(
      '/training/jobs'
    );
    return data;
  },
  startJob: async (payload: {
    target_language: string;
    architecture: 'baseline' | 'bahdanau' | 'luong';
    epochs: number;
    batch_size: number;
    embedding_dim: number;
    units: number;
    learning_rate: number;
  }) => {
    const { data } = await apiClient.post<{ message: string; job: TrainingJob }>(
      '/training/jobs',
      payload
    );
    return data;
  },
  getExperiments: async () => {
    const { data } = await apiClient.get<{
      experiments: Array<{
        language: string;
        language_name: string;
        architecture: string;
        corpus_bleu: number;
        bleu_1: number;
        bleu_2: number;
        test_samples: number;
        best_train_loss: number;
        best_val_loss: number;
        epochs_completed: number;
        best_epoch: number;
        embedding_dim?: number;
        encoder_units?: number;
        decoder_units?: number;
        batch_size?: number;
        learning_rate?: number;
        total_parameters: number;
        training_seconds: number;
      }>;
    }>('/training/experiments');
    return data;
  },
};

export const phrasebookApi = {
  list: async (params?: { category?: string; language?: string; q?: string }) => {
    const { data } = await apiClient.get<{
      total: number;
      categories: string[];
      phrases: PhraseItem[];
    }>('/phrasebook', { params });
    return data;
  },
  getEmergency: async (language = 'hi') => {
    const { data } = await apiClient.get<{
      language: string;
      groups: EmergencyGroup[];
      helplines: Array<{ label: string; number: string }>;
    }>('/emergency', { params: { language } });
    return data;
  },
};

export const historyApi = {
  list: async (params?: { language?: string; q?: string; date?: string }) => {
    const { data } = await apiClient.get<{ total: number; items: HistoryItem[] }>('/history', {
      params,
    });
    return data;
  },
  save: async (payload: {
    source_text: string;
    translated_text: string;
    source_language: string;
    target_language: string;
    model_name: string;
  }) => {
    const { data } = await apiClient.post<{ item: HistoryItem }>('/history', payload);
    return data.item;
  },
  remove: async (id: string) => {
    const { data } = await apiClient.delete(`/history/${id}`);
    return data;
  },
  clear: async () => {
    const { data } = await apiClient.delete('/history');
    return data;
  },
};

export const favoritesApi = {
  list: async () => {
    const { data } = await apiClient.get<{ total: number; items: FavoriteItem[] }>('/favorites');
    return data;
  },
  add: async (payload: {
    phrase: string;
    translated_text: string;
    category: string;
    language: string;
  }) => {
    const { data } = await apiClient.post('/favorites', payload);
    return data;
  },
  remove: async (id: string) => {
    const { data } = await apiClient.delete(`/favorites/${id}`);
    return data;
  },
};

export const analyticsApi = {
  getModelAnalytics: async (language = 'hi') => {
    const { data } = await apiClient.get<ModelAnalyticsResponse>('/analytics', {
      params: { language },
    });
    return data;
  },
  getDashboard: async () => {
    const { data } = await apiClient.get<DashboardStatsResponse>('/dashboard');
    return data;
  },
};
