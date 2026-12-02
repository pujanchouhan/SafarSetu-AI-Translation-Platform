export interface User {
  id: string;
  username: string;
  email: string;
  created_at?: string;
}

export interface LanguageMeta {
  code: string;
  name: string;
  native_name: string;
  script: string;
  speech_lang: string;
  neural_model_available: boolean;
  trained_architectures: string[];
  phrasebook_available: boolean;
  phrasebook_count: number;
}

export interface PhrasebookMatch {
  match_type: 'exact' | 'normalized' | 'fuzzy';
  confidence: number;
  matched_english: string;
  translated_text: string;
  transliteration: string;
  category: string;
}

export interface TranslationResponse {
  success: boolean;
  source_text: string;
  source_language: string;
  target_language: string;
  translated_text: string;
  transliteration?: string;
  engine: 'neural_nmt' | 'phrasebook_fallback' | 'unavailable';
  translation_source: string;
  is_predefined_phrasebook: boolean;
  neural_model_available: boolean;
  model_name: string;
  architecture?: string;
  checkpoint_variant?: 'finetuned' | 'original';
  fallback_reason?: string;
  oov_warning?: string | null;
  low_confidence?: boolean;
  out_of_domain?: boolean;
  suggestions?: string[];
  phrasebook_match?: PhrasebookMatch;
  neural_attempt?: {
    architecture: string;
    raw_output: string;
    oov_tokens: string[];
    oov_ratio: number;
  };
  source_tokens: string[];
  target_tokens: string[];
  attention_matrix: number[][];
  oov_tokens: string[];
  oov_ratio: number;
  history_id?: string;
  error?: string;
}

export interface PhraseItem {
  id: string;
  category: string;
  emergency: boolean;
  english: string;
  translations: Record<
    string,
    {
      text: string;
      transliteration: string;
    }
  >;
}

export interface EmergencyPhrase {
  id: string;
  english: string;
  translated: string;
  transliteration: string;
  category: string;
  emergency: boolean;
}

export interface EmergencyGroup {
  id: string;
  title: string;
  description: string;
  urgency: 'critical' | 'high' | 'medium';
  language: string;
  phrases: EmergencyPhrase[];
}

export interface HistoryItem {
  id: string;
  user_id?: string;
  source_text: string;
  translated_text: string;
  source_language: string;
  target_language: string;
  model_name: string;
  engine?: string;
  created_at: string;
}

export interface FavoriteItem {
  id: string;
  phrase: string;
  translated_text: string;
  category: string;
  language: string;
  created_at: string;
}

export interface EpochPoint {
  epoch: number;
  loss: number;
  val_loss: number | null;
  accuracy: number | null;
  val_accuracy: number | null;
}

export interface SampleTranslation {
  english: string;
  reference: string;
  predicted: string;
  category: string;
  oov_tokens: string[];
  source_tokens: string[];
  target_tokens: string[];
  attention_matrix: number[][];
}

export interface ArchitectureAnalytics {
  trained: boolean;
  metadata: {
    target_lang: string;
    architecture: string;
    embedding_dim?: number;
    encoder_units?: number;
    decoder_units?: number;
    batch_size?: number;
    learning_rate?: number;
    dropout_rate?: number;
    epochs_requested: number;
    epochs_completed: number;
    best_epoch: number;
    best_train_loss: number;
    best_val_loss: number;
    final_train_accuracy: number;
    final_val_accuracy: number;
    train_samples: number;
    validation_samples: number;
    src_vocab_size: number;
    tgt_vocab_size: number;
    total_parameters: number;
    training_seconds: number;
  } | null;
  epochs_series: EpochPoint[];
  evaluation: {
    corpus_bleu: number;
    bleu_1: number;
    bleu_2: number;
    brevity_penalty: number;
    test_samples: number;
    sacrebleu_signature: string;
  } | null;
  sample_translations: SampleTranslation[];
}

export interface AttentionComparisonItem {
  english: string;
  reference: string;
  category: string;
  bahdanau: SampleTranslation;
  luong: SampleTranslation;
}

export interface TrainingJob {
  job_id: string;
  target_language: string;
  language_name: string;
  architecture: 'baseline' | 'bahdanau' | 'luong';
  status: 'queued' | 'running' | 'completed' | 'failed';
  hyperparameters: {
    epochs: number;
    batch_size: number;
    embedding_dim: number;
    encoder_units: number;
    decoder_units: number;
    learning_rate: number;
  };
  current_epoch: number;
  total_epochs: number;
  progress_pct: number;
  latest_metrics: Record<string, number>;
  epoch_history: Array<{
    epoch: number;
    loss?: number;
    val_loss?: number;
    masked_token_accuracy?: number;
    val_masked_token_accuracy?: number;
  }>;
  error?: string | null;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
}

export interface DatabaseStatus {
  database_mode: string;
  is_persistent: boolean;
  storage_type: 'persistent' | 'temporary';
  storage_label: string;
  database_name: string;
  target: string;
  note?: string;
}

export interface ModelAnalyticsResponse {
  language: string;
  language_name: string;
  trained_available: boolean;
  dataset_stats: {
    language: string;
    language_name: string;
    total_verified_pairs: number;
    train_pairs: number;
    validation_pairs: number;
    test_pairs: number;
    categories: Record<string, number>;
  } | null;
  comparison: {
    language: string;
    models: Record<
      string,
      {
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
      }
    >;
  } | null;
  architectures: Record<string, ArchitectureAnalytics>;
  sample_translations: SampleTranslation[];
  attention_comparison?: AttentionComparisonItem[];
}

export interface DashboardStatsResponse {
  total_translations: number;
  supported_languages_count: number;
  saved_phrases_count: number;
  phrasebook_total_count: number;
  recent_activity_count: number;
  language_usage: Array<{ code: string; name: string; count: number }>;
  activity_series: Array<{ date: string; translations: number }>;
  recent_translations: HistoryItem[];
  database?: DatabaseStatus;
}
