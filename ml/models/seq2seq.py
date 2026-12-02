"""Unified Sequence-to-Sequence NMT model with Teacher Forcing and Greedy Decoding."""

from typing import List, Optional, Set, Tuple
import numpy as np
import tensorflow as tf

from ml.config.model_config import SPECIAL_TOKENS
from ml.models.decoder import Decoder
from ml.models.encoder import Encoder


def masked_sparse_categorical_crossentropy(y_true: tf.Tensor, y_pred_logits: tf.Tensor) -> tf.Tensor:
    """Compute cross-entropy loss ignoring <PAD> (id 0) positions."""
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")
    per_token_loss = loss_fn(y_true, y_pred_logits)
    mask = tf.cast(tf.not_equal(y_true, SPECIAL_TOKENS["<PAD>"]), dtype=per_token_loss.dtype)
    masked_loss = per_token_loss * mask
    return tf.reduce_sum(masked_loss) / tf.maximum(tf.reduce_sum(mask), 1.0)


def masked_token_accuracy(y_true: tf.Tensor, y_pred_logits: tf.Tensor) -> tf.Tensor:
    """Compute token accuracy ignoring <PAD> (id 0) positions."""
    preds = tf.argmax(y_pred_logits, axis=-1, output_type=y_true.dtype)
    matches = tf.cast(tf.equal(y_true, preds), tf.float32)
    mask = tf.cast(tf.not_equal(y_true, SPECIAL_TOKENS["<PAD>"]), tf.float32)
    return tf.reduce_sum(matches * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


class Seq2SeqNMT(tf.keras.Model):
    """Encoder-Decoder LSTM NMT supporting baseline, Bahdanau, and Luong attention."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embedding_dim: int = 128,
        enc_units: int = 192,
        dec_units: int = 192,
        architecture: str = "bahdanau",
        dropout_rate: float = 0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.embedding_dim = embedding_dim
        self.enc_units = enc_units
        self.dec_units = dec_units
        self.architecture = architecture
        self.dropout_rate = dropout_rate

        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            embedding_dim=embedding_dim,
            enc_units=enc_units,
            dropout_rate=dropout_rate,
        )
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            embedding_dim=embedding_dim,
            dec_units=dec_units,
            architecture=architecture,
            dropout_rate=dropout_rate,
        )

    def call(self, inputs, training: bool = False):
        """Forward pass using teacher forcing over (encoder_input, decoder_input)."""
        enc_inputs, dec_inputs = inputs
        enc_outputs, state_h, state_c, pad_mask = self.encoder(enc_inputs, training=training)

        dec_steps = dec_inputs.shape[1]
        if dec_steps is None:
            raise ValueError("Decoder input sequence length must be statically known.")

        logits_steps = []
        for t in range(int(dec_steps)):
            dec_tok = dec_inputs[:, t : t + 1]
            step_logits, state_h, state_c, _ = self.decoder(
                dec_tok,
                state_h,
                state_c,
                enc_outputs,
                pad_mask=pad_mask,
                training=training,
            )
            logits_steps.append(step_logits)

        # Stack -> (batch, dec_steps, vocab)
        return tf.stack(logits_steps, axis=1)

    def build_model_graph(self, src_len: int, tgt_len: int) -> None:
        """Run a dummy forward pass so weights are initialized before loading/saving."""
        dummy_src = tf.zeros((1, src_len), dtype=tf.int32)
        dummy_tgt = tf.zeros((1, tgt_len), dtype=tf.int32)
        _ = self((dummy_src, dummy_tgt), training=False)

    def greedy_decode(
        self,
        enc_input: np.ndarray,
        max_target_len: int,
        punctuation_ids: Optional[Set[int]] = None,
        min_decode_steps: int = 1,
    ) -> Tuple[List[int], np.ndarray]:
        """Run greedy inference on a single source sequence (shape (1, src_len)).

        Safeguards against premature <EOS> at step 0, <PAD>/<SOS>/<UNK> emission,
        and punctuation/token repetition loops.

        Returns:
            predicted_ids: List of generated target token IDs (excluding <SOS>, stopping at <EOS>).
            attention_matrix: Array of shape (generated_len, src_len) with attention weights.
        """
        enc_tensor = tf.convert_to_tensor(enc_input, dtype=tf.int32)
        enc_outputs, state_h, state_c, pad_mask = self.encoder(enc_tensor, training=False)

        dec_token = tf.constant([[SPECIAL_TOKENS["<SOS>"]]], dtype=tf.int32)
        predicted_ids: List[int] = []
        attention_rows: List[np.ndarray] = []
        punct_set = punctuation_ids or set()
        has_content_word = False

        pad_id = SPECIAL_TOKENS["<PAD>"]
        sos_id = SPECIAL_TOKENS["<SOS>"]
        eos_id = SPECIAL_TOKENS["<EOS>"]
        unk_id = SPECIAL_TOKENS["<UNK>"]

        for step in range(max_target_len):
            logits, state_h, state_c, attn_weights = self.decoder(
                dec_token,
                state_h,
                state_c,
                enc_outputs,
                pad_mask=pad_mask,
                training=False,
            )
            step_logits = logits[0].numpy().astype(np.float64, copy=True)

            # Never emit <PAD> or <SOS>
            step_logits[pad_id] = -1e9
            step_logits[sos_id] = -1e9

            # Prefer known vocabulary tokens over <UNK> whenever real words exist
            if step_logits.shape[0] > 4:
                step_logits[unk_id] -= 12.0

            # Prevent premature <EOS> before minimum content steps
            if step < min_decode_steps or not has_content_word:
                step_logits[eos_id] = -1e9

            # Prevent punctuation before any real word has been generated
            if not has_content_word:
                for pid in punct_set:
                    if 0 <= pid < step_logits.shape[0]:
                        step_logits[pid] = -1e9

            # Penalize immediate token repetition and cap consecutive repeats
            if predicted_ids:
                last_id = predicted_ids[-1]
                if last_id in punct_set:
                    # Never repeat punctuation tokens back-to-back (e.g. ",,," or "...")
                    step_logits[last_id] = -1e9
                elif len(predicted_ids) >= 2 and predicted_ids[-2] == last_id:
                    step_logits[last_id] = -1e9
                else:
                    step_logits[last_id] -= 1.5

            next_id = int(np.argmax(step_logits))
            if next_id == eos_id:
                break

            predicted_ids.append(next_id)
            attention_rows.append(attn_weights[0].numpy())
            if next_id not in punct_set and next_id != unk_id:
                has_content_word = True

            # Stop naturally after terminal punctuation if we already have content words
            if has_content_word and next_id in punct_set and step >= 2:
                break

            dec_token = tf.constant([[next_id]], dtype=tf.int32)

        if attention_rows:
            attn_matrix = np.stack(attention_rows, axis=0)
        else:
            attn_matrix = np.zeros((0, enc_input.shape[1]), dtype=np.float32)

        return predicted_ids, attn_matrix
