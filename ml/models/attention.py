"""Bahdanau (Additive) and Luong (Multiplicative) Attention layers with source padding mask."""

import tensorflow as tf


def _masked_softmax(scores: tf.Tensor, pad_mask: tf.Tensor) -> tf.Tensor:
    """Apply softmax along sequence axis while zeroing out <PAD> positions."""
    # scores: (batch, seq_len, 1), pad_mask: (batch, seq_len)
    mask = tf.expand_dims(pad_mask, axis=-1)
    very_negative = tf.constant(-1e9, dtype=scores.dtype)
    masked_scores = tf.where(mask > 0.5, scores, very_negative)
    weights = tf.nn.softmax(masked_scores, axis=1)
    return weights


@tf.keras.utils.register_keras_serializable(package="SafarSetu")
class BahdanauAttention(tf.keras.layers.Layer):
    """Additive attention mechanism (Bahdanau et al., 2015)."""

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.W1 = tf.keras.layers.Dense(units, use_bias=False, name="bahdanau_w1")
        self.W2 = tf.keras.layers.Dense(units, use_bias=False, name="bahdanau_w2")
        self.V = tf.keras.layers.Dense(1, use_bias=False, name="bahdanau_v")

    def call(
        self,
        query: tf.Tensor,
        values: tf.Tensor,
        pad_mask: tf.Tensor | None = None,
    ):
        """Compute context vector and attention weights.

        Args:
            query: Decoder hidden state (batch, dec_units).
            values: Encoder output sequence (batch, src_len, enc_units).
            pad_mask: Binary float mask (batch, src_len), 1 for real tokens, 0 for <PAD>.
        """
        query_with_time = tf.expand_dims(query, 1)  # (batch, 1, dec_units)
        score = self.V(tf.nn.tanh(self.W1(values) + self.W2(query_with_time)))  # (batch, src_len, 1)

        if pad_mask is not None:
            attention_weights = _masked_softmax(score, pad_mask)
        else:
            attention_weights = tf.nn.softmax(score, axis=1)

        context_vector = tf.reduce_sum(attention_weights * values, axis=1)  # (batch, enc_units)
        return context_vector, tf.squeeze(attention_weights, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config


@tf.keras.utils.register_keras_serializable(package="SafarSetu")
class LuongAttention(tf.keras.layers.Layer):
    """Multiplicative (general) attention mechanism (Luong et al., 2015)."""

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.Wa = tf.keras.layers.Dense(units, use_bias=False, name="luong_wa")

    def call(
        self,
        query: tf.Tensor,
        values: tf.Tensor,
        pad_mask: tf.Tensor | None = None,
    ):
        """Compute Luong general attention context vector and alignment weights.

        Args:
            query: Current decoder hidden state h_t (batch, dec_units).
            values: Encoder hidden states h_s (batch, src_len, enc_units).
            pad_mask: Binary float mask (batch, src_len).
        """
        # Transform encoder states -> (batch, src_len, dec_units)
        projected_values = self.Wa(values)
        query_with_time = tf.expand_dims(query, 1)  # (batch, 1, dec_units)
        # Dot product per time step -> (batch, src_len, 1)
        score = tf.matmul(projected_values, query_with_time, transpose_b=True)

        if pad_mask is not None:
            attention_weights = _masked_softmax(score, pad_mask)
        else:
            attention_weights = tf.nn.softmax(score, axis=1)

        context_vector = tf.reduce_sum(attention_weights * values, axis=1)  # (batch, enc_units)
        return context_vector, tf.squeeze(attention_weights, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config
