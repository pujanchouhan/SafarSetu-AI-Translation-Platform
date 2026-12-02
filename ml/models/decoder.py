"""LSTM Decoder supporting Baseline (no attention), Bahdanau Attention, and Luong Attention."""

import tensorflow as tf

from ml.models.attention import BahdanauAttention, LuongAttention


@tf.keras.utils.register_keras_serializable(package="SafarSetu")
class Decoder(tf.keras.layers.Layer):
    """Step-wise LSTM decoder for Seq2Seq NMT with selectable attention architecture."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        dec_units: int,
        architecture: str = "bahdanau",
        dropout_rate: float = 0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if architecture not in ("baseline", "bahdanau", "luong"):
            raise ValueError(f"Unsupported architecture: {architecture}")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.dec_units = dec_units
        self.architecture = architecture
        self.dropout_rate = dropout_rate

        self.embedding = tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            name="target_embedding",
        )
        self.dropout = tf.keras.layers.Dropout(dropout_rate, name="decoder_dropout")
        self.lstm = tf.keras.layers.LSTM(
            dec_units,
            return_sequences=True,
            return_state=True,
            recurrent_initializer="glorot_uniform",
            name="decoder_lstm",
        )

        if architecture == "bahdanau":
            self.attention = BahdanauAttention(dec_units, name="bahdanau_attention")
        elif architecture == "luong":
            self.attention = LuongAttention(dec_units, name="luong_attention")
            self.luong_combine = tf.keras.layers.Dense(
                dec_units, activation="tanh", name="luong_attentional_dense"
            )
        else:
            self.attention = None

        self.fc = tf.keras.layers.Dense(vocab_size, name="vocab_projection")

    def call(
        self,
        target_token: tf.Tensor,
        state_h: tf.Tensor,
        state_c: tf.Tensor,
        enc_outputs: tf.Tensor,
        pad_mask: tf.Tensor | None = None,
        training: bool = False,
    ):
        """Run one decoding time step.

        Args:
            target_token: Integer tensor of shape (batch, 1).
            state_h: Previous hidden state (batch, dec_units).
            state_c: Previous cell state (batch, dec_units).
            enc_outputs: Encoder hidden states (batch, src_len, enc_units).
            pad_mask: Source padding mask (batch, src_len).
        """
        x = self.embedding(target_token)  # (batch, 1, embedding_dim)
        x = self.dropout(x, training=training)

        if self.architecture == "bahdanau":
            context_vector, attention_weights = self.attention(
                query=state_h, values=enc_outputs, pad_mask=pad_mask
            )
            lstm_input = tf.concat([tf.expand_dims(context_vector, 1), x], axis=-1)
            output, next_h, next_c = self.lstm(
                lstm_input, initial_state=[state_h, state_c], training=training
            )
            output = tf.squeeze(output, axis=1)
            logits = self.fc(tf.concat([output, context_vector], axis=-1))
        elif self.architecture == "luong":
            output, next_h, next_c = self.lstm(
                x, initial_state=[state_h, state_c], training=training
            )
            output = tf.squeeze(output, axis=1)
            context_vector, attention_weights = self.attention(
                query=output, values=enc_outputs, pad_mask=pad_mask
            )
            attentional_hidden = self.luong_combine(tf.concat([context_vector, output], axis=-1))
            logits = self.fc(attentional_hidden)
        else:
            output, next_h, next_c = self.lstm(
                x, initial_state=[state_h, state_c], training=training
            )
            output = tf.squeeze(output, axis=1)
            logits = self.fc(output)
            src_len = tf.shape(enc_outputs)[1]
            batch_size = tf.shape(target_token)[0]
            attention_weights = tf.zeros((batch_size, src_len), dtype=tf.float32)

        return logits, next_h, next_c, attention_weights

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "vocab_size": self.vocab_size,
                "embedding_dim": self.embedding_dim,
                "dec_units": self.dec_units,
                "architecture": self.architecture,
                "dropout_rate": self.dropout_rate,
            }
        )
        return config
