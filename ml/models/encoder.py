"""LSTM Encoder for SafarSetu Seq2Seq Neural Machine Translation."""

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="SafarSetu")
class Encoder(tf.keras.layers.Layer):
    """Embeds English source tokens and encodes them with an LSTM layer."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        enc_units: int,
        dropout_rate: float = 0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.enc_units = enc_units
        self.dropout_rate = dropout_rate

        self.embedding = tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            mask_zero=True,
            name="source_embedding",
        )
        self.dropout = tf.keras.layers.Dropout(dropout_rate, name="encoder_dropout")
        self.lstm = tf.keras.layers.LSTM(
            enc_units,
            return_sequences=True,
            return_state=True,
            recurrent_initializer="glorot_uniform",
            name="encoder_lstm",
        )

    def call(self, inputs: tf.Tensor, training: bool = False):
        """Return encoder sequence outputs, final hidden state, final cell state, and pad mask."""
        pad_mask = tf.cast(tf.not_equal(inputs, 0), tf.float32)
        x = self.embedding(inputs)
        x = self.dropout(x, training=training)
        lstm_mask = tf.not_equal(inputs, 0)
        outputs, state_h, state_c = self.lstm(x, mask=lstm_mask, training=training)
        return outputs, state_h, state_c, pad_mask

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "vocab_size": self.vocab_size,
                "embedding_dim": self.embedding_dim,
                "enc_units": self.enc_units,
                "dropout_rate": self.dropout_rate,
            }
        )
        return config
