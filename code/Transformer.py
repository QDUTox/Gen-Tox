import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import json

import config
from data_utils import (load_and_merge_data, preprocess_features, split_data, scale_splits,
                        save_model_and_metadata)

np.random.seed(config.RANDOM_SEED)
tf.random.set_seed(config.RANDOM_SEED)


class MultiHeadSelfAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.projection_dim = embed_dim // num_heads

        self.query_dense = layers.Dense(embed_dim)
        self.key_dense = layers.Dense(embed_dim)
        self.value_dense = layers.Dense(embed_dim)
        self.combine_heads = layers.Dense(embed_dim)

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        seq_length = tf.shape(inputs)[1]

        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)

        def split_heads(x):
            x = tf.reshape(x, (batch_size, seq_length, self.num_heads, self.projection_dim))
            return tf.transpose(x, perm=[0, 2, 1, 3])

        query = split_heads(query)
        key = split_heads(key)
        value = split_heads(value)

        attention_scores = tf.matmul(query, key, transpose_b=True)
        attention_scores /= tf.math.sqrt(tf.cast(self.projection_dim, tf.float32))
        attention_weights = tf.nn.softmax(attention_scores, axis=-1)
        attention_output = tf.matmul(attention_weights, value)

        attention_output = tf.transpose(attention_output, perm=[0, 2, 1, 3])
        attention_output = tf.reshape(attention_output, (batch_size, seq_length, self.embed_dim))

        return self.combine_heads(attention_output)


def feed_forward_network(embed_dim, ff_dim):
    return tf.keras.Sequential([
        layers.Dense(ff_dim, activation="relu", kernel_initializer='he_normal'),
        layers.Dense(embed_dim, kernel_initializer='he_normal'),
    ])


class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super().__init__()
        self.att = MultiHeadSelfAttention(embed_dim, num_heads)
        self.ffn = feed_forward_network(embed_dim, ff_dim)
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training):
        attn_output = self.att(inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)


class TransformerModel(Model):
    def __init__(self, output_dim, struct_dim, latent_dim, embed_dim=64, num_heads=4, ff_dim=256, num_layers=2):
        super().__init__()

        assert struct_dim % 38 == 0
        self.token_dim = struct_dim // 38

        self.input_proj = tf.keras.Sequential([
            layers.Dense(16, activation="relu"),
            layers.Dense(embed_dim)])

        self.input_norm = layers.LayerNormalization()

        self.pos_embedding = layers.Embedding(input_dim=self.token_dim, output_dim=embed_dim)

        self.condition_proj = tf.keras.Sequential([
            layers.Dense(embed_dim, activation="relu"),
            layers.Dense(embed_dim * 2)])

        self.encoder_layers = [TransformerEncoder(embed_dim, num_heads, ff_dim)
                               for _ in range(num_layers)]

        self.pool = layers.GlobalAveragePooling1D()

        self.output_proj = layers.Dense(output_dim, kernel_initializer='he_normal')

    def call(self, inputs, training=False):
        struct_x, dose_x, noise_z = inputs

        x = tf.reshape(struct_x, (-1, self.token_dim, 38))
        x = self.input_norm(self.input_proj(x))

        positions = tf.range(self.token_dim)
        x = x + tf.expand_dims(self.pos_embedding(positions), axis=0)

        condition = tf.concat([dose_x, noise_z], axis=-1)
        gamma, beta = tf.split(self.condition_proj(condition), 2, axis=-1)
        x = x * (1 + tf.expand_dims(gamma, 1)) + tf.expand_dims(beta, 1)

        for layer in self.encoder_layers:
            x = layer(x, training=training)

        return self.output_proj(self.pool(x))

@tf.function
def train_step(struct_batch, dose_batch, y_batch, model, optimizer, latent_dim):
    noise = tf.random.normal([tf.shape(struct_batch)[0], latent_dim])

    with tf.GradientTape() as tape:
        y_pred = model((struct_batch, dose_batch, noise), training=True)
        loss = tf.reduce_mean(tf.keras.losses.mse(y_batch, y_pred))

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss


def main():
    merged, transcript_cols, struct_cols = load_and_merge_data(
        config.DATA_PATHS['struct'], config.DATA_PATHS['transcript'])

    processed = preprocess_features(merged, struct_cols, transcript_cols)

    X_condition = processed['X_condition']
    y = processed['y_target']
    metadata = processed['metadata']

    raw_splits_condition = split_data(X_condition, y, config.DATA_CONFIG, merged,
                                      random_seed=config.SPLIT_SEED)

    splits_condition, scalers = scale_splits(raw_splits_condition)

    X_train = splits_condition['train']['X']
    y_train = splits_condition['train']['y']
    struct_train = X_train[:, 1:]
    dose_train = X_train[:, [0]]

    train_dataset = tf.data.Dataset.from_tensor_slices(
        ((struct_train, dose_train), y_train)
    )
    train_dataset = train_dataset.shuffle(
        buffer_size=len(y_train),
        seed=config.RANDOM_SEED,
        reshuffle_each_iteration=True
    )
    train_dataset = train_dataset.batch(config.TRAIN_CONFIG['batch_size'],
                                        drop_remainder=False).prefetch(tf.data.AUTOTUNE)

    struct_dim = struct_train.shape[1]
    output_dim = y_train.shape[1]
    latent_dim = config.TRAIN_CONFIG['latent_dim']

    transformer_model = TransformerModel(
        output_dim=output_dim,
        struct_dim=struct_dim,
        latent_dim=latent_dim,
        embed_dim=config.MODEL_CONFIG['transformer']['embed_dim'],
        num_heads=config.MODEL_CONFIG['transformer']['num_heads'],
        ff_dim=config.MODEL_CONFIG['transformer']['ff_dim'],
        num_layers=config.MODEL_CONFIG['transformer']['num_layers']
    )
    dummy_struct = tf.random.normal([1, struct_dim])
    dummy_dose = tf.random.normal([1, 1])
    dummy_noise = tf.random.normal([1, latent_dim])
    _ = transformer_model((dummy_struct, dummy_dose, dummy_noise))

    optimizer = tf.keras.optimizers.Adam(learning_rate=config.TRAIN_CONFIG['learning_rate'])

    save_path = os.path.join(config.SAVE_BASE, 'Transformer')

    history = {'train_loss': []}

    for epoch in range(config.TRAIN_CONFIG['epochs']):
        train_losses = []

        for (struct_batch, dose_batch), y_batch in train_dataset:
            loss = train_step(struct_batch, dose_batch, y_batch, transformer_model, optimizer, latent_dim)
            train_losses.append(loss.numpy())

        history['train_loss'].append(np.mean(train_losses))

    save_model_and_metadata(transformer_model, scalers, metadata, save_path, 'transformer')

    with open(os.path.join(save_path, 'training_history.json'), 'w') as f:
        json_history = {k: [float(x) for x in v] for k, v in history.items()}
        json.dump(json_history, f, indent=2)


if __name__ == "__main__":
    main()
