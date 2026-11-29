import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import json
import config
from data_utils import (load_and_merge_data, preprocess_features, split_data, scale_splits,
                        create_dataset, save_model_and_metadata)

np.random.seed(config.RANDOM_SEED)
tf.random.set_seed(config.RANDOM_SEED)


def build_generator(latent_dim, condition_dim, output_dim):
    noise_input = layers.Input(shape=(latent_dim,))
    condition_input = layers.Input(shape=(condition_dim,))

    x = layers.Concatenate()([noise_input, condition_input])

    x = layers.Dense(2048, kernel_initializer='he_normal')(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(1024, kernel_initializer='he_normal')(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(512, kernel_initializer='he_normal')(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(256, kernel_initializer='he_normal')(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.LayerNormalization()(x)

    output = layers.Dense(output_dim)(x)

    return Model([noise_input, condition_input], output)


def build_discriminator(input_dim, condition_dim):
    target_input = layers.Input(shape=(input_dim,))
    condition_input = layers.Input(shape=(condition_dim,))

    x = layers.Concatenate()([target_input, condition_input])
    x = layers.Dense(1024, kernel_initializer='he_normal')(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(512, kernel_initializer='he_normal')(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(64, kernel_initializer='he_normal')(x)
    x = layers.LeakyReLU(0.1)(x)

    output = layers.Dense(1)(x)

    return Model([target_input, condition_input], output)


def discriminator_loss(real_logits, fake_logits):
    real_loss = tf.keras.losses.binary_crossentropy(
        tf.ones_like(real_logits), real_logits, from_logits=True)
    fake_loss = tf.keras.losses.binary_crossentropy(
        tf.zeros_like(fake_logits), fake_logits, from_logits=True)
    return tf.reduce_mean(real_loss + fake_loss)


def generator_loss(fake_logits, generated_y, real_target, mse_weight):
    gan_loss = tf.keras.losses.binary_crossentropy(
        tf.ones_like(fake_logits), fake_logits, from_logits=True)
    gan_loss = tf.reduce_mean(gan_loss)
    mse = tf.reduce_mean(tf.keras.losses.mse(real_target, generated_y))
    return gan_loss + mse_weight * mse


@tf.function
def train_step(X_batch, y_batch, generator, discriminator,
               gen_optimizer, disc_optimizer, latent_dim, mse_weight):
    noise = tf.random.normal([tf.shape(X_batch)[0], latent_dim])

    with tf.GradientTape() as disc_tape:
        generated_y = generator([noise, X_batch], training=True)
        real_logits = discriminator([y_batch, X_batch], training=True)
        fake_logits = discriminator([generated_y, X_batch], training=True)
        disc_loss = discriminator_loss(real_logits, fake_logits)

    disc_grads = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
    disc_optimizer.apply_gradients(zip(disc_grads, discriminator.trainable_variables))

    with tf.GradientTape() as gen_tape:
        generated_y = generator([noise, X_batch], training=True)
        fake_logits = discriminator([generated_y, X_batch], training=True)
        gen_loss = generator_loss(fake_logits, generated_y, y_batch, mse_weight)

    gen_grads = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gen_optimizer.apply_gradients(zip(gen_grads, generator.trainable_variables))

    return gen_loss, disc_loss


def main():
    merged, transcript_cols, struct_cols = load_and_merge_data(
        config.DATA_PATHS['struct'], config.DATA_PATHS['transcript'])

    processed = preprocess_features(merged, struct_cols, transcript_cols)

    X = processed['X_condition']
    y = processed['y_target']
    metadata = processed['metadata']

    raw_splits = split_data(X, y, config.DATA_CONFIG, merged, random_seed=config.SPLIT_SEED)

    splits, scalers = scale_splits(raw_splits)

    train_dataset = create_dataset(
        splits['train']['X'], splits['train']['y'],
        batch_size=config.TRAIN_CONFIG['batch_size'],
        shuffle=True, seed=config.RANDOM_SEED
    )

    condition_dim = X.shape[1]
    output_dim = y.shape[1]
    latent_dim = config.TRAIN_CONFIG['latent_dim']

    generator = build_generator(latent_dim, condition_dim, output_dim)
    discriminator = build_discriminator(output_dim, condition_dim)

    gen_opt = tf.keras.optimizers.Adam(
        learning_rate=config.TRAIN_CONFIG['learning_rate'],
        beta_1=config.MODEL_CONFIG['gan']['beta_1']
    )
    disc_opt = tf.keras.optimizers.Adam(
        learning_rate=config.TRAIN_CONFIG['learning_rate'],
        beta_1=config.MODEL_CONFIG['gan']['beta_1']
    )

    save_path = os.path.join(config.SAVE_BASE, 'GAN')

    history = {'gen_loss': [], 'disc_loss': []}
    mse_weight = config.MODEL_CONFIG['gan']['mse_weight']

    for epoch in range(config.TRAIN_CONFIG['epochs']):
        gen_losses, disc_losses = [], []

        for X_batch, y_batch in train_dataset:
            g_loss, d_loss = train_step(
                X_batch, y_batch, generator, discriminator,
                gen_opt, disc_opt, latent_dim, mse_weight
            )
            gen_losses.append(g_loss.numpy())
            disc_losses.append(d_loss.numpy())

        history['gen_loss'].append(np.mean(gen_losses))
        history['disc_loss'].append(np.mean(disc_losses))

    save_model_and_metadata(generator, scalers, metadata, save_path, 'gan_generator')

    with open(os.path.join(save_path, 'training_history.json'), 'w') as f:
        json_history = {k: [float(x) for x in v] for k, v in history.items()}
        json.dump(json_history, f, indent=2)


if __name__ == "__main__":
    main()
