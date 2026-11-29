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


class CVAE(Model):
    def __init__(self, x_dim, y_dim, latent_dim, encoder_dims, decoder_dims, kl_beta=1.0, **kwargs):
        super().__init__(**kwargs)

        def build_encoder(name):
            net = [layers.Dense(d, activation='relu', kernel_initializer='he_normal') for d in encoder_dims]
            net.append(layers.Dense(latent_dim * 2))
            return tf.keras.Sequential(net, name=name)

        self.posterior_encoder = build_encoder('posterior_encoder')
        self.prior_encoder = build_encoder('prior_encoder')

        dec = [layers.Dense(d, activation='relu', kernel_initializer='he_normal') for d in decoder_dims]
        dec.append(layers.Dense(y_dim))
        self.decoder = tf.keras.Sequential(dec, name='decoder')

    def sample(self, mean, log_var):
        return mean + tf.exp(0.5 * log_var) * tf.random.normal(tf.shape(mean))

    def encode_posterior(self, x, y):
        mean, log_var = tf.split(self.posterior_encoder(tf.concat([x, y], axis=1)), 2, axis=1)
        return mean, tf.clip_by_value(log_var, -10.0, 2.0)

    def encode_prior(self, x):
        mean, log_var = tf.split(self.prior_encoder(x), 2, axis=1)
        return mean, tf.clip_by_value(log_var, -10.0, 2.0)

    def decode(self, z, x):
        y = self.decoder(tf.concat([z, x], axis=1))
        return 12.0 * tf.tanh(y / 12.0)

    def call(self, x, y, training=False):
        post_mean, post_log_var = self.encode_posterior(x, y)
        prior_mean, prior_log_var = self.encode_prior(x)
        post_z = self.sample(post_mean, post_log_var) if training else post_mean
        prior_z = self.sample(prior_mean, prior_log_var) if training else prior_mean
        post_pred = self.decode(post_z, x)
        prior_pred = self.decode(prior_z, x)
        return post_pred, prior_pred, post_mean, post_log_var, prior_mean, prior_log_var


def vae_loss(y_true, post_pred, prior_pred, post_mean, post_log_var,
             prior_mean, prior_log_var, kl_beta, prior_recon_weight):
    post_recon = tf.reduce_mean(tf.reduce_sum(tf.square(y_true - post_pred), axis=1))
    prior_recon = tf.reduce_mean(tf.reduce_sum(tf.square(y_true - prior_pred), axis=1))
    post_var, prior_var = tf.exp(post_log_var), tf.exp(prior_log_var)

    kl = 0.5 * tf.reduce_mean(tf.reduce_sum(
        prior_log_var - post_log_var +
        (post_var + tf.square(post_mean - prior_mean)) / (prior_var + 1e-8) - 1.0,
        axis=1
    ))

    total = post_recon + prior_recon_weight * prior_recon + kl_beta * kl
    return total, post_recon, prior_recon, kl


@tf.function
def train_step(x_batch, y_batch, model, optimizer, kl_beta, prior_recon_weight):
    with tf.GradientTape() as tape:
        outputs = model(x_batch, y_batch, training=True)
        total, post_recon, prior_recon, kl = vae_loss(y_batch, *outputs, kl_beta, prior_recon_weight)

    gradients = tape.gradient(total, model.trainable_variables)
    gradients_vars = [(g, v) for g, v in zip(gradients, model.trainable_variables) if g is not None]
    optimizer.apply_gradients(gradients_vars)
    return total, post_recon, prior_recon, kl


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

    cvae = CVAE(
        x_dim=condition_dim,
        y_dim=output_dim,
        latent_dim=latent_dim,
        encoder_dims=config.MODEL_CONFIG['vae']['encoder_dims'],
        decoder_dims=config.MODEL_CONFIG['vae']['decoder_dims'],
        kl_beta=config.MODEL_CONFIG['vae']['kl_beta']
    )
    dummy_X = tf.random.normal([1, condition_dim])
    dummy_y = tf.random.normal([1, output_dim])
    _ = cvae(dummy_X, dummy_y)

    optimizer = tf.keras.optimizers.Adam(learning_rate=config.TRAIN_CONFIG['learning_rate'], clipnorm=1.0)

    save_path = os.path.join(config.SAVE_BASE, 'VAE')

    history = {'total_loss': [], 'recon_loss': [], 'prior_recon_loss': [], 'kl_loss': []}

    target_beta = config.MODEL_CONFIG['vae']['kl_beta']
    prior_recon_weight = config.MODEL_CONFIG['vae']['prior_recon_weight']
    warmup_epochs = 150

    for epoch in range(config.TRAIN_CONFIG['epochs']):
        kl_beta = target_beta * min(1.0, (epoch + 1) / warmup_epochs)
        total_losses, post_losses, prior_losses, kl_losses = [], [], [], []

        for x_batch, y_batch in train_dataset:
            total, post_recon, prior_recon, kl = train_step(
                x_batch, y_batch, cvae, optimizer, kl_beta, prior_recon_weight
            )
            total_losses.append(total.numpy())
            post_losses.append(post_recon.numpy())
            prior_losses.append(prior_recon.numpy())
            kl_losses.append(kl.numpy())

        history['total_loss'].append(np.mean(total_losses))
        history['recon_loss'].append(np.mean(post_losses))
        history['prior_recon_loss'].append(np.mean(prior_losses))
        history['kl_loss'].append(np.mean(kl_losses))

    save_model_and_metadata(cvae, scalers, metadata, save_path, 'vae')

    with open(os.path.join(save_path, 'training_history.json'), 'w') as f:
        json_history = {k: [float(x) for x in v] for k, v in history.items()}
        json.dump(json_history, f, indent=2)


if __name__ == "__main__":
    main()
