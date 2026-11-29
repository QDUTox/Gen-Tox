import os
import pickle
import importlib
import numpy as np
import pandas as pd
import tensorflow as tf
import config

MODEL_NAME = 'transformer'  # gan, vae, or transformer
N_SAMPLES = 10
TEST_PATH = r'../data/conditions.csv'  # Please set your own path

np.random.seed(config.RANDOM_SEED)
tf.random.set_seed(config.RANDOM_SEED)

MODEL_INFO = {
    'gan': ('GAN', 'gan_generator.weights.h5'),
    'vae': ('VAE', 'vae.weights.h5'),
    'transformer': ('Transformer', 'transformer.weights.h5')
}

def main():
    model_name = MODEL_NAME.lower()

    assert model_name in MODEL_INFO
    module_name, weights = MODEL_INFO[model_name]
    model_dir = os.path.join(config.SAVE_BASE, module_name)
    weight_path = os.path.join(model_dir, weights)

    with open(os.path.join(model_dir, 'scalers.pkl'), 'rb') as f:
        scalers = pickle.load(f)

    with open(os.path.join(model_dir, 'metadata.pkl'), 'rb') as f:
        metadata = pickle.load(f)

    transcript_cols = metadata['transcript_cols']
    condition_cols = metadata['condition_cols']

    assert condition_cols[0] == 'Dose'

    struct_cols = condition_cols[1:]

    condition_df = pd.read_csv(TEST_PATH, dtype={'Drug_Name': str})

    assert {'Drug_Name', 'Dose'}.issubset(condition_df.columns)

    struct_df = pd.read_csv(config.DATA_PATHS['struct'], dtype={'Drug_Name': str}).set_index('Drug_Name')

    struct_X = struct_df.loc[condition_df['Drug_Name'].tolist(), struct_cols].to_numpy(dtype=np.float32)

    X = np.column_stack([condition_df['Dose'].to_numpy(dtype=np.float32), struct_X])

    X_scaled = scalers['x'].transform(X).astype(np.float32)
    X_tensor = tf.convert_to_tensor(X_scaled)

    n_rows = len(X_scaled)
    condition_dim = X_scaled.shape[1]
    output_dim = len(transcript_cols)
    latent_dim = config.TRAIN_CONFIG['latent_dim']

    train_module = importlib.import_module(module_name)
    tf.keras.backend.clear_session()

    predictions = []
    if model_name == 'gan':
        model = train_module.build_generator(latent_dim, condition_dim, output_dim)
        model.load_weights(weight_path)

        for _ in range(N_SAMPLES):
            noise = tf.random.normal([n_rows, latent_dim])
            predictions.append(model([noise, X_tensor], training=False))

    elif model_name == 'vae':
        model = train_module.CVAE(
            x_dim=condition_dim,
            y_dim=output_dim,
            latent_dim=latent_dim,
            encoder_dims=config.MODEL_CONFIG['vae']['encoder_dims'],
            decoder_dims=config.MODEL_CONFIG['vae']['decoder_dims'],
            kl_beta=config.MODEL_CONFIG['vae']['kl_beta']
        )

        _ = model(
            tf.zeros([1, condition_dim]),
            tf.zeros([1, output_dim]),
            training=False
        )

        model.load_weights(weight_path)

        prior_mean, prior_log_var = model.encode_prior(X_tensor)
        for _ in range(N_SAMPLES):
            z = model.sample(prior_mean, prior_log_var)
            pred = model.decode(z, X_tensor)
            predictions.append(pred)

    else:
        struct_dim = condition_dim - 1

        model = train_module.TransformerModel(
            output_dim=output_dim,
            struct_dim=struct_dim,
            latent_dim=latent_dim,
            embed_dim=config.MODEL_CONFIG['transformer']['embed_dim'],
            num_heads=config.MODEL_CONFIG['transformer']['num_heads'],
            ff_dim=config.MODEL_CONFIG['transformer']['ff_dim'],
            num_layers=config.MODEL_CONFIG['transformer']['num_layers']
        )

        _ = model((
            tf.zeros([1, struct_dim]),
            tf.zeros([1, 1]),
            tf.zeros([1, latent_dim])
        ), training=False)

        model.load_weights(weight_path)

        struct_tensor = X_tensor[:, 1:]
        dose_tensor = X_tensor[:, 0:1]
        for _ in range(N_SAMPLES):
            noise = tf.random.normal([n_rows, latent_dim])
            predictions.append(model((struct_tensor, dose_tensor, noise), training=False))

    generated_scaled = tf.reduce_mean(tf.stack(predictions, axis=0), axis=0).numpy()
    generated_log2 = scalers['y'].inverse_transform(generated_scaled)

    assert np.isfinite(generated_log2).all()

    generated_original = np.exp2(generated_log2)

    assert np.isfinite(generated_original).all()

    result_df = pd.DataFrame(generated_original, columns=transcript_cols)
    result_df.insert(0, 'Dose', condition_df['Dose'].values)
    result_df.insert(0, 'Drug_Name', condition_df['Drug_Name'].values)

    output_name = f'generated_{os.path.splitext(os.path.basename(TEST_PATH))[0]}.csv'
    output_path = os.path.join(model_dir, output_name)
    result_df.to_csv(output_path, index=False)

if __name__ == "__main__":
    main()
