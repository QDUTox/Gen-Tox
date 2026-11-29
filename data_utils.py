import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import pickle
import config


def load_and_merge_data(struct_path, transcript_path):
    struct_df = pd.read_csv(struct_path).set_index('Drug_Name')
    transcript_df = pd.read_csv(transcript_path).set_index('Drug_Name')

    transcript_columns = [c for c in transcript_df.columns if c not in ['Drug_Name', 'Dose']]
    merged = transcript_df.join(struct_df, on='Drug_Name', how='left')

    merged = merged.dropna()

    return merged, transcript_columns, struct_df.columns.tolist()


def preprocess_features(merged_df, struct_cols, transcript_cols):
    condition_cols = ['Dose'] + struct_cols

    X_condition = merged_df[condition_cols].to_numpy(dtype=np.float32)
    y_target = merged_df[transcript_cols].to_numpy(dtype=np.float32)
    y_target = np.log2(y_target)

    return {
        'X_condition': X_condition,
        'y_target': y_target,
        'metadata': {
            'condition_cols': condition_cols,
            'transcript_cols': transcript_cols,
        }
    }


def split_data(X, y, data_config, merged_df, random_seed=None):
    if random_seed is None:
        random_seed = config.SPLIT_SEED

    val_size = data_config['val_size']
    test_size = data_config['test_size']

    drugs = np.array(merged_df.index.unique())
    rng = np.random.default_rng(random_seed)
    rng.shuffle(drugs)

    n_test = int(len(drugs) * test_size)
    n_val = int(len(drugs) * val_size)

    test_drugs = drugs[:n_test]
    val_drugs = drugs[n_test:n_test + n_val]
    train_drugs = drugs[n_test + n_val:]

    train_mask = merged_df.index.isin(train_drugs)
    val_mask = merged_df.index.isin(val_drugs)
    test_mask = merged_df.index.isin(test_drugs)

    return {
        'train': {'X': X[train_mask], 'y': y[train_mask], 'idx': np.where(train_mask)[0]},
        'val': {'X': X[val_mask], 'y': y[val_mask], 'idx': np.where(val_mask)[0]},
        'test': {'X': X[test_mask], 'y': y[test_mask], 'idx': np.where(test_mask)[0]}
    }


def scale_splits(splits):
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_scaler.fit(splits['train']['X'])
    y_scaler.fit(splits['train']['y'])

    scaled_splits = {}

    for split_name in ['train', 'val', 'test']:
        scaled_splits[split_name] = {
            'X': x_scaler.transform(splits[split_name]['X']).astype(np.float32),
            'y': y_scaler.transform(splits[split_name]['y']).astype(np.float32),
            'idx': splits[split_name]['idx']
        }

    scalers = {'x': x_scaler, 'y': y_scaler}

    return scaled_splits, scalers


def create_dataset(X, y, batch_size, shuffle=True, seed=None):
    dataset = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(X), seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def save_model_and_metadata(model, scalers, metadata, save_path, model_name):
    os.makedirs(save_path, exist_ok=True)
    model.save_weights(os.path.join(save_path, f'{model_name}.weights.h5'))

    with open(os.path.join(save_path, 'scalers.pkl'), 'wb') as f:
        pickle.dump(scalers, f)

    with open(os.path.join(save_path, 'metadata.pkl'), 'wb') as f:
        pickle.dump(metadata, f)
