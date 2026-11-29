import os

BASE_PATH = r'../data'  # Please set your own data path
SAVE_BASE = r'../results'  # Please set your own output path

DATA_PATHS = {
    'struct': os.path.join(BASE_PATH, 'structure.csv'),
    'transcript': os.path.join(BASE_PATH, 'gene_expression.csv')
}

RANDOM_SEED = 1028
SPLIT_SEED = 256

DATA_CONFIG = {'val_size': 0.15, 'test_size': 0.15}

TRAIN_CONFIG = {
    'latent_dim': 128,
    'epochs': 300,
    'batch_size': 64,
    'learning_rate': 1e-4,
}

MODEL_CONFIG = {
    'gan': {'beta_1': 0.5, 'mse_weight': 0.2},
    'vae': {
        'kl_beta': 0.01,
        'encoder_dims': [1024, 512, 256],
        'decoder_dims': [256, 512, 1024],
        'prior_recon_weight': 0.1
    },
    'transformer': {
        'embed_dim': 160,
        'num_heads': 8,
        'ff_dim': 640,
        'num_layers': 5,
    }
}
