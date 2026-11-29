# Gen-Tox

Python scripts for training generative models (GAN, VAE, and Transformer) and generating hepatic gene expression profiles.

## Code Description

The `code/` directory contains the following scripts:

| File | Description |
|---|---|
| `GAN.py` | Conditional generative adversarial network (GAN). |
| `VAE.py` | Conditional variational autoencoder (VAE). |
| `Transformer.py` | Transformer-based generative model. |
| `generate.py` | Gene expression profile generation using trained models. |
| `config.py` | Data paths and model training configurations. |
| `data_utils.py` | Data loading, preprocessing, splitting, and utility functions. |

## Python Library Requirements

The code was developed using Python 3.11.11 with the following libraries:

- NumPy 2.1.3
- Pandas 2.2.3
- TensorFlow 2.20.0
- Scikit-learn 1.6.1
- Matplotlib 3.10.6

## Data

Gene expression and exposure data were obtained from [Open TG-GATEs](https://dbarchive.biosciencedbc.jp/en/open-tggates/desc.html). Raw microarray data were normalized using the robust multi-array average (RMA) method. Chemical structures were retrieved from [PubChem](https://pubchem.ncbi.nlm.nih.gov/), and molecular descriptors were calculated using PaDEL-Descriptor.
