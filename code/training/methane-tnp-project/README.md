# README.md

# Methane TNP Project

This project implements a Transformer Neural Process (TNP) model for interpolating methane (CH4) values using chamber and TEM datasets. The goal is to create a model that can perform spatial and temporal interpolation of methane data.

## Project Structure

The project is organized as follows:

```
methane-tnp-project
├── training
│   ├── datasets
│   │   ├── __init__.py
│   │   └── methane_dataset.py
│   ├── models
│   │   ├── __init__.py
│   │   ├── encoders.py
│   │   ├── decoders.py
│   │   └── tnp.py
│   ├── utils
│   │   ├── __init__.py
│   │   └── preprocessing.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Installation

To set up the project, clone the repository and install the required dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

The project uses two datasets:

1. **Chamber Dataset**: Contains measurements of methane emissions from controlled environments.
2. **TEM Dataset**: Contains temporal measurements of methane emissions.

The `methane_dataset.py` file in the `datasets` directory handles loading and processing these datasets.

## Model Architecture

The TNP model consists of the following components:

- **Encoders**: Defined in `encoders.py`, these classes encode input features and incorporate spatial and temporal information.
- **Decoders**: Defined in `decoders.py`, these classes decode the encoded representations back into interpolated CH4 values.
- **Main TNP Model**: Implemented in `tnp.py`, this class combines the encoder and decoder components and defines the forward pass.

## Training

The training process is managed in `train.py`. This script sets up the training loop, loads the data, and manages model training and evaluation.

## Usage

To train the model, run the following command:

```bash
python training/train.py
```

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for details.