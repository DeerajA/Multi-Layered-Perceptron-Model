# Breast Cancer Classification | Multilayer Perceptron from Scratch

A neural network built from scratch in Python and NumPy to classify breast tumor samples as malignant or benign. The project explores the mathematics behind deep learning by implementing a multilayer perceptron (MLP), forward propagation, activation functions, and backpropagation without using a deep learning framework such as TensorFlow or PyTorch.

## Project Highlights

- Implemented a fully connected neural network with two hidden layers.
- Built ReLU and scaled sigmoid activation functions and their derivatives manually.
- Implemented forward propagation and backpropagation using NumPy matrix operations.
- Preprocessed and standardized a real-world classification dataset using scikit-learn.
- Evaluated the model on a held-out test set using classification accuracy.

## Model Architecture

| Layer | Number of neurons | Activation |
| --- | ---: | --- |
| Input | 30 | None |
| Hidden layer 1 | 32 | ReLU |
| Hidden layer 2 | 16 | ReLU |
| Output | 1 | Scaled sigmoid |

```text
30 input features
       |
       v
32 neurons (ReLU)
       |
       v
16 neurons (ReLU)
       |
       v
1 output (scaled sigmoid)
       |
       v
Binary class prediction
```

The network contains 1,537 trainable weights and biases, initialized randomly using NumPy.

## Dataset

The project uses the Breast Cancer Wisconsin (Diagnostic) dataset included in scikit-learn, loaded through `load_breast_cancer()`. The dataset contains 30 numerical features derived from tumor cell characteristics, including radius, texture, perimeter, area, and smoothness.

The target labels are:

- **0:** Malignant
- **1:** Benign

No external dataset download is required.

## Methodology

1. **Data preparation:** Load the dataset, organize the features and target labels, and convert them into NumPy arrays.
2. **Train/test split:** Allocate 90% of the data to training and 10% to testing using a fixed split seed of 42.
3. **Feature scaling:** Fit a StandardScaler on the training data and apply the same transformation to the test data.
4. **Forward propagation:** Calculate weighted sums and biases at each layer, applying ReLU to hidden layers and a scaled sigmoid to the output.
5. **Backpropagation:** Propagate output error signals through the network using activation derivatives and update the weights and biases manually.
6. **Evaluation:** Generate predictions for the held-out test set and compare predicted labels with the actual labels.

## Training Configuration

| Parameter | Value |
| --- | --- |
| Epochs | 10,000 |
| Learning rate | 0.1 |
| Training/testing split | 90/10 |
| Split random state | 42 |
| Training method | Full-batch updates |
| Output threshold | 0.75 |

## Technologies

- **Python** — core implementation
- **NumPy** — matrix multiplication, activation functions, and network training
- **Pandas** — dataset organization and preprocessing
- **scikit-learn** — dataset loading, train/test splitting, and feature standardization

## Getting Started

Clone the repository:

```bash
git clone https://github.com/DeerajA/Multi-Layered-Perceptron-Model.git
cd Multi-Layered-Perceptron-Model
```

Install the dependencies and run the model:

```bash
python -m pip install numpy pandas scikit-learn
python index.py
```

The script trains the model and prints its test accuracy to the terminal. The exact result may vary between runs because network weights and biases are randomly initialized.

## Implementation Notes and Future Improvements

This is an educational implementation focused on understanding neural network fundamentals.

- The current model uses a custom sigmoid scaling factor of 90,000, additive error-based parameter updates, and an inverted prediction rule (output scores at or below 0.75 map to class 1). These experimental choices should be validated against conventional gradient descent and classification thresholds.
- Future work could include a tracked training loss, normalized gradient updates, reproducible weight initialization, and additional evaluation metrics such as precision, recall, and F1-score.
- The model is intended for learning and experimentation only and is not validated for clinical diagnosis.

## Repository Structure

```text
Multi-Layered-Perceptron-Model/
├── index.py   # Data preprocessing, neural network, training, and evaluation
└── README.md
```

## Author

Deeraj Anandraj — [GitHub](https://github.com/DeerajA)
