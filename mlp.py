import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random

class DenseLayer:
    def __init__(self, n_inputs, n_neurons):
        self.weights = np.random.uniform(-0.5, 0.5, (n_neurons, n_inputs))
        self.biases = np.zeros(n_neurons)


def softmax(Z):
    """
    Z : shape (n_samples, n_classes)
    retourne : probabilités (n_samples, n_classes)
    """
    # stabilité numérique
    Z = Z - np.max(Z, axis=1, keepdims=True)

    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


def sigmoid(z):
    z = np.asarray(z)
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def forward(X, layer):
    Z = X @ layer.weights.T + layer.biases
    A = sigmoid(Z)
    return A

df = pd.read_csv("data.csv", header=None)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
split_index = int(0.8 * len(df))
train_df = df[:split_index]
X = train_df.drop(1, axis=1)
scaler = StandardScaler()
X = scaler.fit_transform(X)
y = train_df[1]
weights = np.zeros(X.shape[1])
input_size = 31
hidden_sizes = [24, 24]
output_size = 2
layers = []

prev_size = input_size
for size in hidden_sizes:
    layers.append(DenseLayer(prev_size, size))
    prev_size = size

# couche de sortie
layers.append(DenseLayer(prev_size, output_size))
tmp = X
for layer in layers:
    tmp = forward(tmp, layer)
y = softmax(tmp)
print(y)

        




