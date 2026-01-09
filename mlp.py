import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# ======================
# Dense Layer
# ======================
class DenseLayer:
    def __init__(self, n_inputs, n_neurons):
        self.weights = np.random.uniform(-0.5, 0.5, (n_neurons, n_inputs))
        self.biases = np.zeros(n_neurons)

        # Pour backprop
        self.Z = None
        self.A = None
        self.dW = None
        self.db = None


# ======================
# Activations
# ======================
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


# ======================
# Loss
# ======================
def cross_entropy(y_true, y_pred):
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))


def one_hot(y, n_classes):
    onehot = np.zeros((len(y), n_classes))
    onehot[np.arange(len(y)), y] = 1
    return onehot


# ======================
# LOAD DATA (TON DATASET)
# ======================
df = pd.read_csv("data.csv", header=None)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

X = df.drop(1, axis=1)
y = df[1].map({'B': 0, 'M': 1})

scaler = StandardScaler()
X = scaler.fit_transform(X)

y_onehot = one_hot(y, 2)

# ======================
# Architecture
# ======================
layers = [
    DenseLayer(31, 24),
    DenseLayer(24, 24),
    DenseLayer(24, 2)
]

# ======================
# 1️ FORWARD
# ======================
A = X

for i, layer in enumerate(layers):
    Z = A @ layer.weights.T + layer.biases
    layer.Z = Z

    if i == len(layers) - 1:
        A = Z
    else:
        A = sigmoid(Z)

    layer.A = A

y_pred = softmax(A)

print("Loss BEFORE backprop:", cross_entropy(y_onehot, y_pred))

# ======================
# 2️ BACKPROP (UNE SEULE FOIS)
# ======================
lr = 0.01
m = X.shape[0]

# ---- Output layer
delta = (y_pred - y_onehot) / m

last = layers[-1]
prev_A = layers[-2].A

last.dW = delta.T @ prev_A
last.db = np.sum(delta, axis=0)

# ---- Hidden layers
for i in reversed(range(len(layers) - 1)):
    layer = layers[i]

    if i == 0:
        prev_A = X
    else:
        prev_A = layers[i - 1].A

    delta = (delta @ layers[i + 1].weights) * (layer.A * (1 - layer.A))

    layer.dW = delta.T @ prev_A
    layer.db = np.sum(delta, axis=0)

# ======================
# 3️ UPDATE DES POIDS
# ======================
for layer in layers:
    layer.weights -= lr * layer.dW
    layer.biases -= lr * layer.db

# ======================
# 4️ FORWARD APRÈS UPDATE
# ======================
A = X
for i, layer in enumerate(layers):
    Z = A @ layer.weights.T + layer.biases
    if i == len(layers) - 1:
        A = Z
    else:
        A = sigmoid(Z)

y_pred_after = softmax(A)

print("Loss AFTER backprop :", cross_entropy(y_onehot, y_pred_after))
