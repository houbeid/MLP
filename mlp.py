import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# ----------------
# Classes et fonctions
# ----------------
class DenseLayer:
    def __init__(self, n_inputs, n_neurons):
        self.weights = np.random.randn(n_neurons, n_inputs) * 0.01
        self.biases = np.zeros(n_neurons)

        self.Z = None
        self.A = None
        self.dW = None
        self.db = None

def sigmoid(Z):
    Z = np.clip(Z, -500, 500)
    return 1 / (1 + np.exp(-Z))

def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


def cross_entropy(y_true, y_pred):
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

def one_hot(y, num_classes):
    y = np.array(y, dtype=int)
    onehot = np.zeros((len(y), num_classes))
    onehot[np.arange(len(y)), y] = 1
    return onehot


# ----------------
# Chargement et preprocessing
# ----------------
df = pd.read_csv("data.csv", header=None)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

split = int(0.8 * len(df))
train_df = df[:split]
valid_df = df[split:]

X_train = train_df.drop(1, axis=1).values
y_train = train_df[1].map({'B': 0, 'M': 1}).values

X_valid = valid_df.drop(1, axis=1).values
y_valid = valid_df[1].map({'B': 0, 'M': 1}).values

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_valid = scaler.transform(X_valid)

y_train_oh = one_hot(y_train, 2)
y_valid_oh = one_hot(y_valid, 2)

# ----------------
# Création du MLP
# ----------------
input_size = 31
hidden_sizes = [24, 24]
output_size = 2

layers = []
prev_size = input_size
for size in hidden_sizes:
    layers.append(DenseLayer(prev_size, size))
    prev_size = size
layers.append(DenseLayer(prev_size, output_size))

# ----------------
# Training
# ----------------
lr = 0.1
epochs = 10000
target_acc = 0.99

best_val_loss = float("inf")
patience = 20
patience_count = 0

m = X_train.shape[0]

for epoch in range(epochs):

    # ======================
    # FORWARD TRAIN
    # ======================
    A = X_train
    for i, layer in enumerate(layers):
        Z = A @ layer.weights.T + layer.biases
        layer.Z = Z

        if i == len(layers) - 1:
            A = Z
        else:
            A = sigmoid(Z)

        layer.A = A

    y_pred = softmax(A)

    # ======================
    # METRICS TRAIN
    # ======================
    train_loss = cross_entropy(y_train_oh, y_pred)
    train_acc = np.mean(np.argmax(y_pred, axis=1) == y_train)

    # ======================
    # FORWARD VALIDATION
    # ======================
    A_val = X_valid
    for i, layer in enumerate(layers):
        Z_val = A_val @ layer.weights.T + layer.biases
        if i == len(layers) - 1:
            A_val = Z_val
        else:
            A_val = sigmoid(Z_val)

    y_val_pred = softmax(A_val)

    val_loss = cross_entropy(y_valid_oh, y_val_pred)
    val_acc = np.mean(np.argmax(y_val_pred, axis=1) == y_valid)

    # ======================
    # LOG
    # ======================
    if epoch % 100 == 0:
        print(
            f"Epoch {epoch} | "
            f"loss={train_loss:.4f} acc={train_acc:.2%} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2%}"
        )

    if train_acc >= target_acc and val_acc >= 0.95:
        print("Target accuracy reached")
        break

    # ======================
    # BACKPROP
    # ======================
    delta = (y_pred - y_train_oh) / m

    for i in reversed(range(len(layers))):
        layer = layers[i]

        if i == 0:
            prev_A = X_train
        else:
            prev_A = layers[i - 1].A

        layer.dW = delta.T @ prev_A
        layer.db = np.sum(delta, axis=0)

        if i > 0:
            delta = (delta @ layer.weights) * (
                layers[i - 1].A * (1 - layers[i - 1].A)
            )

    # ======================
    # UPDATE
    # ======================
    for layer in layers:
        layer.weights -= lr * layer.dW
        layer.biases -= lr * layer.db

