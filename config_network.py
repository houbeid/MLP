import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from layers import DenseLayer
from model import NeuralNetwork
from activation_functions import one_hot
import pickle


def load_and_prepare_data():
    df = pd.read_csv("data.csv", header=None)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split_idx = int(0.8 * len(df))
    df_val = df[split_idx:]
    df_val.to_csv("test.csv", index=False)
    X = df.drop(columns=[0, 1]).values
    y = df[1].map({'B': 0, 'M': 1}).values
    print(X.shape)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    num_classes = len(np.unique(y))
    y_train = one_hot(y_train, num_classes)
    y_val = one_hot(y_val, num_classes)
    
    print(f" Données chargées:")
    print(f"  - X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  - X_val: {X_val.shape}, y_val: {y_val.shape}")
    print(f"  - Nombre de classes: {num_classes}")
    print(f"  - Données normalisées: Oui\n")
    
    return (X_train, y_train), (X_val, y_val)


def create_network_config(input_shape, output_shape):
    
    network_config = [
        DenseLayer(24, activation='relu', weights_initializer='heUniform'),
        DenseLayer(24, activation='relu', weights_initializer='heUniform'),
        
        # Couche de sortie avec softmax
        DenseLayer(output_shape, activation='softmax', weights_initializer='heUniform')
    ]
    
    return network_config


def get_training_params():
    return {
        'loss': 'categoricalCrossentropy',
        'learning_rate': 0.001,
        'batch_size': 8,
        'epochs': 1000
    }