from config_network import (
    load_and_prepare_data, 
    create_network_config, 
    get_training_params
)
import numpy as np
from model import NeuralNetwork
import pickle
import pandas as pd
from activation_functions import softmax

def main():
    df = pd.read_csv("test.csv")
    indexs = df["0"]
    print(indexs.head())
    X_test = df = df.drop(columns=["0", "1"]).values
    data = np.load('model_weights.npz')
    model = NeuralNetwork()
    print(X_test.shape)
    # Charger le scaler
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    X_test = scaler.transform(X_test)
    input_shape = X_test.shape[1]
    output_shape = 2
    model = NeuralNetwork()
    network_config = create_network_config(input_shape, output_shape)
    network = model.createNetwork(network_config)
    for i, layer in enumerate(model.layers):
        layer.weights = data[f'layer_{i}_weights']
        layer.bias = data[f'layer_{i}_bias']
    logits = model._forward_propagation(X_test)
    y_pred = softmax(logits)
    # Classes finales
    y_labels = np.argmax(y_pred, axis=1)
    y_labels = np.where(y_labels == 0, 'B', 'M')
     # Sauvegarder dans CSV
    df_pred = pd.DataFrame({
        'sample_id': indexs,
        'prediction': y_labels
    })
    df_pred.to_csv('predictions.csv', index=False)
    print("Fichier predictions.csv créé !")


if __name__ == "__main__":
    main()

# import pandas as pd

# predictions = model.predict(X_test)

# df = pd.DataFrame({
#     'sample_id': np.arange(len(predictions)),
#     'prediction': predictions
# })

# df.to_csv('predictions.csv', index=False)
