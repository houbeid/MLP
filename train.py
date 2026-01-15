from config_network import (
    load_and_prepare_data, 
    create_network_config, 
    get_training_params
)
from model import NeuralNetwork

def main():
    data_train, data_valid = load_and_prepare_data()
    X_train, y_train = data_train
    model = NeuralNetwork()
    print(X_train.shape)
    print(y_train.shape)
    input_shape = X_train.shape[1]
    output_shape = 2
    network_config = create_network_config(input_shape, output_shape)
    network = model.createNetwork(network_config)
    params = get_training_params()
    model.fit(
        network=network,
        data_train=data_train,
        data_valid=data_valid,
        **params
    )
    
    print("\n Entraînement terminé avec succès!")

if __name__ == "__main__":
    main()