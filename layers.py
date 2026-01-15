import numpy as np
from activation_functions import softmax


class DenseLayer:
    """Couche dense (fully connected) du réseau de neurones"""
    
    def __init__(self, units, activation='sigmoid', weights_initializer='heUniform'):
        self.units = units
        self.activation = activation
        self.weights_initializer = weights_initializer
        self.weights = None
        self.bias = None
        self.Z = None
        self.A = None
        self.input = None
        self.dW = None
        self.db = None
    

    def initialize_weights(self, input_size):
        """Initialise les poids selon la méthode choisie"""
        if self.weights_initializer == 'heUniform':
            limit = np.sqrt(6 / input_size)
            self.weights = np.random.uniform(-limit, limit, (input_size, self.units))
        elif self.weights_initializer == 'xavierUniform':
            limit = np.sqrt(6 / (input_size + self.units))
            self.weights = np.random.uniform(-limit, limit, (input_size, self.units))
        else:
            self.weights = np.random.randn(input_size, self.units) * 0.01
        
        self.bias = np.zeros((1, self.units))


    def forward(self, X):
        """Propagation avant"""
        self.input = X
        self.Z = np.dot(X, self.weights) + self.bias            
        if self.activation == 'relu':
            self.A = np.maximum(0, self.Z)
            
        elif self.activation == 'softmax':
            self.A = softmax(self.Z)
            
        else:
            # Activation linéaire par défaut
            self.A = self.Z
    
        return self.A