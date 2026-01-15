import numpy as np
import matplotlib.pyplot as plt
from activation_functions import cross_entropy

class NeuralNetwork:
    """Classe principale du réseau de neurones"""
    
    def __init__(self):
        self.layers = []
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
    
    def createNetwork(self, layer_configs):
        """Crée le réseau à partir d'une liste de configurations de couches"""
        self.layers = layer_configs
        return self
    
    def _initialize_network(self, input_shape):
        """Initialise tous les poids du réseau"""
        prev_units = input_shape
        for layer in self.layers:
            layer.initialize_weights(prev_units)
            prev_units = layer.units
    
    def _forward_propagation(self, X):
        """Propagation avant à travers toutes les couches"""
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A
    
    def _compute_loss(self, y_true, y_pred):
        """Calcule la loss"""
        loss = cross_entropy(y_true, y_pred)
        return loss
    
    def _compute_accuracy(self, y_true, y_pred):
        """Calcule l'accuracy"""
        predictions = np.argmax(y_pred, axis=1)
        true_labels = np.argmax(y_true, axis=1)
        return np.mean(predictions == true_labels)
    
    def _backward_propagation(self, X, y_true, learning_rate):
        """Rétropropagation et mise à jour des poids"""
        m = X.shape[0]
        
        # Gradient de la dernière couche (softmax + cross-entropy)
        delta = self.layers[-1].A - y_true
        
        # Parcourir les couches en sens inverse
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            
            # Récupérer l'activation de la couche précédente
            if i == 0:
                A_prev = X
            else:
                A_prev = self.layers[i-1].A
            
            # Calculer les gradients
            dW = np.dot(A_prev.T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            # Gradient clipping pour plus de stabilité
            dW = np.clip(dW, -5, 5)
            db = np.clip(db, -5, 5)
            
            # Mettre à jour les poids
            layer.weights -= learning_rate * dW
            layer.bias -= learning_rate * db
            
            # Calculer delta pour la couche précédente
            if i > 0:
                delta = np.dot(delta, layer.weights.T)
                if self.layers[i-1].activation == 'relu':
                    # Dérivée ReLU: 1 si Z > 0, sinon 0
                    delta *= (self.layers[i-1].Z > 0).astype(float)
    

    def fit(self, network, data_train, data_valid, loss='categoricalCrossentropy', 
            learning_rate=0.01, batch_size=8,  epochs=200, epsilon=1e-5):
        """Entraîne le réseau de neurones"""
        
        X_train, y_train = data_train
        X_val, y_val = data_valid
        
        # Initialiser le réseau
        self._initialize_network(X_train.shape[1])
        
        print(f"Début de l'entraînement...")
        print(f"Architecture: {[layer.units for layer in self.layers]}")
        print(f"Learning rate: {learning_rate}, Epochs: {epochs}")
        print(f"Early stopping epsilon: {epsilon}\n")
        
        # Variables pour early stopping
        prev_loss = float('inf')
        best_val_loss = float("inf")
        patience = 20   # nombre d'epochs tolérées
        wait = 0

        
        # Boucle d'entraînement
        for epoch in range(epochs):
            # Mélanger les données d'entraînement
            indices = np.random.permutation(X_train.shape[0])
            X_train_shuffled = X_train[indices]
            y_train_shuffled = y_train[indices]
            
            # Entraînement par batch
            for i in range(0, X_train.shape[0], batch_size):
                X_batch = X_train_shuffled[i:i+batch_size]
                y_batch = y_train_shuffled[i:i+batch_size]
                
                # Forward et backward
                self._forward_propagation(X_batch)
                self._backward_propagation(X_batch, y_batch, learning_rate)
            train_pred = self._forward_propagation(X_train)
            val_pred = self._forward_propagation(X_val)
            
            
            train_loss = self._compute_loss(y_train, train_pred)
            val_loss = self._compute_loss(y_val, val_pred)
            
            train_acc = self._compute_accuracy(y_train, train_pred)
            val_acc = self._compute_accuracy(y_val, val_pred)
            
            # Sauvegarder l'historique
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            # # Early Stopping : vérifier si loss s'améliore
            loss_improvement = prev_loss - train_loss
            # EARLY STOPPING (sur validation loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                wait = 0
            else:
                wait += 1

            if wait >= patience:
                print(f"Early stopping à l'epoch {epoch}")
                break

            if loss_improvement < epsilon:
                print(f"\n Early Stopping à l'époque {epoch+1}")
                print(f"   Amélioration de la loss ({loss_improvement:.6f}) < epsilon ({epsilon})")
                print(f"   Loss précédente: {prev_loss:.6f}, Loss actuelle: {train_loss:.6f}")
                break
            
            # Mettre à jour la loss précédente
            prev_loss = train_loss
            # Afficher les progrès
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        print("\nEntraînement terminé!")
        # Sauvegarder le modèle
        self.save_model('model_weights.npz')
        self._plot_learning_curves()
    
    def save_model(self, filepath='model_weights.npz'):
        """Sauvegarde les poids du modèle"""
        weights_dict = {}
        for i, layer in enumerate(self.layers):
            weights_dict[f'layer_{i}_weights'] = layer.weights
            weights_dict[f'layer_{i}_bias'] = layer.bias
        
        np.savez(filepath, **weights_dict)
        print(f"Modèle sauvegardé dans '{filepath}'")
    
    def _plot_learning_curves(self):
        """Affiche les courbes d'apprentissage"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Graphique de la loss
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epochs', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Loss au cours de l\'entraînement', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Graphique de l'accuracy
        ax2.plot(epochs, self.history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
        ax2.plot(epochs, self.history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
        ax2.set_xlabel('Epochs', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('Accuracy au cours de l\'entraînement', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('learning_curves.png', dpi=150)
        print("Courbes d'apprentissage sauvegardées dans 'learning_curves.png'")
        plt.show()