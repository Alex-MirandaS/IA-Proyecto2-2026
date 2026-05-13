"""
Central orchestrator for the educational neural network.

This module coordinates the high-level flow of training and inference
but intentionally delegates all numerical work to specialized modules:
- `forward.py`      : forward propagation and caching
- `backpropagation.py`: gradient computation
- `optimizer.py`    : parameter updates
- `metrics.py`      : evaluation metrics

Using a thin orchestrator keeps responsibilities separated which is
educational and easier to maintain — changes to math live in one place.
"""

from typing import Dict, Optional

import numpy as np

from neural_network.forward import ForwardPropagation
from neural_network.backpropagation import Backpropagation
from neural_network.optimizer import GradientDescentOptimizer
from neural_network.metrics import Metrics
from neural_network.debug_logger import DebugLogger
from neural_network.layers import InputLayer, HiddenLayer, OutputLayer, DenseLayer

from utils import matrix_utils as matrix_utils
from utils import math_utils as math_utils


class NeuralNetwork:
    """A compact, educational NeuralNetwork orchestrator.

    Responsibilities:
    - construct `Layer` objects and keep them in order
    - call forward propagation module and receive a cache
    - call backpropagation module to compute gradients
    - call optimizer module to update layer parameters
    - expose prediction and evaluation helpers for Trainer and preprocessing

    Design note:
    - This class MUST NOT reimplement forward/backprop/optimizer logic.
      It only wires modules together and converts their I/O.
    """

    def __init__(
        self,
        input_size: int = 784,
        hidden_size: int = 64,
        output_size: int = 10,
        learning_rate: float = 0.01,
        random_seed: int = 42,
    ) -> None:
        # reproducibility
        np.random.seed(int(random_seed))

        self.learning_rate = float(learning_rate)

        # Build layer objects rather than raw arrays. Layers own params.
        self.input_layer = InputLayer(input_size, layer_name="input")
        self.hidden_layer = HiddenLayer(hidden_size, input_size, layer_name="hidden")
        self.output_layer = OutputLayer(output_size, hidden_size, layer_name="output")

        # Ordered list for generic forward pass
        self.layers = [self.input_layer, self.hidden_layer, self.output_layer]

        # Integration modules (stateless helpers)
        self.forward = ForwardPropagation()
        self.backprop = Backpropagation()
        self.optimizer = GradientDescentOptimizer(self.learning_rate)
        self.logger = DebugLogger(verbose=False)

        # training history placeholder (Trainer handles persistent history)
        self.training_history: Dict[str, list] = {"loss": [], "accuracy": [], "epoch": []}
    
    def forward_pass(self, X):
        """Run a forward pass and return (output_probs, cache).

        This method delegates all computation to `forward.ForwardPropagation`.
        The returned cache is augmented with references to layer parameters so
        backpropagation can access them if needed.
        """
        A_output, cache = self.forward.forward_with_layers(X, self.layers)

        # Ensure the cache includes the output weights (used by BackPropagation)
        cache["W_hidden_output"] = self.output_layer.weights
        cache["z_hidden"] = getattr(self.hidden_layer, "z_values", None)
        cache["a_hidden"] = getattr(self.hidden_layer, "activations", None)

        return A_output, cache
    
    def backward_pass(self, cache, Y):
        """
        Realiza un backward pass calculando los gradientes
        
        Proceso (Chain Rule):
        1. Calcula dZ2 = A2 - Y (derivada Softmax + CrossEntropy combinadas)
        2. Calcula gradientes W2 y b2
        3. Propaga error atrás: dA1 = W2.T @ dZ2
        4. Calcula dZ1 = dA1 * Sigmoid'(Z1)
        5. Calcula gradientes W1 y b1
        
        Args:
            cache: valores intermedios del forward pass
            Y: etiquetas one-hot (output_size, m)
            
        Returns:
            dict: gradientes (dW, db) para cada capa
        """
        # Delegate gradient computation entirely to BackPropagation.
        # Provide the current output weights explicitly for clarity.
        gradients = self.backprop.run_backward_pass(cache, Y, None, self.output_layer.weights)
        return gradients
    
    def update_weights(self, gradients):
        """
        Actualiza los pesos usando los gradientes calculados
        
        Fórmula de actualización (SGD):
        W_new = W_old - learning_rate * dW
        b_new = b_old - learning_rate * db
        
        Args:
            gradients: diccionario con dW y db para cada capa
        """
        # Update learning rate on optimizer and delegate updates.
        self.optimizer.set_learning_rate(self.learning_rate)

        # Hidden layer parameters (weights, biases)
        new_W1, new_b1 = self.optimizer.apply_gradients(
            self.hidden_layer.weights,
            self.hidden_layer.biases,
            gradients["dW_input_hidden"],
            gradients["db_hidden"],
            None,
        )
        self.hidden_layer.weights = new_W1
        self.hidden_layer.biases = new_b1

        # Output layer parameters (weights, biases)
        new_W2, new_b2 = self.optimizer.apply_gradients(
            self.output_layer.weights,
            self.output_layer.biases,
            gradients["dW_hidden_output"],
            gradients["db_output"],
            None,
        )
        self.output_layer.weights = new_W2
        self.output_layer.biases = new_b2
    
    def train(self, dataset, learning_rate: Optional[float] = None, epochs: int = 10, batch_size: int = 32, debug: bool = False, log_dir: str = "logs", export_dir: str = "exports"):
        """Convenience wrapper that delegates training to `training.trainer.Trainer`.

        The heavy lifting (batching, logging, epoch loop) is implemented in
        `training/trainer.py` so this method only constructs and runs the
        Trainer for educational clarity and to avoid duplicating training logic
        in this orchestrator.
        """
        try:
            from training.trainer import Trainer
        except Exception:
            try:
                from trainer import Trainer  # fallback
            except Exception as exc:
                raise ImportError("Trainer not available; import training.trainer failed") from exc

        if learning_rate is not None:
            self.learning_rate = float(learning_rate)
            self.optimizer.set_learning_rate(self.learning_rate)

        trainer = Trainer(self, dataset, self.learning_rate, epochs, batch_size, debug=debug, log_dir=log_dir, export_dir=export_dir)
        return trainer.train()
    
    def predict(self, X):
        """
        Realiza predicciones con la red entrenada
        
        Proceso:
        1. Forward pass
        2. Obtener clase con máxima probabilidad
        
        Args:
            X: datos de entrada (input_size, m)
            
        Returns:
            np.array: predicciones (clases 0-9)
        """
        A_output, _ = self.forward_pass(X)
        return np.argmax(A_output, axis=0)
    
    def predict_proba(self, X):
        """
        Retorna las probabilidades de cada clase
        
        Args:
            X: datos de entrada (input_size, m)
            
        Returns:
            np.array: probabilidades (output_size, m)
        """
        A_output, _ = self.forward_pass(X)
        return A_output
    
    def evaluate(self, X_test, Y_test):
        """
        Evalúa el modelo en datos de prueba
        
        Args:
            X_test: datos de prueba (input_size, m_test)
            Y_test: etiquetas de prueba one-hot (output_size, m_test)
            
        Returns:
            dict: métricas (loss, accuracy, precision, recall, f1)
        """
        A_output, _ = self.forward_pass(X_test)
        loss = math_utils.cross_entropy_loss(Y_test, A_output)
        accuracy = Metrics.accuracy(A_output, Y_test)
        pr_metrics = Metrics.precision_recall_f1(A_output, Y_test)
        return {
            "loss": float(loss),
            "accuracy": float(accuracy),
            "precision": pr_metrics["precision"],
            "recall": pr_metrics["recall"],
            "f1": pr_metrics["f1"],
        }
    
    def get_weights(self):
        """Retorna los pesos actuales de la red"""
        return {
            "W_input_hidden": None if self.hidden_layer.weights is None else self.hidden_layer.weights.copy(),
            "b_hidden": None if self.hidden_layer.biases is None else self.hidden_layer.biases.copy(),
            "W_hidden_output": None if self.output_layer.weights is None else self.output_layer.weights.copy(),
            "b_output": None if self.output_layer.biases is None else self.output_layer.biases.copy(),
        }
    
    def set_weights(self, weights):
        """Carga pesos guardados"""
        if "W_input_hidden" in weights and weights["W_input_hidden"] is not None:
            self.hidden_layer.weights = weights["W_input_hidden"]
        if "b_hidden" in weights and weights["b_hidden"] is not None:
            self.hidden_layer.biases = weights["b_hidden"]
        if "W_hidden_output" in weights and weights["W_hidden_output"] is not None:
            self.output_layer.weights = weights["W_hidden_output"]
        if "b_output" in weights and weights["b_output"] is not None:
            self.output_layer.biases = weights["b_output"]
    
    def get_training_history(self):
        """Retorna el histórico de entrenamiento"""
        return self.training_history
