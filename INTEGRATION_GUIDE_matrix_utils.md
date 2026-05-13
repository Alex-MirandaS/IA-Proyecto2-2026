"""
GUÍA DE INTEGRACIÓN: matrix_utils.py con Red Neuronal

Este documento muestra cómo integrar matrix_utils.py con los módulos 
existentes de tu red neuronal.
"""

# ═════════════════════════════════════════════════════════════════════════════
# 1. EN forward.py - Validar dimensiones y debugear valores
# ═════════════════════════════════════════════════════════════════════════════

"""
from matrix_utils import (
    validate_matrix_multiplication, 
    print_matrix_summary,
    check_for_nan
)

class ForwardPropagation:
    @staticmethod
    def forward_input_hidden(X, W_input_hidden, b_hidden):
        '''Forward from input to hidden layer'''
        
        # VALIDACIÓN EN DESARROLLO
        if not validate_matrix_multiplication(W_input_hidden, X):
            raise ValueError(
                f"Dimensiones incompatibles: "
                f"W_input_hidden {W_input_hidden.shape} @ "
                f"X {X.shape}"
            )
        
        # Cálculo
        Z_hidden = np.dot(W_input_hidden, X) + b_hidden
        a_hidden = Activations.sigmoid(Z_hidden)
        
        # DETECCIÓN DE PROBLEMAS
        if check_for_nan(Z_hidden):
            raise ValueError("¡NaN detectado en Z_hidden!")
        
        return Z_hidden, a_hidden

    @staticmethod
    def full_forward_pass(X, W_input_hidden, b_hidden, W_hidden_output, b_output):
        '''Forward completo con validación'''
        
        z_hidden, a_hidden = ForwardPropagation.forward_input_hidden(
            X, W_input_hidden, b_hidden
        )
        z_output, a_output = ForwardPropagation.forward_hidden_output(
            a_hidden, W_hidden_output, b_output
        )

        cache = {
            'X': X,
            'z_hidden': z_hidden,
            'a_hidden': a_hidden,
            'z_output': z_output,
            'a_output': a_output,
            'W_hidden_output': W_hidden_output
        }

        return a_output, cache
"""

# ═════════════════════════════════════════════════════════════════════════════
# 2. EN debug_logger.py - Generar reportes detallados
# ═════════════════════════════════════════════════════════════════════════════

"""
from matrix_utils import (
    print_matrix_summary,
    pretty_print_matrix,
    matrix_statistics,
    create_summary_report
)

class DebugLogger:
    def save_weights_snapshot(self, epoch, network):
        '''Guarda matriz de pesos en snapshot del epoch'''
        
        matrices = {
            'W_input_hidden': network.W_input_hidden,
            'b_hidden': network.b_hidden,
            'W_hidden_output': network.W_hidden_output,
            'b_output': network.b_output
        }
        
        # Crear reporte
        report = create_summary_report(matrices)
        
        # Guardar en archivo
        filename = f'logs/epoch_{epoch:04d}_weights.txt'
        with open(filename, 'w') as f:
            f.write(f"EPOCH {epoch} - WEIGHT SNAPSHOT\\n")
            f.write("=" * 70 + "\\n\\n")
            
            for name, stats in report.items():
                f.write(f"{name}:\\n")
                f.write(f"  Shape: {stats['shape']}\\n")
                f.write(f"  Min:   {stats['min']:.6f}\\n")
                f.write(f"  Max:   {stats['max']:.6f}\\n")
                f.write(f"  Mean:  {stats['mean']:.6f}\\n")
                f.write(f"  Std:   {stats['std']:.6f}\\n")
                f.write(f"  Has NaN: {stats['has_nan']}\\n")
                f.write("\\n")
    
    def print_forward_debug(self, cache):
        '''Imprime estadísticas del forward pass'''
        
        matrices_to_check = {
            'X (entrada)': cache['X'],
            'Z_hidden': cache['z_hidden'],
            'A_hidden (sigmoid)': cache['a_hidden'],
            'Z_output': cache['z_output'],
            'A_output (softmax)': cache['a_output'],
        }
        
        print("\\nDEBUG FORWARD PASS")
        print("=" * 70)
        
        for name, matrix in matrices_to_check.items():
            print_matrix_summary(name, matrix)
            
            # Verificar NaN
            if check_for_nan(matrix):
                print(f"⚠️  ADVERTENCIA: {name} contiene NaN!")
    
    def print_backpropagation_debug(self, gradients):
        '''Imprime estadísticas de gradientes'''
        
        print("\\nDEBUG BACKPROPAGATION GRADIENTS")
        print("=" * 70)
        
        report = create_summary_report(gradients)
        
        for name, stats in report.items():
            print_matrix_summary(name, gradients[name])
            
            # Detectar vanishing gradients
            if stats['std'] < 1e-8:
                print(f"⚠️  ADVERTENCIA: {name} - Vanishing gradient detectado!")
            
            # Detectar exploding gradients
            if stats['max'] > 100:
                print(f"⚠️  ADVERTENCIA: {name} - Exploding gradient detectado!")
"""

# ═════════════════════════════════════════════════════════════════════════════
# 3. EN network.py - Validación durante entrenamiento
# ═════════════════════════════════════════════════════════════════════════════

"""
from matrix_utils import check_for_nan, matrix_statistics

class NeuralNetwork:
    def train(self, X_train, Y_train, epochs=10, batch_size=32, 
              X_val=None, Y_val=None, verbose=True, debug=False):
        '''Entrena con validación opcional'''
        
        for epoch in range(epochs):
            # ... código de entrenamiento ...
            
            A_output, cache = self.forward_pass(X_batch)
            
            # DETECCIÓN DE PROBLEMAS EN DESARROLLO
            if debug:
                if check_for_nan(A_output):
                    print(f"Epoch {epoch}: ¡NaN en output!")
                    # Guardar checkpoint para análisis
                    self.logger.save_weights_snapshot(epoch, self)
                    break
            
            # ... backward pass, weight update ...
            
            # Reportar estadísticas
            if debug and epoch % 5 == 0:
                stats = matrix_statistics(self.W_input_hidden)
                print(f"Epoch {epoch}: Weights std={stats['std']:.6f}")

    def predict(self, X):
        '''Predicción con validación'''
        
        A_output, _ = self.forward_pass(X)
        
        # Verificar que softmax es válido
        probabilities_sum = A_output.sum(axis=0)
        if not np.allclose(probabilities_sum, 1.0):
            print("⚠️  Advertencia: Softmax no suma a 1")
        
        predictions = np.argmax(A_output, axis=0)
        return predictions
"""

# ═════════════════════════════════════════════════════════════════════════════
# 4. EN visualization/ - Analizar y graficar estadísticas
# ═════════════════════════════════════════════════════════════════════════════

"""
from matrix_utils import matrix_statistics
import matplotlib.pyplot as plt

def plot_weight_distribution(network, epoch):
    '''Visualiza distribución de pesos'''
    
    matrices = {
        'W_input_hidden': network.W_input_hidden,
        'W_hidden_output': network.W_hidden_output,
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    for idx, (name, matrix) in enumerate(matrices.items()):
        stats = matrix_statistics(matrix)
        
        # Histograma
        axes[idx].hist(matrix.flatten(), bins=50, alpha=0.7)
        axes[idx].axvline(stats['mean'], color='r', linestyle='--', 
                         label=f"Mean: {stats['mean']:.4f}")
        axes[idx].axvline(stats['median'], color='g', linestyle='--',
                         label=f"Median: {stats['median']:.4f}")
        
        axes[idx].set_title(f"{name}\\nEpoch {epoch}")
        axes[idx].set_xlabel("Valor")
        axes[idx].set_ylabel("Frecuencia")
        axes[idx].legend()
    
    plt.tight_layout()
    plt.savefig(f'exports/weights_distribution_epoch_{epoch:04d}.png')
    plt.close()

def plot_gradient_flow(training_history):
    '''Analiza flujo de gradientes a lo largo de épocas'''
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Si tienes histórico de norm de gradientes
    epochs = range(len(training_history['gradient_norm']))
    ax.plot(epochs, training_history['gradient_norm'], 'b-', label='Gradient norm')
    ax.axhline(y=1e-6, color='r', linestyle='--', label='Vanishing threshold')
    ax.axhline(y=100, color='orange', linestyle='--', label='Exploding threshold')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Norm')
    ax.set_yscale('log')
    ax.legend()
    ax.set_title('Gradient Flow Analysis')
    
    plt.savefig('exports/gradient_flow.png')
    plt.close()
"""

# ═════════════════════════════════════════════════════════════════════════════
# 5. EJEMPLO COMPLETO: Test de una époc con debugging
# ═════════════════════════════════════════════════════════════════════════════

"""
import numpy as np
from neural_network.network import NeuralNetwork
from utils.matrix_utils import (
    validate_matrix_multiplication,
    print_matrix_summary,
    check_for_nan,
    matrix_statistics,
    create_summary_report
)

# Crear datos de ejemplo
X_train = np.random.randn(784, 100) / 100  # Normalizar
Y_train = np.zeros((10, 100))
for i in range(100):
    Y_train[np.random.randint(10), i] = 1

# Crear red
nn = NeuralNetwork(input_size=784, hidden_size=64, output_size=10,
                   learning_rate=0.01, random_seed=42)

# Debugging inicial
print("INSPECCIÓN INICIAL DE PESOS")
print("=" * 70)
matrices = {
    'W_input_hidden': nn.W_input_hidden,
    'b_hidden': nn.b_hidden,
    'W_hidden_output': nn.W_hidden_output,
    'b_output': nn.b_output,
}
report = create_summary_report(matrices)

for name, stats in report.items():
    print(f"\\n{name}:")
    print(f"  Shape: {stats['shape']}")
    print(f"  Mean: {stats['mean']:.6f}, Std: {stats['std']:.6f}")
    print(f"  Has NaN: {stats['has_nan']}")

# Entrenar con debugging
print("\\n\\nENTRENAMIENTO CON DEBUGGING")
print("=" * 70)

nn.train(X_train, Y_train, epochs=5, batch_size=32, verbose=True, debug=True)

# Inspección final
print("\\n\\nINSPECCIÓN FINAL DE PESOS")
print("=" * 70)
matrices_final = {
    'W_input_hidden': nn.W_input_hidden,
    'W_hidden_output': nn.W_hidden_output,
}
report_final = create_summary_report(matrices_final)

for name, stats in report_final.items():
    print(f"\\n{name}:")
    print(f"  Shape: {stats['shape']}")
    print(f"  Mean: {stats['mean']:.6f}, Std: {stats['std']:.6f}")
    print(f"  Range: [{stats['min']:.6f}, {stats['max']:.6f}]")
"""

# ═════════════════════════════════════════════════════════════════════════════
# MEJORES PRÁCTICAS
# ═════════════════════════════════════════════════════════════════════════════

"""
1. VALIDACIÓN EN DESARROLLO, NO EN PRODUCCIÓN
   ───────────────────────────────────────────
   - check_for_nan() → gastar ciclos comprobando
   - print_matrix_summary() → output verbose
   - matrix_statistics() → cálculos extra
   
   RECOMENDACIÓN:
   if DEBUG_MODE:  # Bandera en config.py
       check_for_nan(A_output)
       print_matrix_summary("A_output", A_output)

2. DIMENSIONES COMO PRIMER ERROR
   ──────────────────────────────
   validate_matrix_multiplication() debe ser llamado:
   - Cuando cambias arquitectura
   - Cuando integras módulos nuevos
   - En código crítico (forward, backward)

3. DETECCIÓN TEMPRANA DE PROBLEMAS
   ────────────────────────────────
   Mejor fallar en epoch 0 con:
       "Exploding gradients detected in epoch 1"
   Que en epoch 1000 sin idea de dónde ocurrió.
   
   Use: check_for_nan(), matrix_statistics()

4. DOCUMENTACIÓN MEDIANTE CÓDIGO
   ──────────────────────────────
   print_matrix_summary() y pretty_print_matrix() 
   GENERAN documentación automática durante debugging.
   
   Sin herramientas, tendrías que:
   - Llegar a debugger
   - Ver shapes (error)
   - Editar código
   
   Con herramientas:
   - Una línea: print_matrix_summary("W_input_hidden", W)
   - Ves min, max, mean, std inmediatamente

5. GRADIENT CHECKING
   ──────────────────
   Usa compare_matrices() para verificar gradientes:
   
   gradients_analytical = backward_pass(...)
   gradients_numerical = numerical_gradient(...)
   compare_matrices(gradients_analytical, gradients_numerical)
   
   Si no son cercanos: BUG en backward pass

6. EXPORTAR DATOS PARA ANÁLISIS POSTERIOR
   ──────────────────────────────────────
   Combina create_summary_report() con logging:
   
   stats = create_summary_report({'W': W, 'dW': dW})
   # Guardar en JSON, CSV para análisis en Jupyter
"""

print(__doc__)
