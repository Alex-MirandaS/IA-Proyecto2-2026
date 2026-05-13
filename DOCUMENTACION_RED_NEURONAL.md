# Red Neuronal desde Cero - Documentación

## 📋 Resumen de Implementación

Se ha creado una **red neuronal de dos capas** completamente desde cero usando **solo NumPy**, sin librerías de Machine Learning.

---

## 🏗️ Arquitectura de la Red

```
Capa de Entrada (784 neuronas)
    ↓
Capa Oculta (64 neuronas, ReLU)
    ↓
Capa de Salida (10 neuronas, Softmax)
```

**Ejemplo:** Para MNIST (imágenes 28×28 píxeles):
- **Input:** 784 (28×28 flattened)
- **Hidden:** 64 neuronas
- **Output:** 10 clases (dígitos 0-9)

---

## 📦 Módulos Creados

### 1. **activations.py** - Funciones de Activación
Implementa:
- **ReLU**: Activación para capa oculta
  ```
  ReLU(z) = max(0, z)
  ```
- **Softmax**: Activación para capa de salida (probabilidades)
  ```
  softmax(z_i) = e^(z_i) / Σ e^(z_j)
  ```

### 2. **forward.py** - Forward Propagation
Calcula el paso hacia adelante:
```
Z1 = W1 @ X + b1
A1 = ReLU(Z1)
Z2 = W2 @ A1 + b2
A2 = Softmax(Z2)  ← predicciones finales
```

### 3. **backpropagation.py** - Backpropagation
Calcula gradientes usando la regla de la cadena:
```
dZ2 = A2 - Y
dW2 = (1/m) * dZ2 @ A1.T
db2 = (1/m) * Σ(dZ2)

dA1 = W2.T @ dZ2
dZ1 = dA1 * ReLU'(Z1)
dW1 = (1/m) * dZ1 @ X.T
db1 = (1/m) * Σ(dZ1)
```

### 4. **optimizer.py** - Optimizador
Implementa:
- **SGD Simple**: W = W - learning_rate * dW
- **SGD con Momentum**: Acelera convergencia

### 5. **metrics.py** - Métricas de Evaluación
- **Cross-Entropy Loss**: Pérdida de entrenamiento
- **Accuracy**: Precisión
- **Precision, Recall, F1-Score**: Por clase
- **Confusion Matrix**: Matriz de confusión

### 6. **debug_logger.py** - Logger para Debugging
- Registra pérdida y precisión por época
- Monitorea estadísticas de pesos
- Detecta NaN o Inf (exploding gradients)

### 7. **network.py** - Clase Principal
Integra todos los módulos anteriores en la clase `NeuralNetwork`

---

## 🎯 Clase NeuralNetwork

### Inicialización
```python
from neural_network.network import NeuralNetwork

# Crear red
nn = NeuralNetwork(
    input_size=784,      # Tamaño de entrada
    hidden_size=64,      # Neuronas ocultas
    output_size=10,      # Clases de salida
    learning_rate=0.01,  # Tasa de aprendizaje
    random_seed=42       # Para reproducibilidad
)
```

### Atributos Almacenados
```python
nn.W_input_hidden      # Pesos entrada→oculta (64×784)
nn.b_hidden            # Bias capa oculta (64×1)
nn.W_hidden_output     # Pesos oculta→salida (10×64)
nn.b_output            # Bias capa salida (10×1)
```

### Métodos Principales

#### 1. **train()** - Entrenar la Red
```python
nn.train(
    X_train, Y_train,           # Datos y etiquetas
    epochs=100,                 # Número de épocas
    batch_size=32,              # Tamaño mini-batch
    X_val=None, Y_val=None,     # Validación (opcional)
    verbose=True                # Mostrar progreso
)
```

#### 2. **predict()** - Predicción
```python
predictions = nn.predict(X_test)  # Array de clases (0-9)
```

#### 3. **predict_proba()** - Probabilidades
```python
probabilities = nn.predict_proba(X_test)  # Array de probabilidades
```

#### 4. **forward_pass()** - Forward Propagation Manual
```python
A_output, cache = nn.forward_pass(X)
```

#### 5. **backward_pass()** - Backpropagation Manual
```python
gradients = nn.backward_pass(cache, Y)
```

#### 6. **evaluate()** - Evaluación Completa
```python
metrics = nn.evaluate(X_test, Y_test)
# Retorna: loss, accuracy, precision, recall, f1
```

---

## 📊 Ejemplo de Uso Completo

```python
import numpy as np
from neural_network.network import NeuralNetwork

# 1. Crear la red
nn = NeuralNetwork(input_size=784, hidden_size=64, output_size=10, 
                   learning_rate=0.1)

# 2. Preparar datos
X_train = np.random.randn(784, 5000) / 255  # 5000 imágenes
Y_train = np.eye(10)[:, np.random.randint(0, 10, 5000)]  # one-hot

X_test = np.random.randn(784, 1000) / 255
Y_test = np.eye(10)[:, np.random.randint(0, 10, 1000)]

# 3. Entrenar
nn.train(X_train, Y_train, epochs=50, batch_size=32, verbose=True)

# 4. Predecir
predictions = nn.predict(X_test)

# 5. Evaluar
metrics = nn.evaluate(X_test, Y_test)
print(f"Accuracy: {metrics['accuracy']:.4f}")
```

---

## 🧮 Conceptos Matemáticos Clave

### Forward Pass
- **Multiplicación matricial**: `Z = W @ X + b`
- **ReLU**: Introduce no-linealidad en capa oculta
- **Softmax**: Convierte logits en probabilidades

### Backward Pass (Detalles)
- **Chain Rule**: Propaga error hacia atrás
- **Gradientes**: Cantidad a cambiar cada peso
- **Learning Rate**: Controla tamaño del cambio

### Pérdida (Loss)
```
L = -(1/m) * Σ(Y * log(A))
```
A menor pérdida → mejor modelo

### Actualización de Pesos
```
W_nuevo = W_viejo - learning_rate * dW
```
Nos movemos en dirección opuesta al gradiente

---

## ⚙️ Hiperparámetros Importantes

| Parámetro | Valor Típico | Efecto |
|-----------|-------------|--------|
| `learning_rate` | 0.01 - 0.1 | Qué tan rápido aprende (pequeño=lento, grande=inestable) |
| `epochs` | 50 - 1000 | Vueltas sobre datos (más=sobreajuste) |
| `batch_size` | 16 - 128 | Muestras por actualización (pequeño=ruidoso, grande=lento) |
| `hidden_size` | 32 - 256 | Capacidad del modelo (pequeño=infraajuste, grande=lento) |

---

## 🔍 Debugging y Monitoreo

Se incluye `DebugLogger` para detectar problemas:

```python
# Registra estadísticas de pesos
logger.log_weight_statistics(epoch, W1, b1, W2, b2)

# Registra gradientes
logger.log_gradient_statistics(epoch, dW1, db1, dW2, db2)

# Verifica NaN o Inf
has_problem = logger.check_nan_or_inf(W1, b1, W2, b2)
```

**Signos de problemas:**
- ⚠️ **Exploding Gradients**: Valores muy grandes → NaN/Inf
- ⚠️ **Vanishing Gradients**: Valores muy pequeños → sin aprendizaje
- ✅ **Óptimo**: Distribución normal, cambios graduales

---

## 📝 Formato de Datos

### Entrada (X)
- Forma: `(input_size, num_muestras)`
- Ejemplo MNIST: `(784, 5000)` para 5000 imágenes

### Etiquetas (Y) - One-Hot Encoded
- Forma: `(output_size, num_muestras)`
- Ejemplo:
  ```
  Dígito 3 → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]T
  Dígito 7 → [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]T
  ```

---

## 🚀 Próximos Pasos

1. **Cargar datos reales** (MNIST, CIFAR-10)
2. **Optimizar hiperparámetros** (grid search)
3. **Agregar capas** (arquitectura más profunda)
4. **Visualizar aprendizaje** (gráficas, confusion matrix)
5. **Guardar/Cargar pesos** (persistencia)

---

## 📚 Referencias Matemáticas

- **Forward Pass**: Cálculo vectorizado de activaciones
- **Backprop**: Regla de la cadena (Calculus Chain Rule)
- **SGD**: Optimización por descenso de gradiente
- **Cross-Entropy**: Medida de disimilitud entre distribuciones

