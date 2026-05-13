# 📚 Documentación: Clase Layer

## 🎯 Descripción General

La clase **`Layer`** representa una capa neuronal en una red neuronal multicapa. Es una abstracción reutilizable que encapsula toda la lógica de una capa individual.

---

## 🏗️ Arquitectura de una Capa

```
┌─────────────────────────────────────┐
│  Entrada: A_prev                    │  (prev_layer_size, batch_size)
│  (activaciones de la capa anterior) │
└─────────────┬───────────────────────┘
              │
              ↓
    ┌─────────────────────┐
    │ Z = W @ A_prev + b  │  (Combinación lineal)
    └──────────┬──────────┘
               │
               ↓
    ┌──────────────────────────┐
    │ A = activation(Z)        │  (Función de activación)
    └──────────┬───────────────┘
               │
               ↓
┌─────────────────────────────────────┐
│  Salida: A                          │
│  (activaciones de esta capa)        │
└─────────────────────────────────────┘
```

---

## 📦 Atributos Principales

### Parámetros de la Capa (Constantes)

| Atributo | Tipo | Descripción |
|----------|------|-------------|
| `number_of_neurons` | int | Cantidad de neuronas en esta capa |
| `prev_layer_size` | int | Tamaño de entrada (neuronas capa anterior) |
| `weights` | ndarray | Matriz de pesos W, forma (n_neurons, prev_size) |
| `bias` | ndarray | Vector de bias b, forma (n_neurons, 1) |
| `activation_function` | callable | Función de activación (ReLU, Softmax, etc.) |

### Valores Temporales (Se reinician cada época/batch)

| Atributo | Tipo | Descripción | Fórmula |
|----------|------|-------------|---------|
| `z_values` | ndarray | Pre-activaciones | Z = W @ A_prev + b |
| `activations` | ndarray | Post-activaciones | A = activation(Z) |
| `delta` | ndarray | Errores/gradientes (backprop) | δ = ∂L/∂Z |
| `A_prev` | ndarray | Entrada anterior (para backprop) | Guardada en forward |

---

## 🧮 Ecuaciones Matemáticas

### Forward Pass

**Paso 1: Combinación Lineal**
```
Z = W @ A_prev + b

Donde:
  W: (number_of_neurons, prev_layer_size)
  A_prev: (prev_layer_size, batch_size)
  b: (number_of_neurons, 1)
  Z: (number_of_neurons, batch_size)
```

**Paso 2: Activación**
```
A = activation(Z)

Ejemplos:
  ReLU(z) = max(0, z)              [Para capas ocultas]
  Softmax(z) = e^z / sum(e^z)      [Para capa salida]
```

### Backward Pass

**Cálculo de Delta (Error)**
```
δ = ∂L/∂Z

Para capa salida con Softmax + CrossEntropy:
  δ = A - Y  (donde Y es one-hot encoding)

Para capas ocultas:
  δ = (W_next.T @ δ_next) * activation'(Z)
```

**Gradientes de Pesos y Bias**
```
∂L/∂W = (1/m) * δ @ A_prev.T
∂L/∂b = (1/m) * sum(δ, axis=1, keepdims=True)

Donde m = batch_size
```

---

## 🔧 Métodos de la Clase

### `__init__()` - Inicialización

```python
layer = Layer(
    number_of_neurons=64,
    prev_layer_size=784,
    layer_name="hidden",
    activation_function=relu_function,
    initialization_method="he"
)
```

**Parámetros:**
- `number_of_neurons`: Cantidad de neuronas
- `prev_layer_size`: Tamaño entrada
- `layer_name`: Nombre descriptivo (para debugging)
- `activation_function`: Función de activación (callable)
- `initialization_method`: "he", "xavier", o otra

**Métodos de Inicialización de Pesos:**

| Método | Fórmula | Mejor Para |
|--------|---------|-----------|
| He | W ~ N(0, sqrt(2/n)) | ReLU |
| Xavier | W ~ N(0, sqrt(1/n)) | Tanh/Sigmoid |
| Random | W ~ N(0, 0.01) | General |

---

### `forward_pass(A_prev)` - Forward Propagation

```python
A_output = layer.forward_pass(A_prev)
```

**Proceso:**
1. Combina entrada lineal: `Z = W @ A_prev + b`
2. Aplica función de activación: `A = activation(Z)`
3. Almacena valores intermedios (`Z`, `A`, `A_prev`)
4. Retorna activaciones

**Parámetros:**
- `A_prev`: Activaciones de capa anterior (prev_layer_size, batch_size)

**Retorna:**
- `A`: Activaciones de esta capa (number_of_neurons, batch_size)

**Ejemplo:**
```python
# Capa entrada → 784
# Capa oculta → 64 neuronas
hidden = HiddenLayer(64, 784)

X = np.random.randn(784, 32)  # 32 muestras
A = hidden.forward_pass(X)    # Output: (64, 32)
```

---

### `save_activations(A)` - Guardar Activaciones

```python
layer.save_activations(A_custom)
```

Almacena manualmente las activaciones de la capa.

**Casos de uso:**
- Debugging
- Validación
- Entrenamiento personalizado

**Validaciones:**
- Verifica que forma coincida con `number_of_neurons`

---

### `save_delta(delta_values)` - Guardar Deltas (Errores)

```python
layer.save_delta(delta_values)
```

Almacena los errores/gradientes de la capa para backpropagation.

**Delta (δ):**
- Es el gradiente de pérdida respecto a Z
- Se calcula en backprop
- Se usa para actualizar pesos

**Fórmula:**
- Capa salida: `δ = A - Y`
- Capas ocultas: `δ = (W_next.T @ δ_next) * activation'(Z)`

---

### `reset_temporary_values()` - Reiniciar Valores

```python
layer.reset_temporary_values()
```

Reinicia todos los valores temporales de la capa:
- `z_values` → None
- `activations` → None
- `delta` → None
- `A_prev` → None

**⚠️ NO reinicia:**
- `weights`
- `bias`

(Los pesos se actualizan en el optimizer, no aquí)

**Cuándo llamar:**
- Al inicio de cada época/batch
- Para preparar la capa para nuevo forward pass

---

### `reset_counters()` - Reiniciar Contadores

```python
layer.reset_counters()
```

Reinicia contadores de debugging:
- `forward_passes` → 0
- `backward_passes` → 0

---

### `get_weight_statistics()` - Estadísticas de Pesos

```python
stats = layer.get_weight_statistics()
```

**Retorna diccionario:**
```python
{
    'layer_name': str,
    'mean': float,           # Media de pesos
    'std': float,            # Desviación estándar
    'min': float,            # Valor mínimo
    'max': float,            # Valor máximo
    'shape': tuple,          # Forma de matriz
    'has_nan': bool,         # ¿Contiene NaN?
    'has_inf': bool          # ¿Contiene Inf?
}
```

**Para debugging:**
- Detectar exploding weights (valores muy grandes)
- Detectar vanishing weights (valores muy pequeños)
- Detectar errores numéricos (NaN/Inf)

---

### `get_layer_info()` - Información Completa

```python
info = layer.get_layer_info()
```

**Retorna diccionario con:**
- Nombre, neuronas, entrada
- Formas de pesos/bias
- Función de activación
- Contadores de passes
- Formas de valores intermedios

---

## 🎨 Subclases Especializadas

### `HiddenLayer` - Capa Oculta

```python
hidden = HiddenLayer(
    number_of_neurons=64,
    prev_layer_size=784,
    layer_name="hidden_1"
)
```

**Características:**
- Activación: **ReLU**
- Inicialización: **He**

**Por qué ReLU:**
- Evita vanishing gradients
- Computacionalmente eficiente
- Funciona bien con backprop

**ReLU = max(0, z):**
```
Si z > 0:  A = z
Si z ≤ 0:  A = 0
```

---

### `OutputLayer` - Capa de Salida

```python
output = OutputLayer(
    number_of_neurons=10,  # Clases
    prev_layer_size=64,
    layer_name="output"
)
```

**Características:**
- Activación: **Softmax**
- Inicialización: **Xavier**

**Por qué Softmax:**
- Convierte logits en probabilidades
- Suma de salidas = 1
- Adecuado para clasificación multi-clase

**Softmax:**
```
softmax(z_i) = e^(z_i) / sum(e^(z_j))
```

---

### `InputLayer` - Capa de Entrada

```python
input_layer = InputLayer(
    input_size=784,
    layer_name="input"
)
```

**Características:**
- **Sin pesos** (weights = None)
- **Sin bias** (bias = None)
- **Sin activación** (A = Z = entrada)
- Solo almacena valores

---

## 📊 Ejemplo Completo

```python
from neural_network.layers import HiddenLayer, OutputLayer
import numpy as np

# 1. Crear capas
hidden = HiddenLayer(64, 784, "hidden")
output = OutputLayer(10, 64, "output")

# 2. Datos
X = np.random.randn(784, 32) / 255
Y = np.eye(10)[:, np.random.randint(0, 10, 32)]

# 3. Forward pass
print("Forward pass:")
A_hidden = hidden.forward_pass(X)
print(f"  Hidden output: {A_hidden.shape}")

predictions = output.forward_pass(A_hidden)
print(f"  Output: {predictions.shape}")

# 4. Análisis
print(f"\nPredicciones (Softmax sumas a 1):")
print(f"  Muestra 1 suma: {np.sum(predictions[:, 0]):.6f}")

# 5. Información
print(f"\nCapas:")
print(f"  {hidden.get_layer_info()['layer_name']}: {hidden.number_of_neurons} neuronas")
print(f"  {output.get_layer_info()['layer_name']}: {output.number_of_neurons} neuronas")

# 6. Reset
hidden.reset_temporary_values()
output.reset_temporary_values()
print(f"\nValores reiniciados")
print(f"  Activations: {hidden.activations}")
print(f"  Pesos intactos: {hidden.weights.shape}")
```

---

## 🔍 Debugging

### Verificar Formas (Dimensiones)

```python
# Antes de forward pass
assert X.shape[0] == layer.prev_layer_size

# Después de forward pass
assert layer.z_values.shape == (layer.number_of_neurons, X.shape[1])
assert layer.activations.shape == (layer.number_of_neurons, X.shape[1])
```

### Estadísticas de Pesos

```python
stats = layer.get_weight_statistics()

# Verificar inicialización
print(f"Weight mean: {stats['mean']:.6f}")  # ≈ 0
print(f"Weight std: {stats['std']:.6f}")    # Depend on init
print(f"Has NaN: {stats['has_nan']}")       # Should be False
print(f"Has Inf: {stats['has_inf']}")       # Should be False
```

### Seguimiento de Forward/Backward

```python
print(f"Forward passes: {layer.forward_passes}")
print(f"Backward passes: {layer.backward_passes}")
```

---

## ⚡ Tips y Mejores Prácticas

1. **Reiniciar valores cada época**
   ```python
   layer.reset_temporary_values()  # Antes de nuevo forward pass
   ```

2. **Validar formas**
   ```python
   assert A_prev.shape[0] == layer.prev_layer_size
   ```

3. **Monitorear estadísticas**
   ```python
   stats = layer.get_weight_statistics()
   if stats['has_nan'] or stats['has_inf']:
       print("⚠️ Error numérico detectado!")
   ```

4. **Usar subclases especializadas**
   ```python
   hidden = HiddenLayer(...)  # No Layer + manual activation
   output = OutputLayer(...)  # No Layer + manual activation
   ```

---

## 🚀 Próximos Pasos

1. Integrar Layer con backpropagation
2. Implementar optimizadores que actualicen pesos
3. Crear builder para arquitecturas complejas
4. Agregar regularización (L1, L2)
5. Agregar dropout para capas

---

## 📝 Resumen

| Aspecto | Detalle |
|--------|---------|
| **Propósito** | Representar una capa neuronal |
| **Reutilizable** | Sí (HiddenLayer, OutputLayer) |
| **Cálculo** | Z=W@A+b, A=activation(Z) |
| **Almacena** | Pesos, bias, Z, A, delta, A_prev |
| **Forward** | Combinación lineal + activación |
| **Backward** | Guarda deltas para propagación de error |
| **Reset** | Limpia valores temporales cada época |

---

**Para ejemplos de uso, ver: [test_layers.py](test_layers.py)**
