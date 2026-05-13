# Documentación: Módulo de Funciones de Activación

## Descripción General

El módulo `neural_network/activations.py` contiene todas las funciones de activación necesarias para una red neuronal desde cero, implementadas usando solo NumPy. Este file es un recurso educativo que explique no solo _cómo_ funcionan las funciones de activación, sino _por qué_ se utilizan en diferentes contextos.

**Tamaño:** 651 líneas de código (incluidos comentarios educativos y ejemplos)

---

## Funciones Implementadas

### 1. **Sigmoid** ✓
```python
@staticmethod
def sigmoid(Z) -> Array
    """σ(z) = 1 / (1 + e^(-z))"""
```

**Características:**
- **Rango:** (0, 1) - Ideal para probabilidades
- **Derivada:** σ'(z) = σ(z) * (1 - σ(z))
- **Máximo derivada:** 0.25
- **Uso:** Capa de salida para clasificación binaria

**Ventajas:**
- ✓ Interpretable como probabilidad
- ✓ Suave y diferenciable

**Desventajas:**
- ✗ Sufre de vanishing gradients en extremos
- ✗ No centrado (media ≠ 0)
- ✗ Computacionalmente costoso (exponencial)

---

### 2. **Sigmoid Derivative** ✓
```python
@staticmethod
def sigmoid_derivative(A) -> Array
    """σ'(z) = A * (1 - A) [fórmula eficiente]"""
```

**Características:**
- Fórmula eficiente: no requiere recalcular exponencial
- Usa solo la salida del forward pass (A)
- Es la que se usa en backpropagation

---

### 3. **ReLU** ✓ (Recomendado para capas ocultas)
```python
@staticmethod
def relu(Z) -> Array
    """ReLU(z) = max(0, z)"""
```

**Características:**
- **Rango:** [0, ∞) - Sólo valores no-negativos
- **Derivada:** 1 si z > 0, 0 si z ≤ 0
- **Uso:** ESTÁNDAR para capas ocultas en redes modernas

**Ventajas:**
- ✓ Sin vanishing gradients (derivada = 1 en zona activa)
- ✓ Computacionalmente eficiente (solo comparación)
- ✓ Mejor para redes profundas
- ✓ Convergencia más rápida

**Problemas:**
- ✗ Dead ReLU: neuronas pueden "morir" (salida siempre 0)

**Variantes:**
- Leaky ReLU: permite pequeño gradiente cuando z≤0
- ELU: Exponencial suave para z<0
- GELU: Gaussiana suave

---

### 4. **ReLU Derivative** ✓
```python
@staticmethod
def relu_derivative(Z) -> Array
    """d(ReLU)/dZ = (Z > 0).astype(float)"""
```

Derivada eficiente de ReLU que mantiene gradientes constantes en zona activa.

---

### 5. **Tanh** ✓
```python
@staticmethod
def tanh(Z) -> Array
    """tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))"""
```

**Características:**
- **Rango:** [-1, 1] - Centrado en 0
- **Derivada:** tanh'(z) = 1 - tanh(z)²
- **Máximo derivada:** 1.0 (4x más fuerte que sigmoid)

**Comparación con Sigmoid:**
| Característica | Sigmoid | Tanh |
|---|---|---|
| Rango | (0, 1) | [-1, 1] |
| Media | ≈ 0.5 | ≈ 0.0 |
| Centrado | ✗ Lento | ✓ Rápido |
| Máx derivada | 0.25 | 1.0 |

**Cuándo usar:**
- Capas ocultas en redes pequeñas/medianas
- RNNs (aunque LSTM es mejor hoy)
- Datos centrados en 0

---

### 6. **Tanh Derivative** ✓
```python
@staticmethod
def tanh_derivative(A) -> Array
    """tanh'(z) = 1 - A²"""
```

Derivada eficiente: 4x más fuerte que sigmoid_derivative

---

### 7. **Softmax** ✓
```python
@staticmethod
def softmax(Z) -> Array
    """softmax(z_i) = e^(z_i) / Σ(e^(z_j))"""
```

**Características:**
- **Rango:** (0, 1) con restricción: Σ = 1 (probabilidades válidas)
- **Uso:** ÚNICO para capa de salida en clasificación multi-clase
- **Compatible con:** Cross-Entropy Loss

**Estabilidad Numérica (CRÍTICA):**
```python
# SIN estabilidad: puede causar overflow/underflow
softmax(z_i) = e^(z_i) / Σ(e^(z_j))  # ❌ Peligroso

# CON estabilidad: numéricamente seguro
softmax(z_i) = e^(z_i - max(z)) / Σ(e^(z_j - max(z)))  # ✓ Correcto
```

La implementación incluye esta técnica de normalización.

---

## Funciones Auxiliares para Debugging

### 1. **compare_activations(Z)**
Compara todas las funciones de activación para un mismo input

```python
Z = np.array([-2, -1, 0, 1, 2])
results = Activations.compare_activations(Z)
# {'sigmoid': [...], 'tanh': [...], 'relu': [...]}
```

### 2. **compare_derivatives(Z)**
Compara las derivadas de todas las activaciones

Muestra cómo el gradiente varía con la entrada - importante para entender backpropagation

### 3. **softmax_stability_test(Z)**
Verifica que Softmax es numéricamente estable

Valida:
- ✓ Suma de salidas ≈ 1.0
- ✓ Todos los valores en (0, 1)
- ✓ Sin NaN o Inf

---

## Tabla Comparativa Resumida

| Activación | Rango | Derivada Máx | Vanishing | Uso |
|---|---|---|---|---|
| **Sigmoid** | (0, 1) | 0.25 | ✗ Grave | Bin. Output |
| **Tanh** | [-1, 1] | 1.0 | ✗ Menos | Oculta* |
| **ReLU** | [0, ∞) | 1.0 | ✓ No | Oculta✓ |
| **Softmax** | (0,1) Σ=1 | - | ✓ No | Multi Output |

---

## Recomendaciones por Tipo de Problema

### Clasificación BINARIA (2 clases)
```
Capa salida: 1 neurona + Sigmoid
Capas ocultas: ReLU
Loss: Binary Cross-Entropy
```

### Clasificación MULTI-CLASE (>2 clases)
```
Capa salida: N neuronas + Softmax
Capas ocultas: ReLU
Loss: Categorical Cross-Entropy
```

### REGRESIÓN
```
Capa salida: Sin activación (Lineal)
Capas ocultas: ReLU
Loss: Mean Squared Error (MSE)
```

### Redes MUY PROFUNDAS (50+ capas)
```
Solo ReLU o variantes modernas
❌ EVITAR: Sigmoid/Tanh (imposible entrenar)
```

---

## Conclusión Moderna (2024)

**✓ HACER:**
- Capas ocultas: ReLU (o ELU, GELU, Swish)
- Capa salida binaria: Sigmoid
- Capa salida multi-clase: Softmax

**❌ EVITAR:**
- Capas ocultas con Sigmoid/Tanh (vanishing gradients)
- Softmax en capas ocultas (reservado para salida)

---

## Ejemplos de Uso

### Ejemplo 1: Aplicar funciones de activación
```python
from neural_network.activations import Activations
import numpy as np

Z = np.array([[-2, -1, 0, 1, 2]])

# Sigmoid
A_sigmoid = Activations.sigmoid(Z)

# ReLU
A_relu = Activations.relu(Z)

# Softmax (para 10 clases)
Z_softmax = np.random.randn(10, 32)  # 10 clases, 32 muestras
A_softmax = Activations.softmax(Z_softmax)
```

### Ejemplo 2: Calcular derivadas para backpropagation
```python
# Forward pass
A = Activations.sigmoid(Z)

# Para backpropagation
dA_dZ = Activations.sigmoid_derivative(A)

# Propagar gradientes
dL_dZ = dA_dZ * dL_dA
```

### Ejemplo 3: Verificar estabilidad numérica
```python
Z_extremo = np.array([[1000, -1000, 0]])
result = Activations.softmax_stability_test(Z_extremo)

if result['no_nan'] and result['sums_are_one']:
    print("✓ Softmax es numéricamente estable")
```

---

## Ejecución de Ejemplos

El archivo incluye una sección `if __name__ == "__main__"` que demuestra:

1. Entrada de prueba (Z)
2. Salida de cada activación
3. Rangos y estadísticas
4. Comparación de derivadas
5. Verificación de estabilidad de softmax

Para ejecutar:
```bash
cd /home/mordo/Documents/U/9no\ Semestre/IA/Proyectos/Proyecto\ 2
python3 neural_network/activations.py
```

---

## Integración con el Proyecto

Este módulo se usa en:
- `neural_network/layers.py` - Cada capa oculta/salida usa una activación
- `neural_network/network.py` - Coordinación de activaciones
- `test_layers.py` - Demostraciones
- `test_neural_network.py` - Entrenamientos completos

---

## Técnicas Educativas Utilizadas

1. **Comentarios Matemáticos:** Fórmulas con explicación intuitiva
2. **Visualizaciones ASCII:** Representaciones gráficas en comentarios
3. **Tablas Comparativas:** Comparación lado a lado de funciones
4. **Ejemplos Numéricos:** Valores concretos (ej: σ(-2)≈0.12)
5. **Warnings Educativos:** Advertencias sobre vanishing gradients, dead neurons
6. **Funciones de Debugging:** Herramientas para explorar comportamiento

---

## Resumen de Contenido

**Total de líneas:** 651
**Funciones:** 8 (4 activaciones + 4 derivadas)
**Funciones auxiliares:** 3 (para debugging)
**Ejemplos:** 1 bloque completo de demostración

**Cobertura:**
- ✓ Activaciones clásicas (Sigmoid, Tanh)
- ✓ Activaciones modernas (ReLU)
- ✓ Softmax para clasificación
- ✓ Todas las derivadas necesarias
- ✓ Estabilidad numérica
- ✓ Herramientas de debugging
- ✓ Ejemplos ejecutables

