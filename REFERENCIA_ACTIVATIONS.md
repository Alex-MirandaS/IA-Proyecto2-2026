# REFERENCIA RÁPIDA: activations.py

## API de Funciones

```python
class Activations:
    
    # FUNCIONES PRINCIPALES
    @staticmethod
    def sigmoid(Z) -> ndarray              # σ(z) ∈ (0, 1)
    
    @staticmethod
    def relu(Z) -> ndarray                 # max(0, z) ∈ [0, ∞)
    
    @staticmethod
    def tanh(Z) -> ndarray                 # tanh(z) ∈ [-1, 1]
    
    @staticmethod
    def softmax(Z) -> ndarray              # ∑=1, ∈ (0, 1)
    
    # DERIVADAS
    @staticmethod
    def sigmoid_derivative(A) -> ndarray   # a(1-a)
    
    @staticmethod
    def relu_derivative(Z) -> ndarray      # 1 si z>0, 0 si z≤0
    
    @staticmethod
    def tanh_derivative(A) -> ndarray      # 1 - a²
    
    # HERRAMIENTAS DE DEBUG
    @staticmethod
    def compare_activations(Z) -> dict     # Compara todas las activaciones
    
    @staticmethod
    def compare_derivatives(Z) -> dict     # Compara todas las derivadas
    
    @staticmethod
    def softmax_stability_test(Z) -> dict  # Valida estabilidad numérica
```

---

## Matriz de Decisión

| Problema | Capa Oculta | Capa Salida | Loss |
|---|---|---|---|
| **Binario** | ReLU | Sigmoid | Binary CE |
| **Multi-clase** | ReLU | Softmax | Categorical CE |
| **Regresión** | ReLU | Lineal | MSE |

---

## Snippets Comunes

### Forward Pass
```python
from neural_network.activations import Activations

# Hidden layer
Z = W_hidden @ X + b_hidden
A = Activations.relu(Z)

# Output layer (classification)
Z_out = W_out @ A + b_out
A_out = Activations.softmax(Z_out)
```

### Backward Pass
```python
# Gradientes for output layer (with softmax + cross-entropy)
dL_dZ_out = A_out - Y  # Ya derivada

# Gradientes for hidden layer
dA = W_out.T @ dL_dZ_out
dZ = Activations.relu_derivative(Z) * dA
```

### Debugging
```python
# Comprobar vanishing gradients
derivs = Activations.compare_derivatives(Z)
print(f"Sigmoid max deriv: {max(derivs['sigmoid_derivative'])}")  # ~0.25
print(f"ReLU max deriv: {max(derivs['relu_derivative'])}")        # 1.0

# Comprobar estabilidad softmax con valores extremos
Z_extreme = np.array([[1000, -1000, 0]])
result = Activations.softmax_stability_test(Z_extreme)
assert result['no_nan'] and result['no_inf']
```

---

## Ventajas/Desventajas en Tabla

```
SIGMOID
─────────────────────────────────
Ventaja:     ✓ Interpretable como P(clase)
Desventaja:  ✗ Vanishing gradients
Uso:         Salida binaria

RELU
─────────────────────────────────
Ventaja:     ✓ Sin vanishing gradients
             ✓ Mucho más rápido
Desventaja:  ✗ Dead neurons posible
Uso:         Capas ocultas (ESTÁNDAR)

TANH
─────────────────────────────────
Ventaja:     ✓ Centrado (media=0)
             ✓ Derivada más fuerte que sigmoid
Desventaja:  ✗ Vanishing gradients aún
Uso:         Capas ocultas (alternativa)

SOFTMAX
─────────────────────────────────
Ventaja:     ✓ Probabilidades válidas
             ✓ Derivada simple con CE
Desventaja:  ✗ Solo para salida
Uso:         Salida multi-clase
```

---

## Ejemplos de Valores

```python
Z = np.array([-2, -1, 0, 1, 2])

# SIGMOID
Activations.sigmoid(Z)      # [0.119, 0.269, 0.5, 0.731, 0.881]
Activations.sigmoid_derivative(...)  # [0.106, 0.197, 0.25, 0.197, 0.106]

# RELU
Activations.relu(Z)         # [0, 0, 0, 1, 2]
Activations.relu_derivative(Z)  # [0, 0, 0, 1, 1]

# TANH
Activations.tanh(Z)         # [-0.964, -0.762, 0.0, 0.762, 0.964]
Activations.tanh_derivative(...) # [0.071, 0.418, 1.0, 0.418, 0.071]
```

---

## Puntos Clave

1. **ReLU es estándar** para capas ocultas en 2024
2. **Sigmoid para binario**, Softmax para multi-clase
3. **Vanishing gradients**: Sigmoid/Tanh malos en redes profundas
4. **Softmax REQUIERE** restar máximo (implementado)
5. **Dead ReLU** es un problema real pero manejable

---

## Archivo Completo

**Ubicación:** `/home/mordo/Documents/U/9no Semestre/IA/Proyectos/Proyecto 2/neural_network/activations.py`
**Líneas:** 651
**Funciones:** 8
**Auxiliares:** 3
**Ejemplos:** Sección `if __name__ == "__main__"` incluida

---

## Para Ejecutar Ejemplos

```bash
cd "/home/mordo/Documents/U/9no Semestre/IA/Proyectos/Proyecto 2"
python3 neural_network/activations.py
```

Mostrará:
- Comparación de activaciones
- Rangos de salida
- Comparación de derivadas
- Verificación de estabilidad softmax
