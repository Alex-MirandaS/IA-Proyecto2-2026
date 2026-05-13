# 🚀 QUICK START GUIDE - Red Neuronal

## ⚡ Inicio Rápido (5 minutos)

### 1️⃣ Instalación de Dependencias
```bash
pip install numpy
```

### 2️⃣ Importar y Crear Red
```python
from neural_network.network import NeuralNetwork
import numpy as np

# Crear red: 784 entrada → 64 oculta → 10 salida
nn = NeuralNetwork(input_size=784, hidden_size=64, output_size=10, learning_rate=0.1)
```

### 3️⃣ Preparar Datos
```python
# Ejemplo con datos aleatorios
# Nota: En producción, usar dataset real (MNIST, etc.)

# Datos de entrenamiento
X_train = np.random.randn(784, 1000) / 255  # 1000 imágenes 28x28
Y_train = np.eye(10)[:, np.random.randint(0, 10, 1000)]  # One-hot

# Datos de prueba
X_test = np.random.randn(784, 200) / 255
Y_test = np.eye(10)[:, np.random.randint(0, 10, 200)]
```

### 4️⃣ Entrenar
```python
# Entrenar por 50 épocas
nn.train(X_train, Y_train, epochs=50, batch_size=32, verbose=True)
```

### 5️⃣ Predecir y Evaluar
```python
# Predicción
predictions = nn.predict(X_test[:, :10])  # Primeras 10 muestras
print(predictions)

# Evaluación completa
metrics = nn.evaluate(X_test, Y_test)
print(f"Accuracy: {metrics['accuracy']:.4f}")
```

---

## 🎯 Opciones Comunes

### Cambiar Arquitectura
```python
nn = NeuralNetwork(
    input_size=784,      # Tamaño entrada (píxeles)
    hidden_size=128,     # ← Aumentar capacidad
    output_size=10,      # Clases
    learning_rate=0.01   # ← Bajar para convergencia más suave
)
```

### Entrenar con Validación
```python
nn.train(
    X_train, Y_train,
    epochs=100,
    batch_size=64,       # Lotes más grandes = más rápido
    X_val=X_val,         # Datos validación
    Y_val=Y_val,
    verbose=True
)
```

### Ver Probabilidades
```python
probabilities = nn.predict_proba(X_test)  # (10, n_samples)
print(probabilities[:, 0])  # Probabilidades para 1ª muestra
```

### Guardar/Cargar Pesos
```python
# Guardar
weights = nn.get_weights()
np.save('model_weights.npy', weights)

# Cargar
loaded_weights = np.load('model_weights.npy', allow_pickle=True).item()
nn.set_weights(loaded_weights)
```

---

## 📊 Obtener Información del Entrenamiento

### Histórico de Pérdida
```python
history = nn.get_training_history()
print(history['loss'])      # Lista de pérdidas por época
print(history['accuracy'])  # Lista de accuracy por época
```

### Estadísticas Detalladas
```python
metrics = nn.evaluate(X_test, Y_test)

print(f"Loss: {metrics['loss']}")
print(f"Accuracy: {metrics['accuracy']}")
print(f"Precision: {metrics['precision']}")  # Por clase
print(f"Recall: {metrics['recall']}")        # Por clase
print(f"F1-Score: {metrics['f1']}")          # Por clase
```

---

## ⚠️ Troubleshooting

### Problema: Accuracy no mejora
```python
# Solución: Aumentar learning rate
nn = NeuralNetwork(learning_rate=0.5)

# O aumentar hidden_size
nn = NeuralNetwork(hidden_size=256)
```

### Problema: Predicciones NaN
```python
# Solución: Reducir learning rate
nn = NeuralNetwork(learning_rate=0.01)

# O normalizar datos
X_train = X_train / 255  # Rango [0, 1]
```

### Problema: Entrenamiento lento
```python
# Solución: Aumentar batch_size
nn.train(X_train, Y_train, batch_size=128)

# O reducir epochs al probar
nn.train(X_train, Y_train, epochs=10)
```

---

## 🔬 Exploración Educativa

### Ver arquitectura
```python
print(f"Entrada: {nn.input_size}")
print(f"Oculta: {nn.hidden_size}")
print(f"Salida: {nn.output_size}")

# Formas de pesos
print(nn.W_input_hidden.shape)    # (64, 784)
print(nn.W_hidden_output.shape)   # (10, 64)
```

### Forward pass manual
```python
# Ver cálculo paso a paso
A_output, cache = nn.forward_pass(X_test[:, :1])

print(f"Input: {X_test[:, :1].shape}")
print(f"Z1 (pre-act oculta): {cache['Z1'].shape}")
print(f"A1 (act oculta): {cache['A1'].shape}")
print(f"Z2 (pre-act salida): {cache['Z2'].shape}")
print(f"A2 (probabilidades): {A_output.shape}")
```

### Backward pass manual
```python
# Ver gradientes
X_mini = X_train[:, :32]
Y_mini = Y_train[:, :32]

A_out, cache = nn.forward_pass(X_mini)
gradients = nn.backward_pass(cache, Y_mini)

print(f"dW1: {gradients['dW_input_hidden'].shape}")
print(f"dW2: {gradients['dW_hidden_output'].shape}")
```

---

## 📚 Para Aprender Más

1. **Conceptos básicos** → Lee `DOCUMENTACION_RED_NEURONAL.md`
2. **Ejemplos completos** → Ejecuta `test_neural_network.py`
3. **Código fuente** → Revisa `neural_network/network.py`
4. **Ecuaciones** → Consulta comentarios en cada módulo

---

## 🎓 Experimentos Sugeridos

```python
# 1. Probar diferentes arquitecturas
configs = [
    {'hidden_size': 32, 'lr': 0.1},
    {'hidden_size': 64, 'lr': 0.1},
    {'hidden_size': 128, 'lr': 0.05},
    {'hidden_size': 256, 'lr': 0.01},
]

for config in configs:
    nn = NeuralNetwork(**config)
    nn.train(X_train, Y_train, epochs=20, verbose=False)
    metrics = nn.evaluate(X_test, Y_test)
    print(f"Config {config} → Accuracy: {metrics['accuracy']:.4f}")

# 2. Convergencia vs Learning Rate
lrs = [0.001, 0.01, 0.1, 0.5]
for lr in lrs:
    nn = NeuralNetwork(learning_rate=lr)
    nn.train(X_train, Y_train, epochs=50, verbose=False)
    print(f"LR {lr}: {nn.get_training_history()['accuracy'][-1]:.4f}")

# 3. Efecto del tamaño de batch
for batch_size in [8, 32, 128, 256]:
    nn = NeuralNetwork()
    nn.train(X_train, Y_train, batch_size=batch_size, epochs=20, verbose=False)
    print(f"Batch {batch_size}: {nn.get_training_history()['loss'][-1]:.6f}")
```

---

## 💡 Tips Finales

✅ **Siempre normalizar datos**: X = X / X.max()  
✅ **Usar validación**: Detecta sobreajuste  
✅ **Vigilar Loss**: Si sube, learning_rate es demasiado grande  
✅ **Experimentar**: Probar diferentes hiperparámetros  
✅ **Entender el código**: Lee las ecuaciones en los comentarios  

---

**¿Listo para entrenar tu red? ¡Comienza con `test_neural_network.py`!** 🚀
