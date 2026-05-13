"""
Ejemplo de uso básico de la Red Neuronal
Demuestra cómo entrenar y usar el modelo
"""

import numpy as np
import sys
import os

# Agregar directorio al path para importar
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neural_network.network import NeuralNetwork


def generate_synthetic_data(num_samples=1000, input_size=784, output_size=10, seed=42):
    """
    Genera datos sintéticos para prueba
    Simula imágenes MNIST normalizadas
    
    Args:
        num_samples: número de muestras
        input_size: dimensión de entrada (784 para 28x28)
        output_size: número de clases (10 para 0-9)
        seed: para reproducibilidad
        
    Returns:
        tuple: (X, Y) datos y etiquetas one-hot
    """
    np.random.seed(seed)
    
    # Generar datos: imágenes de píxeles normalizados [0, 1]
    X = np.random.rand(input_size, num_samples)
    
    # Generar etiquetas: clases aleatorias 0-9
    random_classes = np.random.randint(0, output_size, num_samples)
    
    # Convertir a one-hot encoding
    Y = np.eye(output_size)[:, random_classes]
    
    return X, Y


def example_basic_training():
    """
    Ejemplo 1: Entrenamiento básico
    """
    print("\n" + "="*60)
    print("EJEMPLO 1: ENTRENAMIENTO BÁSICO")
    print("="*60 + "\n")
    
    # 1. Crear red neuronal
    print("1. Creando red neuronal...")
    print("   - Entrada: 784 neuronas")
    print("   - Oculta: 64 neuronas (ReLU)")
    print("   - Salida: 10 neuronas (Softmax)")
    
    nn = NeuralNetwork(
        input_size=784,
        hidden_size=64,
        output_size=10,
        learning_rate=0.1,
        random_seed=42
    )
    print("   ✓ Red creada\n")
    
    # 2. Generar datos de entrenamiento
    print("2. Generando datos sintéticos...")
    X_train, Y_train = generate_synthetic_data(num_samples=500, seed=42)
    X_val, Y_val = generate_synthetic_data(num_samples=100, seed=43)
    
    print(f"   - Datos entrenamiento: X{X_train.shape}, Y{Y_train.shape}")
    print(f"   - Datos validación: X{X_val.shape}, Y{Y_val.shape}")
    print("   ✓ Datos generados\n")
    
    # 3. Entrenar
    print("3. Entrenando red (10 épocas)...")
    print("-" * 60)
    nn.train(
        X_train=X_train,
        Y_train=Y_train,
        X_val=X_val,
        Y_val=Y_val,
        epochs=10,
        batch_size=32,
        verbose=True
    )
    print("-" * 60)
    print("   ✓ Entrenamiento completado\n")
    
    # 4. Hacer predicciones
    print("4. Realizando predicciones...")
    predictions = nn.predict(X_val)
    print(f"   Primeras 10 predicciones: {predictions[:10]}")
    print("   ✓ Predicciones completadas\n")
    
    # 5. Evaluar
    print("5. Evaluando modelo...")
    metrics = nn.evaluate(X_val, Y_val)
    print(f"   - Loss: {metrics['loss']:.6f}")
    print(f"   - Accuracy: {metrics['accuracy']:.4f}")
    print(f"   - Precision media: {np.mean(metrics['precision']):.4f}")
    print(f"   - Recall media: {np.mean(metrics['recall']):.4f}")
    print("   ✓ Evaluación completada\n")


def example_manual_forward_backward():
    """
    Ejemplo 2: Forward y Backward pass manuales
    (Para entender el flujo matemático)
    """
    print("\n" + "="*60)
    print("EJEMPLO 2: FORWARD Y BACKWARD MANUALES")
    print("="*60 + "\n")
    
    # Crear red
    nn = NeuralNetwork(input_size=784, hidden_size=64, output_size=10)
    
    # Datos pequeños
    X = np.random.randn(784, 5)
    Y = np.eye(10)[:, np.random.randint(0, 10, 5)]
    
    print("1. Forward Pass (predicción)...")
    A_output, cache = nn.forward_pass(X)
    print(f"   - Input shape: {X.shape}")
    print(f"   - Output shape: {A_output.shape}")
    print(f"   - Salida (softmax) - Primeros 5 valores de 1ª muestra:")
    print(f"     {A_output[:5, 0]}")
    print(f"   - Suma de probabilidades: {np.sum(A_output[:, 0]):.6f} (debe ser ≈ 1.0)")
    print("   ✓ Forward pass completado\n")
    
    print("2. Backward Pass (cálculo de gradientes)...")
    gradients = nn.backward_pass(cache, Y)
    print(f"   - dW1 (gradientes entrada→oculta): {gradients['dW_input_hidden'].shape}")
    print(f"   - db1 (gradientes bias oculto): {gradients['db_hidden'].shape}")
    print(f"   - dW2 (gradientes oculta→salida): {gradients['dW_hidden_output'].shape}")
    print(f"   - db2 (gradientes bias salida): {gradients['db_output'].shape}")
    print("   ✓ Backward pass completado\n")
    
    print("3. Actualización de pesos...")
    print(f"   - Learning rate: {nn.learning_rate}")
    nn.update_weights(gradients)
    print("   ✓ Pesos actualizados\n")


def example_probability_analysis():
    """
    Ejemplo 3: Análisis de probabilidades
    Muestra cómo la red da probabilidades para cada clase
    """
    print("\n" + "="*60)
    print("EJEMPLO 3: ANÁLISIS DE PROBABILIDADES")
    print("="*60 + "\n")
    
    # Crear y entrenar red
    nn = NeuralNetwork(learning_rate=0.1)
    X_train, Y_train = generate_synthetic_data(num_samples=300)
    
    print("Entrenando red (5 épocas)...")
    nn.train(X_train, Y_train, epochs=5, verbose=False)
    print("✓ Entrenamiento completado\n")
    
    # Obtener probabilidades
    X_test, Y_test = generate_synthetic_data(num_samples=5, seed=99)
    
    print("Analizando probabilidades de predicción:")
    print("-" * 60)
    
    probabilities = nn.predict_proba(X_test)
    predictions = nn.predict(X_test)
    true_labels = np.argmax(Y_test, axis=0)
    
    for i in range(5):
        print(f"\nMuestra {i+1}:")
        print(f"  Etiqueta verdadera: {true_labels[i]}")
        print(f"  Predicción: {predictions[i]}")
        print(f"  Confianza: {probabilities[predictions[i], i]:.4f}")
        print(f"  Top-3 clases:")
        
        # Obtener top-3
        top3_indices = np.argsort(probabilities[:, i])[-3:][::-1]
        for rank, class_idx in enumerate(top3_indices, 1):
            print(f"    {rank}. Clase {class_idx}: {probabilities[class_idx, i]:.4f}")
    
    print("-" * 60 + "\n")


def example_weight_analysis():
    """
    Ejemplo 4: Análisis de pesos
    Muestra estadísticas de los pesos durante entrenamiento
    """
    print("\n" + "="*60)
    print("EJEMPLO 4: ANÁLISIS DE PESOS")
    print("="*60 + "\n")
    
    # Crear red
    nn = NeuralNetwork(learning_rate=0.1)
    
    # Obtener pesos iniciales
    weights = nn.get_weights()
    print("PESOS INICIALES (He Initialization):")
    print(f"  W1 (entrada→oculta):")
    print(f"    - Media: {np.mean(weights['W_input_hidden']):.6f}")
    print(f"    - Std: {np.std(weights['W_input_hidden']):.6f}")
    print(f"    - Min: {np.min(weights['W_input_hidden']):.6f}")
    print(f"    - Max: {np.max(weights['W_input_hidden']):.6f}")
    
    print(f"\n  W2 (oculta→salida):")
    print(f"    - Media: {np.mean(weights['W_hidden_output']):.6f}")
    print(f"    - Std: {np.std(weights['W_hidden_output']):.6f}")
    print(f"    - Min: {np.min(weights['W_hidden_output']):.6f}")
    print(f"    - Max: {np.max(weights['W_hidden_output']):.6f}")
    
    # Entrenar
    print("\n\nEntrenando...")
    X_train, Y_train = generate_synthetic_data(num_samples=300)
    nn.train(X_train, Y_train, epochs=10, verbose=False)
    
    # Obtener pesos después
    weights_after = nn.get_weights()
    print("\nPESOS DESPUÉS DEL ENTRENAMIENTO:")
    print(f"  W1 (entrada→oculta):")
    print(f"    - Media: {np.mean(weights_after['W_input_hidden']):.6f}")
    print(f"    - Std: {np.std(weights_after['W_input_hidden']):.6f}")
    print(f"    - Min: {np.min(weights_after['W_input_hidden']):.6f}")
    print(f"    - Max: {np.max(weights_after['W_input_hidden']):.6f}")
    
    print(f"\n  W2 (oculta→salida):")
    print(f"    - Media: {np.mean(weights_after['W_hidden_output']):.6f}")
    print(f"    - Std: {np.std(weights_after['W_hidden_output']):.6f}")
    print(f"    - Min: {np.min(weights_after['W_hidden_output']):.6f}")
    print(f"    - Max: {np.max(weights_after['W_hidden_output']):.6f}\n")


if __name__ == "__main__":
    print("\n" + "🧠" * 30)
    print("RED NEURONAL DESDE CERO - EJEMPLOS DE USO")
    print("🧠" * 30)
    
    try:
        # Ejecutar ejemplos
        example_basic_training()
        example_manual_forward_backward()
        example_probability_analysis()
        example_weight_analysis()
        
        print("\n" + "="*60)
        print("✅ TODOS LOS EJEMPLOS EJECUTADOS EXITOSAMENTE")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error durante ejecución: {e}")
        import traceback
        traceback.print_exc()
