"""
Ejemplos de uso de la clase Layer
Demuestra cómo crear y usar capas neuronales
"""

import numpy as np
from neural_network.layers import (
    Layer, HiddenLayer, OutputLayer, InputLayer, DenseLayer
)


def example_1_basic_hidden_layer():
    """
    Ejemplo 1: Crear una capa oculta básica
    """
    print("\n" + "="*70)
    print("EJEMPLO 1: CREAR UNA CAPA OCULTA")
    print("="*70 + "\n")
    
    # Crear capa oculta: 784 entrada → 64 neuronas
    print("Creando capa oculta...")
    hidden_layer = HiddenLayer(
        number_of_neurons=64,
        prev_layer_size=784,
        layer_name="hidden_layer_1"
    )
    print(f"✓ Capa oculta creada\n")
    
    # Información de la capa
    info = hidden_layer.get_layer_info()
    print("Información de la capa:")
    print(f"  - Nombre: {info['layer_name']}")
    print(f"  - Neuronas: {info['number_of_neurons']}")
    print(f"  - Entrada (prev): {info['prev_layer_size']}")
    print(f"  - Forma pesos: {info['weights_shape']}")
    print(f"  - Forma bias: {info['bias_shape']}\n")
    
    # Estadísticas de pesos
    stats = hidden_layer.get_weight_statistics()
    print("Estadísticas de pesos iniciales:")
    print(f"  - Media: {stats['mean']:.6f}")
    print(f"  - Std: {stats['std']:.6f}")
    print(f"  - Min: {stats['min']:.6f}")
    print(f"  - Max: {stats['max']:.6f}")
    print(f"  - Tiene NaN: {stats['has_nan']}")
    print(f"  - Tiene Inf: {stats['has_inf']}\n")


def example_2_forward_pass():
    """
    Ejemplo 2: Realizar forward pass a través de una capa
    """
    print("\n" + "="*70)
    print("EJEMPLO 2: FORWARD PASS A TRAVÉS DE LA CAPA")
    print("="*70 + "\n")
    
    # Crear capas
    print("Creando arquitectura simple: 784 → 64 → 10")
    hidden = HiddenLayer(64, 784, "hidden")
    output = OutputLayer(10, 64, "output")
    print("✓ Capas creadas\n")
    
    # Datos de entrada simulados
    batch_size = 32  # batch de 32 imágenes
    X = np.random.randn(784, batch_size) / 255  # Normalizar
    
    print(f"Datos de entrada: X.shape = {X.shape}")
    print(f"  - 784 características (píxeles)")
    print(f"  - 32 muestras (batch_size)\n")
    
    # Forward pass por capa oculta
    print("Forward pass - Capa oculta:")
    A_hidden = hidden.forward_pass(X)
    print(f"  - Z shape: {hidden.z_values.shape}")
    print(f"  - A shape: {A_hidden.shape}")
    print(f"  - Min Z: {np.min(hidden.z_values):.4f}")
    print(f"  - Max Z: {np.max(hidden.z_values):.4f}")
    print(f"  - ReLU activó {np.sum(A_hidden > 0)} neuronas de 64×32 = {100*np.sum(A_hidden > 0)/(64*32):.1f}%\n")
    
    # Forward pass por capa output
    print("Forward pass - Capa salida:")
    A_output = output.forward_pass(A_hidden)
    print(f"  - Z shape: {output.z_values.shape}")
    print(f"  - A shape: {A_output.shape}")
    print(f"  - Softmax suma (debe ser ≈1.0):")
    
    # Verificar que softmax suma a 1
    sums = np.sum(A_output, axis=0)
    print(f"    - Muestra 1: {sums[0]:.6f}")
    print(f"    - Muestra 2: {sums[1]:.6f}")
    print(f"    - Media: {np.mean(sums):.6f}\n")
    
    # Mostrar predicciones
    print("Predicciones (probabilidades para 3 muestras):")
    predictions = np.argmax(A_output, axis=0)  # Clase predicha
    for i in range(3):
        print(f"  Muestra {i+1}:")
        print(f"    - Clase predicha: {predictions[i]}")
        print(f"    - Probabilidades top-3:")
        top3_idx = np.argsort(A_output[:, i])[-3:][::-1]
        for rank, class_idx in enumerate(top3_idx, 1):
            print(f"      {rank}. Clase {class_idx}: {A_output[class_idx, i]:.4f}")
        print()


def example_3_save_and_load_values():
    """
    Ejemplo 3: Guardar y acceder a valores de la capa
    """
    print("\n" + "="*70)
    print("EJEMPLO 3: GUARDAR Y ACCEDER A VALORES")
    print("="*70 + "\n")
    
    # Crear capa
    layer = HiddenLayer(64, 784, "demo")
    
    # Generar datos
    X = np.random.randn(784, 10)
    
    # Forward pass
    A = layer.forward_pass(X)
    print(f"✓ Forward pass completado\n")
    
    # Guardar delta manualmente (simulando backprop)
    print("Guardando delta (error/gradiente) manualmente...")
    fake_delta = np.random.randn(64, 10) * 0.01  # Pequeños gradientes
    layer.save_delta(fake_delta)
    print(f"✓ Delta guardado")
    print(f"  - Delta shape: {layer.delta.shape}")
    print(f"  - Delta mean: {np.mean(layer.delta):.6f}")
    print(f"  - Delta std: {np.std(layer.delta):.6f}\n")
    
    # Acceder a valores internos
    print("Valores internos de la capa:")
    print(f"  - Z (pre-activación):")
    print(f"    - Shape: {layer.z_values.shape}")
    print(f"    - Mean: {np.mean(layer.z_values):.4f}")
    print(f"    - Std: {np.std(layer.z_values):.4f}")
    print(f"  - A (post-activación):")
    print(f"    - Shape: {layer.activations.shape}")
    print(f"    - Min: {np.min(layer.activations):.6f} (ReLU ≥ 0)")
    print(f"    - Max: {np.max(layer.activations):.6f}")
    print(f"  - A_prev (entrada guardada):")
    print(f"    - Shape: {layer.A_prev.shape}")
    print(f"    - Misma como input: {np.allclose(layer.A_prev, X)}\n")


def example_4_reset_values():
    """
    Ejemplo 4: Reiniciar valores temporales
    """
    print("\n" + "="*70)
    print("EJEMPLO 4: REINICIAR VALORES TEMPORALES")
    print("="*70 + "\n")
    
    # Crear y usar capa
    layer = HiddenLayer(64, 784, "test")
    X = np.random.randn(784, 10)
    
    print("Después de forward pass:")
    A = layer.forward_pass(X)
    print(f"  - Z is None: {layer.z_values is None}")
    print(f"  - A is None: {layer.activations is None}")
    print(f"  - delta is None: {layer.delta is None}")
    print(f"  - Forward passes: {layer.forward_passes}\n")
    
    # Guardar delta
    delta = np.random.randn(64, 10)
    layer.save_delta(delta)
    print("Después de guardar delta:")
    print(f"  - delta is None: {layer.delta is None}")
    print(f"  - Backward passes: {layer.backward_passes}\n")
    
    # Reiniciar
    print("Reiniciando valores temporales...")
    layer.reset_temporary_values()
    print(f"  - Z is None: {layer.z_values is None}")
    print(f"  - A is None: {layer.activations is None}")
    print(f"  - delta is None: {layer.delta is None}")
    print(f"  - A_prev is None: {layer.A_prev is None}")
    print(f"\n  - Pesos NO fueron reiniciados:")
    print(f"    - Weights shape: {layer.weights.shape}")
    print(f"    - Weights están intactos: {np.any(layer.weights != 0)}\n")


def example_5_input_output_layers():
    """
    Ejemplo 5: Usar capas especializadas (Input y Output)
    """
    print("\n" + "="*70)
    print("EJEMPLO 5: CAPAS ESPECIALIZADAS (Input y Output)")
    print("="*70 + "\n")
    
    # Crear capas especializadas
    print("Creando capas especializadas:")
    input_layer = InputLayer(784, "entrada")
    print("  ✓ Input layer (sin pesos ni bias)")
    
    print("\nInput Layer info:")
    print(f"  - Weights: {input_layer.weights}")
    print(f"  - Bias: {input_layer.bias}")
    print(f"  - Tiene pesos: No (es capa entrada)\n")
    
    # Output layer
    output_layer = OutputLayer(10, 64, "salida")
    print("  ✓ Output layer (Softmax)")
    
    info = output_layer.get_layer_info()
    print("\nOutput Layer info:")
    print(f"  - Función activación: {info['activation_function']}")
    print(f"  - Neuronas: {info['number_of_neurons']}")
    print(f"  - Entrada: {info['prev_layer_size']}\n")
    
    # Forward pass input layer
    print("Forward pass Input Layer:")
    X_raw = np.random.randn(784, 5)
    X_input = input_layer.forward_pass(X_raw)
    print(f"  - Input sin cambios: {np.allclose(X_input, X_raw)}")
    print(f"  - Z = A = X_raw (sin transformación)\n")


def example_6_multilayer_network():
    """
    Ejemplo 6: Red multicapa completa
    """
    print("\n" + "="*70)
    print("EJEMPLO 6: RED NEURONAL MULTICAPA COMPLETA")
    print("="*70 + "\n")
    
    # Arquitectura: 784 → 128 → 64 → 10
    print("Arquitectura de la red:")
    print("  784 (entrada) → 128 (oculta) → 64 (oculta) → 10 (salida)\n")
    
    # Crear capas
    print("Creando capas...")
    hidden1 = HiddenLayer(128, 784, "hidden_1")
    hidden2 = HiddenLayer(64, 128, "hidden_2")
    output = OutputLayer(10, 64, "output")
    print("✓ Capas creadas\n")
    
    # Datos
    batch_size = 16
    X = np.random.randn(784, batch_size) / 255
    Y_true = np.eye(10)[:, np.random.randint(0, 10, batch_size)]
    
    print(f"Forward pass a través de la red:")
    print(f"  Input: {X.shape}")
    
    # Forward pass
    A1 = hidden1.forward_pass(X)
    print(f"  → Hidden 1 (ReLU): {A1.shape}")
    
    A2 = hidden2.forward_pass(A1)
    print(f"  → Hidden 2 (ReLU): {A2.shape}")
    
    predictions = output.forward_pass(A2)
    print(f"  → Output (Softmax): {predictions.shape}\n")
    
    # Análisis de predicciones
    print("Análisis de predicciones:")
    predicted_classes = np.argmax(predictions, axis=0)
    true_classes = np.argmax(Y_true, axis=0)
    accuracy = np.mean(predicted_classes == true_classes)
    print(f"  - Accuracy (fortuita): {accuracy:.2%}")
    print(f"  - Esto es esperado (red sin entrenar, pesos aleatorios)\n")
    
    # Información de la red
    print("Información de capas:")
    for layer in [hidden1, hidden2, output]:
        info = layer.get_layer_info()
        print(f"  {info['layer_name']}:")
        print(f"    - Neuronas: {info['number_of_neurons']}")
        print(f"    - Entrada: {info['prev_layer_size']}")
        print(f"    - Activación: {info['activation_function']}\n")


def example_7_layer_debugging():
    """
    Ejemplo 7: Debugging de capas
    """
    print("\n" + "="*70)
    print("EJEMPLO 7: DEBUGGING DE CAPAS")
    print("="*70 + "\n")
    
    # Crear capa
    layer = HiddenLayer(64, 784)
    
    # Hacer múltiples forward/backward passes
    print("Simulando entrenamiento (múltiples passes):")
    for epoch in range(3):
        # Forward
        X = np.random.randn(784, 32)
        A = layer.forward_pass(X)
        
        # Backward (simulado)
        delta = np.random.randn(64, 32) * 0.01
        layer.save_delta(delta)
        
        # Reset
        layer.reset_temporary_values()
        
        print(f"  Época {epoch+1}: forward={layer.forward_passes}, backward={layer.backward_passes}")
    
    print(f"\nContadores finales:")
    print(f"  - Forward passes: {layer.forward_passes}")
    print(f"  - Backward passes: {layer.backward_passes}\n")
    
    # Estadísticas de pesos (no cambiaron porque no hay optimizer)
    stats = layer.get_weight_statistics()
    print("Estadísticas de pesos (sin cambios - no hay optimizer):")
    print(f"  - Media: {stats['mean']:.6f}")
    print(f"  - Std: {stats['std']:.6f}")
    print(f"  - Status: {'⚠️ NaN detectado!' if stats['has_nan'] else '✓ Normal'}")


if __name__ == "__main__":
    print("\n" + "🧠" * 35)
    print("EJEMPLOS DE USO - CLASE LAYER")
    print("🧠" * 35)
    
    try:
        # Ejecutar todos los ejemplos
        example_1_basic_hidden_layer()
        example_2_forward_pass()
        example_3_save_and_load_values()
        example_4_reset_values()
        example_5_input_output_layers()
        example_6_multilayer_network()
        example_7_layer_debugging()
        
        print("\n" + "="*70)
        print("✅ TODOS LOS EJEMPLOS EJECUTADOS EXITOSAMENTE")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error durante ejecución: {e}")
        import traceback
        traceback.print_exc()
