"""
EJEMPLO PRÁCTICO: Usar matrix_utils.py para Debugging de Red Neuronal

Este script demuestra usar matrix_utils.py para:
1. Validar arquitectura de red
2. Debugear forward pass
3. Detectar problemas numéricos
4. Generar reportes
"""

import sys
import numpy as np

# Agregar path si es necesario
sys.path.insert(0, '/home/mordo/Documents/U/9no Semestre/IA/Proyectos/Proyecto 2')

from utils.matrix_utils import (
    validate_matrix_multiplication,
    get_matrix_shape,
    transpose_matrix,
    print_matrix_summary,
    pretty_print_matrix,
    check_for_nan,
    matrix_statistics,
    create_summary_report,
    compare_matrices
)


def example_1_validate_architecture():
    """
    EJEMPLO 1: Validar que la arquitectura de la red es correcta
    """
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 20 + "EJEMPLO 1: VALIDAR ARQUITECTURA" + " " * 28 + "║")
    print("╚" + "═" * 78 + "╝")
    
    # Arquitectura MNIST: 784 → 64 → 10
    W1 = np.random.randn(64, 784) * np.sqrt(2.0 / 784)      # He init
    b1 = np.zeros((64, 1))
    W2 = np.random.randn(10, 64) * np.sqrt(2.0 / 64)        # He init
    b2 = np.zeros((10, 1))
    
    print("\n✓ PESOS CREADOS:")
    print(f"  W1: {get_matrix_shape(W1)} (entrada → oculta)")
    print(f"  b1: {get_matrix_shape(b1)}")
    print(f"  W2: {get_matrix_shape(W2)} (oculta → salida)")
    print(f"  b2: {get_matrix_shape(b2)}")
    
    # Verificar multiplicaciones
    print("\n✓ VALIDACIÓN DE MULTIPLICACIONES:")
    
    X_batch = np.random.randn(784, 32)  # 32 muestras
    print(f"\n  Input shape: {X_batch.shape}")
    print(f"  ¿W1 @ X? {validate_matrix_multiplication(W1, X_batch)}", end="")
    print(" ✓ OK" if validate_matrix_multiplication(W1, X_batch) else " ✗ ERROR")
    
    # Simular forward pass
    print("\n✓ FORWARD PASS:")
    Z1 = W1 @ X_batch + b1
    print(f"  Z1 = W1 @ X + b1 → {get_matrix_shape(Z1)}")
    print(f"  ¿W2 @ Z1? {validate_matrix_multiplication(W2, Z1)}", end="")
    print(" ✗ ERROR - Necesitamos activación primero" 
          if not validate_matrix_multiplication(W2, Z1) else " ✓ OK")
    
    # Aplicar activación
    A1 = np.tanh(Z1)  # activación temporal
    print(f"  A1 = tanh(Z1) → {get_matrix_shape(A1)}")
    print(f"  ¿W2 @ A1? {validate_matrix_multiplication(W2, A1)}", end="")
    print(" ✓ OK" if validate_matrix_multiplication(W2, A1) else " ✗ ERROR")
    
    Z2 = W2 @ A1 + b2
    print(f"  Z2 = W2 @ A1 + b2 → {get_matrix_shape(Z2)}")
    
    print("\n✓ CONCLUSIÓN: Arquitectura validada correctamente!")


def example_2_detect_numeric_problems():
    """
    EJEMPLO 2: Detectar problemas numéricos comunes
    """
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 17 + "EJEMPLO 2: DETECTAR PROBLEMAS NUMÉRICOS" + " " * 20 + "║")
    print("╚" + "═" * 78 + "╝")
    
    print("\n❌ PROBLEMA 1: Learning rate muy alto (gradientes explotan)")
    print("─" * 78)
    W_exploding = np.random.randn(64, 784) * 100  # MUCHO MÁS GRANDE
    print_matrix_summary("W con gradientes explosivos", W_exploding)
    
    stats = matrix_statistics(W_exploding)
    if stats['std'] > 100:
        print("⚠️  ACCIÓN: Reducir learning rate de 0.1 a 0.001")
    
    print("\n❌ PROBLEMA 2: Vanishing gradients (gradientes desaparecen)")
    print("─" * 78)
    W_vanishing = np.random.randn(64, 784) * 1e-7  # MUY PEQUEÑO
    print_matrix_summary("W con vanishing gradient", W_vanishing)
    
    stats = matrix_statistics(W_vanishing)
    if stats['std'] < 1e-6:
        print("⚠️  ACCIÓN: Usar ReLU en lugar de Sigmoid, revisar inicialización")
    
    print("\n❌ PROBLEMA 3: NaN en los datos")
    print("─" * 78)
    X_with_nan = np.random.randn(784, 32)
    X_with_nan[0, 0] = np.nan
    
    print(f"Datos con NaN: {check_for_nan(X_with_nan)}")
    print("⚠️  ACCIÓN: Revisar datos de entrada, normalización inadecuada")
    
    print("\n❌ PROBLEMA 4: Todos los pesos iguales (inicialización mala)")
    print("─" * 78)
    W_uniform = np.ones((64, 784)) * 0.5
    print_matrix_summary("Pesos uniformes (inicialización mala)", W_uniform)
    
    stats = matrix_statistics(W_uniform)
    if stats['std'] < 1e-10:
        print("⚠️  ACCIÓN: Usar inicialización aleatoria (He, Xavier)")


def example_3_forward_pass_debugging():
    """
    EJEMPLO 3: Debugear un forward pass completo
    """
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 18 + "EJEMPLO 3: FORWARD PASS DEBUGGING" + " " * 24 + "║")
    print("╚" + "═" * 78 + "╝")
    
    # Crear componentes
    np.random.seed(42)
    W1 = np.random.randn(64, 784) * np.sqrt(2.0 / 784)
    b1 = np.zeros((64, 1))
    W2 = np.random.randn(10, 64) * np.sqrt(2.0 / 64)
    b2 = np.zeros((10, 1))
    
    X = np.random.randn(784, 8) / 10  # Normalizar
    
    print("\n✓ DATOS DE ENTRADA:")
    print_matrix_summary("X (entrada)", X)
    
    print("\n✓ PESOS INICIALES:")
    print_matrix_summary("W1 (He init)", W1)
    print_matrix_summary("W2 (He init)", W2)
    
    # Forward pass paso a paso
    print("\n✓ CÁLCULO FORWARD PASS:")
    
    print("\n  Paso 1: Capa oculta")
    Z1 = W1 @ X + b1
    print_matrix_summary("Z1 = W1 @ X + b1", Z1)
    
    A1 = np.tanh(Z1)  # Activación
    print_matrix_summary("A1 = tanh(Z1)", A1)
    
    print("\n  Paso 2: Capa salida")
    Z2 = W2 @ A1 + b2
    print_matrix_summary("Z2 = W2 @ A1 + b2", Z2)
    
    # Softmax
    exp_Z2 = np.exp(Z2 - np.max(Z2, axis=0, keepdims=True))  # Estabilidad numérica
    A2 = exp_Z2 / np.sum(exp_Z2, axis=0, keepdims=True)
    print_matrix_summary("A2 = softmax(Z2)", A2)
    
    # Verificaciones
    print("\n✓ VERIFICACIONES:")
    
    # ¿Softmax suma a 1?
    softmax_sums = A2.sum(axis=0)
    print(f"  Softmax suma a 1: {np.allclose(softmax_sums, 1.0)} ✓")
    print(f"    Min sum: {softmax_sums.min():.6f}, Max sum: {softmax_sums.max():.6f}")
    
    # ¿Hay NaN/inf?
    print(f"  Sin NaN: {not check_for_nan(A2)} ✓")
    print(f"  Rango salida: [{A2.min():.6f}, {A2.max():.6f}]")
    
    # ¿Distribución de probabilidades?
    avg_prob = A2.mean()
    print(f"  Probabilidad promedio: {avg_prob:.6f} (debe ser ~0.1 para 10 clases) ✓")


def example_4_gradient_analysis():
    """
    EJEMPLO 4: Analizar gradientes después de backprop
    """
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 21 + "EJEMPLO 4: ANÁLISIS DE GRADIENTES" + " " * 21 + "║")
    print("╚" + "═" * 78 + "╝")
    
    # Simular gradientes de backprop
    np.random.seed(42)
    
    # Gradientes bien comportados
    dW1_good = np.random.randn(64, 784) * 0.01
    dW2_good = np.random.randn(10, 64) * 0.01
    db1_good = np.random.randn(64, 1) * 0.01
    db2_good = np.random.randn(10, 1) * 0.01
    
    # Gradientes problemáticos (learning rate muy alto)
    dW1_bad = np.random.randn(64, 784) * 100
    dW2_bad = np.random.randn(10, 64) * 100
    
    print("\n✓ GRADIENTES NORMALES (learning rate apropiado):")
    print("─" * 78)
    
    gradients_good = {
        'dW1': dW1_good,
        'dW2': dW2_good,
        'db1': db1_good,
        'db2': db2_good,
    }
    
    report = create_summary_report(gradients_good)
    for name, stats in report.items():
        status = "✓ OK" if 1e-6 < stats['std'] < 1e-1 else "⚠️  REVISAR"
        print(f"  {name:8s}: mean={stats['mean']:10.6f}, std={stats['std']:10.6f} {status}")
    
    print("\n❌ GRADIENTES PROBLEMÁTICOS (learning rate ALTO):")
    print("─" * 78)
    
    gradients_bad = {'dW1': dW1_bad, 'dW2': dW2_bad}
    report_bad = create_summary_report(gradients_bad)
    for name, stats in report_bad.items():
        status = "❌ EXPLODING" if stats['std'] > 1 else "✓ OK"
        print(f"  {name:8s}: mean={stats['mean']:10.6f}, std={stats['std']:10.6f} {status}")
    
    print("\n⚠️  RECOMENDACIÓN: Reducir learning rate de 0.1 a 0.001")


def example_5_matrix_comparison():
    """
    EJEMPLO 5: Comparar matrices (útil para gradient checking)
    """
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 20 + "EJEMPLO 5: COMPARACIÓN DE MATRICES" + " " * 22 + "║")
    print("╚" + "═" * 78 + "╝")
    
    # Crear matriz y transpuestadoble transpuesta
    print("\n✓ PRUEBA 1: Doble transpuesta = Original")
    print("─" * 78)
    
    A = np.random.randn(10, 64)
    A_T_T = transpose_matrix(transpose_matrix(A))
    
    compare_matrices(A, A_T_T, 
                    name_a="Original",
                    name_b="Doble Transpuesta")
    
    # Comparar gradientes numéricos vs analíticos
    print("\n✓ PRUEBA 2: Aproximación numérica vs Analítica")
    print("─" * 78)
    
    # Simulamos gradientes (en realidad calcularías ambos)
    grad_analytical = np.random.randn(64, 784) * 0.01
    grad_numerical = grad_analytical + np.random.randn(64, 784) * 1e-6  # Pequeño ruido
    
    compare_matrices(grad_analytical, grad_numerical,
                    name_a="Gradiente Analítico",
                    name_b="Gradiente Numérico (aproximado)",
                    tolerance=1e-5)
    
    print("\n→ Si la diferencia es < 1e-5, el backward pass es correcto ✓")


def main():
    """
    Ejecutar todos los ejemplos
    """
    print("\n" * 2)
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 15 + "EJEMPLOS PRÁCTICOS: matrix_utils.py" + " " * 27 + "║")
    print("║" + " " * 10 + "Debugging de Red Neuronal desde Cero" + " " * 31 + "║")
    print("╚" + "═" * 78 + "╝")
    
    try:
        example_1_validate_architecture()
        example_2_detect_numeric_problems()
        example_3_forward_pass_debugging()
        example_4_gradient_analysis()
        example_5_matrix_comparison()
        
        print("\n")
        print("╔" + "═" * 78 + "╗")
        print("║" + " " * 28 + "✓ TODOS LOS EJEMPLOS COMPLETADOS" + " " * 16 + "║")
        print("╚" + "═" * 78 + "╝")
        print("\n")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
