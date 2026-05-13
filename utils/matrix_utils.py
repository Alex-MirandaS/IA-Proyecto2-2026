"""
Módulo de Utilidades para Matrices
Herramientas de debugging, validación y visualización para redes neuronales

Este módulo proporciona funciones auxiliares diseñadas para ayudar en:
1. Validación de operaciones matriciales
2. Debugging de problemas numéricos (NaN, infinitos, gradientes explosivos)
3. Visualización y resumen de datos matriciales
4. Verificación de consistencia dimensional

Las funciones están diseñadas para ser reutilizables en:
- forward_propagation.py: validar dimensiones de entrada/salida
- backpropagation.py: detectar problemas en cálculo de gradientes
- debug_logger.py: generar reportes detallados
- visualization modules: analizar distribuciones de valores
"""

import numpy as np
from typing import Tuple, Dict, Union, Optional


# ═════════════════════════════════════════════════════════════════════════════
# 1. VALIDACIÓN DE OPERACIONES MATRICIALES
# ═════════════════════════════════════════════════════════════════════════════

def validate_matrix_multiplication(matrix_a: np.ndarray, matrix_b: np.ndarray) -> bool:
    """
    Valida si dos matrices pueden ser multiplicadas.
    
    MATEMÁTICA FUNDAMENTAL:
    ─────────────────────────
    Para multiplicar dos matrices A y B:
        - A debe tener dimensión (m, n)
        - B debe tener dimensión (n, p)
        - El resultado será (m, p)
    
    Las columnas de A DEBEN coincidir con las filas de B.
    Esto es crítico en redes neuronales donde:
        - Forward: Z = W @ X + b
          W: (output_dim, input_dim)
          X: (input_dim, batch_size)
          Resultado: (output_dim, batch_size)
    
    ¿Por qué es importante validar?
    ────────────────────────────────
    - Las redes neuronales están llenas de multiplicaciones matriciales
    - Un error dimensional causa crashes incomprensibles
    - Detectar errores EN TIEMPO DE DESARROLLO > debugear en entrenamiento
    
    Args:
        matrix_a: primer matriz (m, n)
        matrix_b: segunda matriz (p, q)
    
    Returns:
        bool: True si n == p (compatible), False en otro caso
    
    Ejemplo:
        >>> W = np.random.randn(64, 784)  # (output, input)
        >>> X = np.random.randn(784, 32)  # (input, batch)
        >>> validate_matrix_multiplication(W, X)
        True  # 784 == 784 ✓
        
        >>> X_wrong = np.random.randn(100, 32)  # dimensión incorrecta
        >>> validate_matrix_multiplication(W, X_wrong)
        False  # 784 != 100 ✗
    """
    # Usar .ndim para detectar si son arrays (ndim >= 1)
    if not isinstance(matrix_a, np.ndarray) or not isinstance(matrix_b, np.ndarray):
        raise TypeError(f"Ambos argumentos deben ser numpy arrays. "
                       f"Recibido: {type(matrix_a)}, {type(matrix_b)}")
    
    # matrices deben ser al menos 2D (o se pueden tratar como 1D para broadcasting)
    if matrix_a.ndim < 1 or matrix_b.ndim < 1:
        raise ValueError(f"Las matrices deben tener al menos 1 dimensión. "
                        f"Recibido {matrix_a.ndim}D y {matrix_b.ndim}D")
    
    # Obtener dimensión de multiplicación
    # Para 2D: matrix_a.shape[-1] es el número de columnas
    # Para 1D: se castea implícitamente a columna en numpy
    cols_a = matrix_a.shape[-1]
    rows_b = matrix_b.shape[-2] if matrix_b.ndim > 1 else matrix_b.shape[-1]
    
    return cols_a == rows_b


def get_matrix_shape(matrix: np.ndarray) -> Tuple[int, ...]:
    """
    Retorna la forma (shape) de una matriz.
    
    CONCEPTO EDUCATIVO: ¿Por qué shape es fundamental?
    ───────────────────────────────────────────────────
    En redes neuronales, shape determina TODO:
    - La cantidad de parámetros (W: 784×64 = 50,176 pesos)
    - La cantidad de datos procesados por batch
    - Si las operaciones son válidas
    
    Ejemplo de cadena de shapes en forward pass:
        X: (784, 32)           # 784 features, 32 muestras
        W1: (64, 784)          # 64 neuronas, 784 inputs
        Z1 = W1 @ X: (64, 32)  # salida: 64 valores por 32 muestras
        A1: (64, 32)           # después de activación
        W2: (10, 64)           # 10 clases, 64 inputs
        Z2 = W2 @ A1: (10, 32) # probabilities: 10 clases por 32 muestras
    
    Si algo está mal, shape lo revela inmediatamente.
    
    Args:
        matrix: matriz numpy
    
    Returns:
        tuple: forma de la matriz (rows, cols) o más dimensiones
    
    Ejemplo:
        >>> W = np.random.randn(64, 784)
        >>> get_matrix_shape(W)
        (64, 784)
        
        >>> batch = np.random.randn(784, 32, 3)  # 3D
        >>> get_matrix_shape(batch)
        (784, 32, 3)
    """
    if not isinstance(matrix, np.ndarray):
        raise TypeError(f"Se esperaba numpy array, recibido {type(matrix)}")
    
    return matrix.shape


def transpose_matrix(matrix: np.ndarray) -> np.ndarray:
    """
    Retorna la transpuesta de una matriz.
    
    MATEMÁTICA Y APLICACIÓN EN REDES NEURONALES:
    ──────────────────────────────────────────────
    Transpuesta: A^T convierte A[i,j] → A^T[j,i]
    
    Ejemplo visual:
        A = [[1, 2, 3],       A^T = [[1, 4],
             [4, 5, 6]]              [2, 5],
                                     [3, 6]]
    
    ¿POR QUÉ se usa en backpropagation?
    ──────────────────────────────────────
    En backprop, necesitamos propagar error HACIA ATRÁS a través de los pesos:
    
    Forward:  Z2 = W2 @ A1 + b2      Shape: (10, 32)
    Backward: dA1 = W2^T @ dZ2       Shape: (64, 32)
    
    Si NO transponemos:
        - Intentamos multiplicar (10, 64) @ (10, 32) → INCOMPATIBLE
    
    CON transpuesta:
        - Multiplicamos (64, 10)^T @ (10, 32) = (64, 32) ✓ CORRECTO
    
    Otro ejemplo - Cálculo de gradientes:
    Forward:  A1 shape (64, 32)
    dZ1:      shape (64, 32)
    dW1 = dZ1 @ A1^T
        = (64, 32) @ (32, 784) = (64, 784) ✓
    
    SIN transpuesta:
        dW1 = dZ1 @ A1
        = (64, 32) @ (64, 32) = INCOMPATIBLE ✗
    
    Args:
        matrix: matriz a transponer
    
    Returns:
        np.ndarray: matriz transpuesta
    
    Ejemplo:
        >>> W = np.array([[1, 2, 3],
        ...               [4, 5, 6]])
        >>> W.shape
        (2, 3)
        
        >>> W_T = transpose_matrix(W)
        >>> W_T
        array([[1, 4],
               [2, 5],
               [3, 6]])
        >>> W_T.shape
        (3, 2)
    """
    if not isinstance(matrix, np.ndarray):
        raise TypeError(f"Se esperaba numpy array, recibido {type(matrix)}")
    
    return np.transpose(matrix)


# ═════════════════════════════════════════════════════════════════════════════
# 2. IMPRESIÓN Y VISUALIZACIÓN DE MATRICES
# ═════════════════════════════════════════════════════════════════════════════

def print_matrix_summary(name: str, matrix: np.ndarray) -> None:
    """
    Imprime un resumen de una matriz con estadísticas básicas.
    
    USO EN DEBUGGING:
    ─────────────────
    Cuando entrenan modelos, es fácil que ocurran problemas numéricos:
    
    1. EXPLODING GRADIENTS (valores muy grandes)
       Síntoma: max > 1000, valores crecen cada época
       Causa: learning rate muy alto o inicialización pobre
       Solución: reducir learning rate, normalizar datos
    
    2. VANISHING GRADIENTS (valores muy pequeños)
       Síntoma: mean ≈ 0, max ≈ min ≈ 0
       Causa: acumulación de multiplicaciones < 1 en backprop
       Solución: usar activaciones modernas (ReLU), normalizar
    
    3. DEAD NEURONS (activación siempre 0 o 1)
       Síntoma: para activación A: mean exacto 0 o 1
       Causa: ReLU sin usar (z siempre < 0) o pruning accidental
    
    4. DISTRIBUCIÓN ANORMAL
       Síntoma: min ≈ max (todos los valores iguales)
       Causa: pesos mal inicializados o problema en datos
    
    Args:
        name: nombre descriptivo para la matriz (ej: "W_input_hidden")
        matrix: matriz a analizar
    
    Salida:
        Imprime:
        ┌─ W_input_hidden ───────────────┐
        │ Shape:  (64, 784)              │
        │ Min:    -0.0532                │
        │ Max:     0.0741                │
        │ Mean:    0.0003                │
        │ Std:     0.0350                │
        └────────────────────────────────┘
    
    Ejemplo:
        >>> W = np.random.randn(64, 784) * 0.01
        >>> print_matrix_summary("Pesos iniciales", W)
    """
    if not isinstance(matrix, np.ndarray):
        raise TypeError(f"Se esperaba numpy array, recibido {type(matrix)}")
    
    shape = matrix.shape
    min_val = float(np.min(matrix))
    max_val = float(np.max(matrix))
    mean_val = float(np.mean(matrix))
    std_val = float(np.std(matrix))
    
    # Crear línea decorativa
    name_display = f" {name} "
    total_width = 45
    left_dashes = (total_width - len(name_display)) // 2
    right_dashes = total_width - len(name_display) - left_dashes
    
    print("\n" + "┌" + "─" * left_dashes + name_display + "─" * right_dashes + "┐")
    print(f"│ Shape:      {str(shape):<30} │")
    print(f"│ Min:        {min_val:<30.6f} │")
    print(f"│ Max:        {max_val:<30.6f} │")
    print(f"│ Mean:       {mean_val:<30.6f} │")
    print(f"│ Std:        {std_val:<30.6f} │")
    print("└" + "─" * total_width + "┘" + "\n")


def pretty_print_matrix(name: str, matrix: np.ndarray, decimals: int = 4) -> None:
    """
    Imprime una matriz con formato legible y decimales especificados.
    
    USO: Debugging de valores específicos
    ──────────────────────────────────────
    Cuando queremos inspeccionar valores reales (no solo estadísticas).
    
    Casos de uso:
    - Verificar que forward pass produce probabilidades válidas (suma a 1)
    - Inspeccionar gradientes en capas específicas
    - Confirmar que activaciones están en rango esperado
    
    Ejemplo de salida:
        Matriz: W_hidden_output (primeras 5x5)
        [[ 0.0245  0.0123 -0.0456  0.0789 -0.0321]
         [-0.0534  0.0687  0.0124 -0.0432  0.0865]
         [ 0.0123 -0.0789  0.0654  0.0234 -0.0567]
         [-0.0876  0.0345  0.0123 -0.0654  0.0432]
         [ 0.0567 -0.0234  0.0876  0.0321 -0.0789]]
    
    Args:
        name: nombre descriptivo
        matrix: matriz a imprimir (se muestran primeras 10x10 si es grande)
        decimals: número de decimales a mostrar (default: 4)
    
    Ejemplo:
        >>> X = np.array([[0.123456, 0.654321], [0.987654, 0.345678]])
        >>> pretty_print_matrix("Datos de entrada", X, decimals=3)
    """
    if not isinstance(matrix, np.ndarray):
        raise TypeError(f"Se esperaba numpy array, recibido {type(matrix)}")
    
    print(f"\nMatriz: {name} {matrix.shape}")
    print("─" * 60)
    
    # Si la matriz es grande, mostrar solo parte
    if matrix.shape[0] > 10 or (len(matrix.shape) > 1 and matrix.shape[1] > 10):
        display_matrix = matrix[:10, :10] if len(matrix.shape) > 1 else matrix[:10]
        print(f"(Mostrando primeras 10 x 10, total: {matrix.shape})")
    else:
        display_matrix = matrix
    
    # Usar numpy array print con precisión controlada
    with np.printoptions(precision=decimals, suppress=True, linewidth=120):
        print(display_matrix)
    print()


# ═════════════════════════════════════════════════════════════════════════════
# 3. DETECCIÓN DE PROBLEMAS NUMÉRICOS
# ═════════════════════════════════════════════════════════════════════════════

def check_for_nan(matrix: np.ndarray, raise_error: bool = False) -> bool:
    """
    Detecta valores NaN (Not a Number) o infinitos en una matriz.
    
    ¿CUÁNDO OCURREN NaN E INFINITOS?
    ────────────────────────────────
    
    1. NaN (Not a Number):
       - 0 / 0 = NaN
       - log(0) = -inf
       - sqrt de número negativo = NaN
       - inf - inf = NaN
       
       En redes neuronales:
       - Softmax mal calculado (números muy grandes)
       - Cross-entropy con probabilidades 0 (log(0))
       - Gradientes explosivos causando overflow
    
    2. Infinito (+inf o -inf):
       - Overflow en exponencial: exp(1000) = inf
       - División por 0: 1/0 = inf
       - Valor demasiado grande para float64
       
       En redes neuronales:
       - Valores Z muy grandes en softmax
       - Learning rate demasiado alto causando divergencia
    
    Remedio inmediato:
    - Parar el entrenamiento
    - Revisar: learning rate, inicialización, datos de entrada
    - Aplicar: normalización, clipping de valores
    
    Args:
        matrix: matriz a verificar
        raise_error: si True, lanza excepción si detecta NaN/inf
    
    Returns:
        bool: True si hay NaN o infinitos, False si está bien
    
    Ejemplo:
        >>> W = np.random.randn(64, 784)
        >>> check_for_nan(W)
        False  # OK
        
        >>> W_bad = np.array([1.0, np.nan, np.inf])
        >>> check_for_nan(W_bad)
        True  # Detecta problema
        
        >>> check_for_nan(W_bad, raise_error=True)
        ValueError: NaN or infinite values detected!
    """
    if not isinstance(matrix, np.ndarray):
        raise TypeError(f"Se esperaba numpy array, recibido {type(matrix)}")
    
    has_nan = np.isnan(matrix).any()
    has_inf = np.isinf(matrix).any()
    has_problem = has_nan or has_inf
    
    if has_problem and raise_error:
        nan_count = np.isnan(matrix).sum()
        inf_count = np.isinf(matrix).sum()
        raise ValueError(
            f"¡Valores NaN o infinitos detectados!\n"
            f"  NaN count: {nan_count}/{matrix.size}\n"
            f"  Inf count: {inf_count}/{matrix.size}\n"
            f"  Shape: {matrix.shape}\n"
            f"  Recomendación: revisar learning rate, inicialización o datos"
        )
    
    return has_problem


# ═════════════════════════════════════════════════════════════════════════════
# 4. ESTADÍSTICAS MATRICIALES
# ═════════════════════════════════════════════════════════════════════════════

def matrix_statistics(matrix: np.ndarray) -> Dict[str, float]:
    """
    Calcula estadísticas detalladas de una matriz.
    
    INTERPRETACIÓN EN CONTEXTO DE REDES NEURONALES:
    ───────────────────────────────────────────────
    
    1. MIN y MAX:
       - Rango de valores. Si |max - min| ≈ 0, todos valores iguales (problemático)
       - Detecta exploding gradients (max >> 1) o vanishing (max ≈ 0)
    
    2. MEAN (promedio):
       - Ideal cercano a 0 para pesos (simetría)
       - Si mean ≈ max o mean ≈ min, distribución está sesgada
    
    3. MEDIAN (mediana):
       - Menos sensible a outliers que mean
       - Si median ≈ mean, distribución es aproximadamente normal
       - Si median != mean mucho, hay valores extremos (outliers)
    
    4. STD (desviación estándar):
       - Qué tan dispersos están los valores
       - Pesos iniciales: std ~ sqrt(2/n) para He init
       - Si std = 0, todos los valores son idénticos (problema!)
    
    5. VARIANCE (varianza):
       - std^2. Cantidad de dispersión en datos
       - Crítica en normalización de capas
    
    6. PERCENTILES (25, 50, 75):
       - Identifica outliers
       - Si p75 >> mean, hay valores grandes haciando media incorrecta
    
    Ejemplo de interpretación:
    
    Pesos bien inicializados (He init):
    {
        'min': -0.045,
        'max': 0.048,
        'mean': 0.0003,      # ← cercano a 0 ✓
        'std': 0.0350,       # ← razonable para He ✓
        'median': -0.0001,   # ← cercano a mean ✓
        'var': 0.00123,
        'p25': -0.0245,      # ← simétrico
        'p50': -0.0001,
        'p75': 0.0251
    }
    
    Pesos con problema (learning rate alto):
    {
        'min': -1500.3,
        'max': 2345.7,       # ← EXPLOTAN
        'mean': 234.5,       # ← muy alto
        'std': 867.3,        # ← muy disperso
        'median': 45.2,      # ← diferente del mean
        'var': 751791.0,
        'p25': -234.1,
        'p50': 45.2,
        'p75': 567.8
    }
    → ACCIÓN: reducir learning rate, revisar datos
    
    Args:
        matrix: matriz a analizar
    
    Returns:
        dict: diccionario con claves:
            - 'min', 'max', 'mean', 'std', 'var'
            - 'median', 'p25', 'p50', 'p75' (percentiles)
    
    Ejemplo:
        >>> W = np.random.randn(64, 784) * 0.01
        >>> stats = matrix_statistics(W)
        >>> stats['mean']
        0.00032
        >>> stats['std']
        0.00987
    """
    if not isinstance(matrix, np.ndarray):
        raise TypeError(f"Se esperaba numpy array, recibido {type(matrix)}")
    
    # Convertir a que numpy sienta el tipo correcto
    matrix_flat = matrix.flatten()
    
    stats = {
        'min': float(np.min(matrix_flat)),
        'max': float(np.max(matrix_flat)),
        'mean': float(np.mean(matrix_flat)),
        'std': float(np.std(matrix_flat)),
        'var': float(np.var(matrix_flat)),
        'median': float(np.median(matrix_flat)),
        'p25': float(np.percentile(matrix_flat, 25)),
        'p50': float(np.percentile(matrix_flat, 50)),
        'p75': float(np.percentile(matrix_flat, 75)),
    }
    
    return stats


# ═════════════════════════════════════════════════════════════════════════════
# 5. FUNCIONES AUXILIARES ADICIONALES
# ═════════════════════════════════════════════════════════════════════════════

def create_summary_report(matrices_dict: Dict[str, np.ndarray]) -> Dict[str, Dict]:
    """
    Crea un reporte resumido de múltiples matrices (útil para debug en batch).
    
    ÚTIL EN: debug_logger.py, para generar reportes de época
    
    Args:
        matrices_dict: diccionario {nombre: matriz}
    
    Returns:
        dict: diccionario de reportes por matriz
    
    Ejemplo:
        >>> matrices = {
        ...     'W_input_hidden': np.random.randn(64, 784),
        ...     'b_hidden': np.random.randn(64, 1),
        ...     'dW_input_hidden': np.random.randn(64, 784) * 0.001
        ... }
        >>> report = create_summary_report(matrices)
        >>> report['W_input_hidden']['mean']
        0.00045
    """
    report = {}
    
    for name, matrix in matrices_dict.items():
        if isinstance(matrix, np.ndarray):
            report[name] = {
                'shape': matrix.shape,
                'has_nan': check_for_nan(matrix),
                **matrix_statistics(matrix)
            }
    
    return report


def compare_matrices(matrix_a: np.ndarray, matrix_b: np.ndarray, 
                     name_a: str = "A", name_b: str = "B",
                     tolerance: float = 1e-6) -> None:
    """
    Compara dos matrices y reporta diferencias.
    
    ÚTIL EN: Verificar si forward y backward pasan correctamente
    ─────────────────────────────────────────────────────────────
    
    Casos de uso:
    1. Comparar gradientes numéricos vs analíticos (gradient checking)
    2. Verificar que transpuesta es inversa de transpuesta
    3. Revisar si cache tiene valores correctos
    
    Args:
        matrix_a: primera matriz
        matrix_b: segunda matriz
        name_a: nombre de matrix_a
        name_b: nombre de matrix_b
        tolerance: umbral de diferencia permitida
    
    Ejemplo:
        >>> X = np.random.randn(10, 5)
        >>> X_T_T = transpose_matrix(transpose_matrix(X))
        >>> compare_matrices(X, X_T_T, name_a="Original", name_b="DobleTranspuesta")
        # Debe mostrar diferencias muy pequeñas (< 1e-10)
    """
    if not isinstance(matrix_a, np.ndarray) or not isinstance(matrix_b, np.ndarray):
        raise TypeError("Ambos argumentos deben ser numpy arrays")
    
    if matrix_a.shape != matrix_b.shape:
        print(f"\n⚠️  SHAPES NO COINCIDEN:")
        print(f"  {name_a}: {matrix_a.shape}")
        print(f"  {name_b}: {matrix_b.shape}")
        return
    
    difference = np.abs(matrix_a - matrix_b)
    max_diff = float(np.max(difference))
    mean_diff = float(np.mean(difference))
    
    print(f"\n📊 COMPARACIÓN: {name_a} vs {name_b}")
    print(f"   Shape: {matrix_a.shape}")
    print(f"   Max diferencia: {max_diff:.2e}")
    print(f"   Mean diferencia: {mean_diff:.2e}")
    print(f"   Tolerance: {tolerance:.2e}")
    
    if max_diff < tolerance:
        print(f"   ✓ MATRICES SON IGUALES (dentro de tolerancia)")
    else:
        print(f"   ✗ MATRICES DIFIEREN (diferencia significativa)")


# ═════════════════════════════════════════════════════════════════════════════
# EJEMPLOS DE USO
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Ejemplos de uso del módulo matrix_utils
    """
    
    print("=" * 70)
    print("EJEMPLOS DE USO: matrix_utils.py")
    print("=" * 70)
    
    # 1. Validación de multiplicación
    print("\n1. VALIDACIÓN DE MULTIPLICACIÓN MATRICIAL")
    print("─" * 70)
    
    W = np.random.randn(64, 784)    # Pesos: 64 neuronas, 784 inputs
    X = np.random.randn(784, 32)    # Datos: 784 features, 32 muestras
    
    print(f"W shape: {W.shape}, X shape: {X.shape}")
    print(f"¿Se pueden multiplicar W @ X? {validate_matrix_multiplication(W, X)}")
    
    X_wrong = np.random.randn(100, 32)
    print(f"\nW shape: {W.shape}, X_wrong shape: {X_wrong.shape}")
    print(f"¿Se pueden multiplicar W @ X_wrong? {validate_matrix_multiplication(W, X_wrong)}")
    
    # 2. Get matrix shape
    print("\n2. OBTENER DIMENSIONES")
    print("─" * 70)
    shape = get_matrix_shape(W)
    print(f"Shape de W: {shape}")
    
    # 3. Transpuesta
    print("\n3. TRANSPUESTA DE MATRIZ")
    print("─" * 70)
    W_T = transpose_matrix(W)
    print(f"W shape: {W.shape} → W_T shape: {W_T.shape}")
    print(f"Verificación (W_T)_T == W: {np.allclose(transpose_matrix(W_T), W)}")
    
    # 4. Print matrix summary
    print("\n4. RESUMEN DE MATRIZ")
    print("─" * 70)
    print_matrix_summary("W_input_hidden (inicialización He)", W * np.sqrt(2.0 / 784))
    
    # 5. Pretty print
    print("\n5. IMPRESIÓN FORMATEADA")
    print("─" * 70)
    W_small = np.random.randn(5, 8) * 0.01
    pretty_print_matrix("Matriz pequeña (5x8)", W_small, decimals=4)
    
    # 6. Detectar NaN
    print("\n6. DETECCIÓN DE NaN E INFINITOS")
    print("─" * 70)
    W_ok = np.random.randn(10, 10)
    print(f"Matriz normal ¿tiene NaN? {check_for_nan(W_ok)}")
    
    W_bad = W_ok.copy()
    W_bad[0, 0] = np.nan
    print(f"Matriz con NaN ¿tiene NaN? {check_for_nan(W_bad)}")
    
    # 7. Estadísticas matriciales
    print("\n7. ESTADÍSTICAS MATRICIALES")
    print("─" * 70)
    stats = matrix_statistics(W * 0.01)
    print("Estadísticas de W * 0.01:")
    for key, value in stats.items():
        print(f"  {key:10s}: {value:12.6f}")
    
    # 8. Reporte múltiple
    print("\n8. REPORTE DE MÚLTIPLES MATRICES")
    print("─" * 70)
    matrices = {
        'W1': np.random.randn(64, 784) * np.sqrt(2.0/784),
        'b1': np.random.randn(64, 1) * 0.01,
        'W2': np.random.randn(10, 64) * np.sqrt(2.0/64),
        'b2': np.random.randn(10, 1) * 0.01,
    }
    
    report = create_summary_report(matrices)
    for name, stats in report.items():
        print(f"\n{name}:")
        print(f"  Shape: {stats['shape']}, Has NaN: {stats['has_nan']}")
        print(f"  Mean: {stats['mean']:.6f}, Std: {stats['std']:.6f}")
    
    # 9. Comparación de matrices
    print("\n9. COMPARACIÓN DE MATRICES")
    print("─" * 70)
    X_test = np.random.randn(10, 5)
    X_T_T = transpose_matrix(transpose_matrix(X_test))
    compare_matrices(X_test, X_T_T, name_a="Original", name_b="DobleTranspuesta")
    
    print("\n" + "=" * 70)
    print("✓ Ejemplos completados")
    print("=" * 70)
