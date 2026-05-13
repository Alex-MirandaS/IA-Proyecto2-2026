# 📊 Matrix Utilities Module (`matrix_utils.py`)

## Overview

`matrix_utils.py` is an **educational utility module** for debugging, validating, and analyzing matrices in a neural network built entirely from NumPy. It provides essential helper functions for detecting numerical problems, validating architectural dimensions, and generating debug reports.

---

## 🎯 Purpose

When building neural networks from scratch, you often encounter silent failures:
- **Exploding gradients** (values grow beyond control)
- **Vanishing gradients** (values become too small)
- **NaN propagation** (calculations produce invalid numbers)
- **Shape mismatches** (silently broadcast to wrong dimensions)
- **Dead neurons** (activations stuck at 0 or 1)

This module helps you **catch these problems early** in development.

---

## 📦 Functions Reference

### 1. **Validation Functions**

#### `validate_matrix_multiplication(matrix_a, matrix_b) → bool`
Checks if two matrices can be multiplied together.

```python
from utils.matrix_utils import validate_matrix_multiplication

W = np.random.randn(64, 784)   # (output_dim, input_dim)
X = np.random.randn(784, 32)   # (input_dim, batch_size)

if not validate_matrix_multiplication(W, X):
    raise ValueError("Cannot multiply these matrices!")

# Result: True ✓ (784 columns == 784 rows)
```

**When to use:**
- Validating forward pass dimensions
- Checking backpropagation matrix operations
- Debugging "shape mismatch" errors

---

#### `get_matrix_shape(matrix) → Tuple`
Returns the shape of a matrix.

```python
from utils.matrix_utils import get_matrix_shape

W = np.random.randn(64, 784)
shape = get_matrix_shape(W)
# Returns: (64, 784)

print(f"Weights: {shape[0]} output neurons, {shape[1]} input features")
```

---

#### `transpose_matrix(matrix) → np.ndarray`
Returns the transpose of a matrix (rows ↔ columns).

**Why transpose matters in backpropagation:**
```
Forward:  Z2 = W2 @ A1 + b2
Backward: dA1 = W2.T @ dZ2  ← MUST use transpose!

Without transpose:
  dA1 = W2 @ dZ2  → (10, 64) @ (10, m) = INCOMPATIBLE ✗

With transpose:
  dA1 = W2.T @ dZ2  → (64, 10) @ (10, m) = (64, m) ✓
```

```python
from utils.matrix_utils import transpose_matrix

W = np.array([[1, 2, 3], [4, 5, 6]])
print(W.shape)        # (2, 3)

W_T = transpose_matrix(W)
print(W_T.shape)      # (3, 2)
```

---

### 2. **Visualization Functions**

#### `print_matrix_summary(name, matrix) → None`
Prints a formatted summary of a matrix with key statistics.

```python
from utils.matrix_utils import print_matrix_summary

W = np.random.randn(64, 784) * 0.01

print_matrix_summary("W_input_hidden", W)
```

**Output:**
```
┌──── W_input_hidden ─────────┐
│ Shape:      (64, 784)       │
│ Min:        -0.053245       │
│ Max:        0.074123        │
│ Mean:       0.000312        │
│ Std:        0.009876        │
└─────────────────────────────┘
```

**What to look for:**
- ✓ Min/Max close to each other (mean 0 for weights)
- ✓ Std within reasonable range (not 0, not > 1)
- ❌ Std ≈ 0 → all weights identical (initialization problem)
- ❌ Max >> 100 → exploding gradients

---

#### `pretty_print_matrix(name, matrix, decimals=4) → None`
Prints the actual matrix values with controlled decimal precision.

```python
from utils.matrix_utils import pretty_print_matrix

X = np.random.randn(5, 8) * 0.01
pretty_print_matrix("Input Batch", X, decimals=4)
```

**Use cases:**
- Inspecting actual values (not just stats)
- Verifying softmax probabilities sum to 1
- Checking specific weight values

---

### 3. **Problem Detection Functions**

#### `check_for_nan(matrix, raise_error=False) → bool`
Detects NaN (Not a Number) or infinite values.

```python
from utils.matrix_utils import check_for_nan

A_output = softmax(Z)

if check_for_nan(A_output, raise_error=True):
    # Raises ValueError with detailed info
    pass
```

**Common causes in neural networks:**
- `log(0)` in cross-entropy loss
- `exp(1000)` in softmax (overflow)
- `0/0` from numerical instability
- Learning rate too high (divergence)

**Solution:**
- Normalize inputs
- Clip values before log
- Use numerically stable softmax (subtract max)
- Reduce learning rate

---

#### `matrix_statistics(matrix) → Dict[str, float]`
Calculates comprehensive statistics of a matrix.

```python
from utils.matrix_utils import matrix_statistics

W = np.random.randn(64, 784) * 0.01

stats = matrix_statistics(W)

print(f"Mean: {stats['mean']}")
print(f"Std: {stats['std']}")
print(f"Min: {stats['min']}")
print(f"Max: {stats['max']}")
print(f"Median: {stats['median']}")
print(f"Variance: {stats['var']}")
print(f"P25/P75: {stats['p25']} / {stats['p75']}")
```

**Returned keys:**
- `min`, `max`: range of values
- `mean`: average value
- `std`: standard deviation (spread)
- `var`: variance (std²)
- `median`: middle value (robust to outliers)
- `p25`, `p50`, `p75`: percentiles

**Interpretation:**
```
WELL-INITIALIZED WEIGHTS (He):
  mean: ±0.0001  ✓ (close to 0)
  std:  0.05     ✓ (reasonable)
  median ≈ mean  ✓ (symmetric)

EXPLODING GRADIENTS:
  mean: 100+     ❌ (too large)
  std:  1000+    ❌ (too dispersed)

VANISHING GRADIENTS:
  std:  1e-10    ❌ (too small)
```

---

### 4. **Reporting Functions**

#### `create_summary_report(matrices_dict) → Dict`
Creates statistical reports for multiple matrices at once.

```python
from utils.matrix_utils import create_summary_report

matrices = {
    'W1': network.W_input_hidden,
    'W2': network.W_hidden_output,
    'dW1': gradients['dW_input_hidden'],
    'dW2': gradients['dW_hidden_output'],
}

report = create_summary_report(matrices)

for name, stats in report.items():
    print(f"{name}: mean={stats['mean']:.6f}, std={stats['std']:.6f}")
```

**Use in debug_logger:**
```python
# Save debug snapshot at each epoch
report = create_summary_report({
    'W': network.W_input_hidden,
    'dW': gradients['dW_input_hidden'],
})

# Export to JSON for analysis
import json
with open(f'logs/epoch_{epoch}.json', 'w') as f:
    json.dump({k: {s: float(v) for s, v in stats.items()} 
               for k, stats in report.items()}, f)
```

---

#### `compare_matrices(matrix_a, matrix_b, name_a, name_b, tolerance=1e-6) → None`
Compares two matrices and reports differences.

```python
from utils.matrix_utils import compare_matrices

# Gradient checking: analytical vs numerical gradients
compare_matrices(
    grad_analytical, 
    grad_numerical,
    name_a="Analytical Gradient",
    name_b="Numerical Gradient",
    tolerance=1e-5
)
```

**Output:**
```
📊 COMPARACIÓN: Analytical vs Numerical
   Shape: (64, 784)
   Max diferencia: 4.37e-06
   Mean diferencia: 7.96e-07
   Tolerance: 1.00e-05
   ✓ MATRICES SON IGUALES (dentro de tolerancia)
```

---

## 🔗 Integration Examples

### Forward Pass Debugging

```python
from utils.matrix_utils import validate_matrix_multiplication, check_for_nan

class ForwardPropagation:
    @staticmethod
    def full_forward_pass(X, W1, b1, W2, b2):
        # Validate dimensions
        assert validate_matrix_multiplication(W1, X), "W1 @ X incompatible!"
        
        # Forward pass
        Z1 = W1 @ X + b1
        A1 = sigmoid(Z1)
        
        # Check for problems
        if check_for_nan(A1):
            raise ValueError("NaN in hidden layer!")
        
        Z2 = W2 @ A1 + b2
        A2 = softmax(Z2)
        
        return A2, {'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2}
```

---

### Debug Logger Enhancement

```python
from utils.matrix_utils import create_summary_report, print_matrix_summary

class DebugLogger:
    def save_weights_snapshot(self, epoch, network):
        matrices = {
            'W_input_hidden': network.W_input_hidden,
            'W_hidden_output': network.W_hidden_output,
        }
        
        report = create_summary_report(matrices)
        
        # Log to file
        with open(f'logs/epoch_{epoch}.txt', 'w') as f:
            for name, stats in report.items():
                f.write(f"{name}:\n")
                f.write(f"  Mean: {stats['mean']:.6f}\n")
                f.write(f"  Std: {stats['std']:.6f}\n")
                f.write(f"  Has NaN: {stats['has_nan']}\n\n")
```

---

### Training Loop with Checks

```python
from utils.matrix_utils import check_for_nan, matrix_statistics

def train(network, X_train, Y_train, epochs=10, debug=False):
    for epoch in range(epochs):
        # Forward pass
        A_output, cache = network.forward_pass(X_batch)
        
        # Debug mode: check for problems
        if debug:
            if check_for_nan(A_output):
                print(f"Epoch {epoch}: NaN detected! Stopping.")
                break
            
            # Check gradient health
            stats = matrix_statistics(network.W_input_hidden)
            if stats['std'] < 1e-8:
                print(f"Epoch {epoch}: Vanishing gradients!")
            if stats['std'] > 100:
                print(f"Epoch {epoch}: Exploding gradients!")
        
        # Backward pass
        gradients = network.backward_pass(cache, Y_batch)
        
        # Update weights
        network.update_weights(gradients)
```

---

## 🎓 Educational Comments

Each function includes detailed docstrings explaining:

1. **Mathematical foundation** - Why the operation matters
2. **Neural network context** - Where it's used
3. **Common problems** - What can go wrong
4. **Debugging tips** - How to interpret results

Example from `transpose_matrix()`:
```
¿POR QUÉ se usa en backpropagation?
──────────────────────────────────────
En backprop, necesitamos propagar error HACIA ATRÁS a través de los pesos:

Forward:  Z2 = W2 @ A1 + b2      Shape: (10, 32)
Backward: dA1 = W2^T @ dZ2       Shape: (64, 32)

Si NO transponemos:
    - Intentamos multiplicar (10, 64) @ (10, 32) → INCOMPATIBLE

CON transpuesta:
    - Multiplicamos (64, 10)^T @ (10, 32) = (64, 32) ✓ CORRECTO
```

---

## 📋 Quick Reference

| Function | Purpose | Input | Output |
|----------|---------|-------|--------|
| `validate_matrix_multiplication` | Check if A @ B is valid | 2 matrices | bool |
| `get_matrix_shape` | Get matrix dimensions | 1 matrix | tuple |
| `transpose_matrix` | Flip rows/columns | 1 matrix | matrix |
| `print_matrix_summary` | Display statistics | 1 matrix | None (prints) |
| `pretty_print_matrix` | Display values | 1 matrix | None (prints) |
| `check_for_nan` | Detect NaN/inf | 1 matrix | bool |
| `matrix_statistics` | Calculate stats | 1 matrix | dict |
| `create_summary_report` | Multi-matrix stats | dict of matrices | dict of dicts |
| `compare_matrices` | Compare two matrices | 2 matrices | None (prints) |

---

## ⚙️ Usage Scenarios

### Scenario 1: Initial Configuration
```python
# Validate weights are initialized correctly
print_matrix_summary("W_initial", network.W_input_hidden)
assert not check_for_nan(network.W_input_hidden)
```

### Scenario 2: Forward Pass Debugging
```python
# Check that forward pass produces valid outputs
A_output, cache = network.forward_pass(X_batch)
assert validate_matrix_multiplication(W2, cache['A1'])
assert not check_for_nan(A_output)
assert np.allclose(A_output.sum(axis=0), 1.0)  # Softmax check
```

### Scenario 3: Gradient Analysis
```python
# Monitor gradient health during training
stats = matrix_statistics(gradients['dW'])
if stats['std'] > 1.0:
    print("WARNING: Exploding gradients!")
elif stats['std'] < 1e-8:
    print("WARNING: Vanishing gradients!")
```

### Scenario 4: Debugging Bugs
```python
# When something goes wrong, gather evidence
report = create_summary_report({
    'X': X_batch,
    'Z1': Z1,
    'A1': A1,
    'Z2': Z2,
    'A2': A2,
})

# Export for analysis
import json
with open('debug_snapshot.json', 'w') as f:
    json.dump(report, f, default=str)
```

---

## 🚀 Running Practical Examples

```bash
cd /home/mordo/Documents/U/9no\ Semestre/IA/Proyectos/Proyecto\ 2

# Run all examples
python3 utils/example_matrix_utils_usage.py
```

**Examples included:**
1. ✓ Validate neural network architecture
2. ✓ Detect common numerical problems
3. ✓ Debug forward pass
4. ✓ Analyze gradients
5. ✓ Compare matrices (gradient checking)

---

## 📊 Output Examples

### Healthy Weights
```
Shape:      (64, 784)
Min:        -0.053
Max:         0.074
Mean:        0.0003
Std:         0.0350

✓ Status: Normal
```

### Exploding Gradients
```
Shape:      (64, 784)
Min:        -424.5
Max:         446.5
Mean:      -0.1118
Std:        100.25

❌ Action: Reduce learning rate
```

### Vanishing Gradients
```
Shape:      (64, 784)
Min:         0.0000
Max:         0.0000
Mean:        0.0000
Std:         0.0000

❌ Action: Use ReLU, check initialization
```

---

## 🔍 Troubleshooting

| Problem | Solution |
|---------|----------|
| `validate_matrix_multiplication` returns False | Check dimension mismatch in your forward/backward pass |
| `check_for_nan` returns True | Normalize inputs, check learning rate, review loss calculation |
| Very large std (> 1) | Reduce learning rate, check data normalization |
| Very small std (< 1e-6) | Use ReLU, check He initialization, inspect layer outputs |
| mean ≠ median significantly | Data has outliers, check for numerical instability |

---

## 📚 Related Modules

- **forward.py** - Uses `validate_matrix_multiplication`, `check_for_nan`
- **backpropagation.py** - Uses `transpose_matrix`, `matrix_statistics`
- **debug_logger.py** - Uses `print_matrix_summary`, `create_summary_report`
- **network.py** - Uses all functions for training monitoring
- **visualization/** - Uses `matrix_statistics` for plotting

---

## ✨ Key Features

✅ **NumPy only** - No external ML libraries  
✅ **Educational comments** - Explains mathematical concepts  
✅ **Type hints** - Clear function signatures  
✅ **Self-contained examples** - Run directly with `if __name__ == "__main__"`  
✅ **Reusable** - Works across all neural network modules  
✅ **Zero performance overhead** - Only runs in debug mode  

---

## 📝 License & Attribution

Created for the educational project: Neural Network from Scratch (NumPy Only)

Part of a comprehensive implementation teaching neural networks fundamentals.

