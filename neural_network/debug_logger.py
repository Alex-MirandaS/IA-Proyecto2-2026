"""
Debug logger for the educational neural network project.

This module focuses on human-readable logging, educational debugging, and
manual-verification support during training. Neural networks are hard to debug
because many errors are numerical rather than explicit exceptions: shapes may
silently broadcast, gradients may explode or vanish, and a small math mistake
can degrade performance without crashing.

Logs help validate manual calculations because they expose intermediate values
such as activations, gradients, and weight statistics in a reproducible format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
from datetime import datetime

import numpy as np

from utils.file_utils import append_log, ensure_directory_exists, save_matrix_to_txt, save_report
from utils.matrix_utils import (
    create_summary_report,
    compare_matrices,
    check_for_nan,
    matrix_statistics,
    print_matrix_summary,
)


class DebugLogger:
    """
    Educational logger for training, forward pass, and backpropagation.

    The logger stores high-level logs in memory and can also export detailed
    reports to disk. It is intentionally verbose and transparent so students
    can compare values against manual calculations.
    """

    def __init__(self, verbose: bool = True, log_dir: str = "logs", export_dir: str = "exports") -> None:
        self.verbose = bool(verbose)
        self.log_dir = Path(log_dir)
        self.export_dir = Path(export_dir)
        ensure_directory_exists(str(self.log_dir))
        ensure_directory_exists(str(self.export_dir))

        self.logs = []
        self.timestamps = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _timestamp(self) -> datetime:
        return datetime.now()

    def _store_log(self, entry: Dict[str, Any]) -> None:
        timestamp = self._timestamp()
        entry = dict(entry)
        entry["timestamp"] = timestamp
        self.logs.append(entry)
        self.timestamps.append(timestamp)

    def _maybe_print(self, text: str) -> None:
        if self.verbose:
            print(text)

    def _format_matrix_stats(self, name: str, matrix: np.ndarray) -> str:
        stats = matrix_statistics(matrix)
        return (
            f"{name}: shape={matrix.shape}, min={stats['min']:.6f}, max={stats['max']:.6f}, "
            f"mean={stats['mean']:.6f}, std={stats['std']:.6f}"
        )

    # ------------------------------------------------------------------
    # New required methods
    # ------------------------------------------------------------------
    def log_forward_pass(
        self,
        epoch: int,
        X: np.ndarray,
        z_hidden: np.ndarray,
        a_hidden: np.ndarray,
        z_output: np.ndarray,
        a_output: np.ndarray,
        sample_index: int = 0,
    ) -> Dict[str, Any]:
        """
        Log the main forward-pass tensors.

        Educational value:
        - Verifies the chain X -> z_hidden -> a_hidden -> z_output -> a_output.
        - Makes it possible to compare one sample manually against expected math.
        - Helps detect issues like incorrect matrix multiplication or softmax bugs.
        """
        idx = max(0, min(sample_index, X.shape[1] - 1)) if X.ndim == 2 and X.shape[1] else 0

        payload = {
            "type": "forward_pass",
            "epoch": int(epoch),
            "sample_index": int(idx),
            "X_shape": tuple(X.shape),
            "z_hidden_shape": tuple(z_hidden.shape),
            "a_hidden_shape": tuple(a_hidden.shape),
            "z_output_shape": tuple(z_output.shape),
            "a_output_shape": tuple(a_output.shape),
            "a_output_sum_sample": float(np.sum(a_output[:, idx])) if a_output.ndim == 2 else None,
            "a_output_confidence_sample": float(np.max(a_output[:, idx])) if a_output.ndim == 2 else None,
            "has_nan": bool(
                check_for_nan(X) or check_for_nan(z_hidden) or check_for_nan(a_hidden) or check_for_nan(z_output) or check_for_nan(a_output)
            ),
        }

        self._store_log(payload)

        lines = [
            f"\n=== Forward Pass Debug | Epoch {epoch} ===",
            f"Input shape: {X.shape}",
            f"Hidden pre-activation shape: {z_hidden.shape}",
            f"Hidden activation shape: {a_hidden.shape}",
            f"Output pre-activation shape: {z_output.shape}",
            f"Output activation shape: {a_output.shape}",
        ]

        if a_output.ndim == 2 and a_output.shape[1] > idx:
            lines.append(f"Softmax sum for sample {idx}: {np.sum(a_output[:, idx]):.8f} (expected ≈ 1.0)")
            lines.append(f"Sample {idx} confidence: {np.max(a_output[:, idx]):.8f}")

        self._maybe_print("\n".join(lines))
        return payload

    def log_backpropagation(
        self,
        epoch: int,
        X: np.ndarray,
        A_hidden: np.ndarray,
        dZ1: np.ndarray,
        dZ2: np.ndarray,
        dW1: np.ndarray,
        db1: np.ndarray,
        dW2: np.ndarray,
        db2: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Log gradients and backpropagation statistics.

        Educational value:
        - Checks whether the chain rule is producing reasonable gradients.
        - Large or tiny values can indicate exploding or vanishing gradients.
        - Shows whether gradient shapes match the parameter shapes.
        """
        payload = {
            "type": "backpropagation",
            "epoch": int(epoch),
            "X_shape": tuple(X.shape),
            "A_hidden_shape": tuple(A_hidden.shape),
            "dZ1_shape": tuple(dZ1.shape),
            "dZ2_shape": tuple(dZ2.shape),
            "dW1_shape": tuple(dW1.shape),
            "db1_shape": tuple(db1.shape),
            "dW2_shape": tuple(dW2.shape),
            "db2_shape": tuple(db2.shape),
            "dW1_mean_abs": float(np.mean(np.abs(dW1))),
            "dW2_mean_abs": float(np.mean(np.abs(dW2))),
            "db1_mean_abs": float(np.mean(np.abs(db1))),
            "db2_mean_abs": float(np.mean(np.abs(db2))),
            "has_nan": bool(
                check_for_nan(dZ1) or check_for_nan(dZ2) or check_for_nan(dW1) or check_for_nan(db1) or check_for_nan(dW2) or check_for_nan(db2)
            ),
        }

        self._store_log(payload)

        lines = [
            f"\n=== Backpropagation Debug | Epoch {epoch} ===",
            f"X shape: {X.shape}",
            f"A_hidden shape: {A_hidden.shape}",
            f"dZ1 shape: {dZ1.shape}, dZ2 shape: {dZ2.shape}",
            f"dW1 shape: {dW1.shape}, db1 shape: {db1.shape}",
            f"dW2 shape: {dW2.shape}, db2 shape: {db2.shape}",
            f"|dW1| mean: {np.mean(np.abs(dW1)):.6e}",
            f"|dW2| mean: {np.mean(np.abs(dW2)):.6e}",
        ]
        self._maybe_print("\n".join(lines))
        return payload

    def log_weight_updates(
        self,
        epoch: int,
        W1_before: np.ndarray,
        W1_after: np.ndarray,
        W2_before: np.ndarray,
        W2_after: np.ndarray,
        b1_before: np.ndarray,
        b1_after: np.ndarray,
        b2_before: np.ndarray,
        b2_after: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Log weight update magnitudes after gradient descent.

        Educational value:
        - Helps validate that update steps are moving parameters in a sensible way.
        - Reveals whether updates are too large, too small, or inconsistent.
        - Supports manual verification of W_new = W_old - lr * dW.
        """
        payload = {
            "type": "weight_updates",
            "epoch": int(epoch),
            "W1_delta_mean_abs": float(np.mean(np.abs(W1_after - W1_before))),
            "W2_delta_mean_abs": float(np.mean(np.abs(W2_after - W2_before))),
            "b1_delta_mean_abs": float(np.mean(np.abs(b1_after - b1_before))),
            "b2_delta_mean_abs": float(np.mean(np.abs(b2_after - b2_before))),
            "W1_stats": matrix_statistics(W1_after),
            "W2_stats": matrix_statistics(W2_after),
            "has_nan": bool(check_for_nan(W1_after) or check_for_nan(W2_after) or check_for_nan(b1_after) or check_for_nan(b2_after)),
        }

        self._store_log(payload)

        lines = [
            f"\n=== Weight Update Debug | Epoch {epoch} ===",
            f"Mean |ΔW1|: {payload['W1_delta_mean_abs']:.6e}",
            f"Mean |ΔW2|: {payload['W2_delta_mean_abs']:.6e}",
            f"Mean |Δb1|: {payload['b1_delta_mean_abs']:.6e}",
            f"Mean |Δb2|: {payload['b2_delta_mean_abs']:.6e}",
        ]
        self._maybe_print("\n".join(lines))
        return payload

    def save_debug_report(self, filepath: str, title: str = "Debug Report") -> None:
        """
        Save a human-readable summary of collected logs.

        The report is intentionally plain text so students can compare values
        with hand calculations or inspect it without additional tooling.
        """
        filepath = Path(filepath)
        ensure_directory_exists(str(filepath.parent))

        lines = [
            title,
            "=" * len(title),
            f"Generated at: {datetime.now().isoformat(sep=' ', timespec='seconds')}",
            f"Total log entries: {len(self.logs)}",
            "",
        ]

        for i, entry in enumerate(self.logs, start=1):
            lines.append(f"[{i}] {entry.get('type', 'log')} | epoch={entry.get('epoch')}")
            for key, value in entry.items():
                if key in {"type", "epoch", "timestamp"}:
                    continue
                lines.append(f"  - {key}: {value}")
            lines.append("")

        save_report("\n".join(lines), str(filepath))

    # ------------------------------------------------------------------
    # Compatibility wrappers for existing code paths
    # ------------------------------------------------------------------
    def log_epoch(self, epoch, loss, accuracy, learning_rate=None):
        """Compatibility wrapper retained for trainer.py and network.py."""
        timestamp = self._timestamp()
        entry = {
            "type": "epoch",
            "epoch": int(epoch),
            "loss": float(loss),
            "accuracy": float(accuracy),
            "learning_rate": float(learning_rate) if learning_rate is not None else None,
        }
        self._store_log(entry)

        if self.verbose:
            if learning_rate is not None:
                print(f"Época {epoch:3d} | Loss: {loss:.6f} | Accuracy: {accuracy:.4f} | LR: {learning_rate:.6f}")
            else:
                print(f"Época {epoch:3d} | Loss: {loss:.6f} | Accuracy: {accuracy:.4f}")

        return entry

    def log_weight_statistics(self, epoch, W1, b1, W2, b2):
        """Compatibility wrapper that prints and returns weight statistics."""
        stats = {
            'epoch': epoch,
            'W1_mean': np.mean(W1),
            'W1_std': np.std(W1),
            'W1_min': np.min(W1),
            'W1_max': np.max(W1),
            'b1_mean': np.mean(b1),
            'W2_mean': np.mean(W2),
            'W2_std': np.std(W2),
            'W2_min': np.min(W2),
            'W2_max': np.max(W2),
            'b2_mean': np.mean(b2),
        }

        if self.verbose:
            print(f"\n=== Estadísticas de Pesos - Época {epoch} ===")
            print(f"W1 - Media: {stats['W1_mean']:.6f}, Std: {stats['W1_std']:.6f}")
            print(f"W1 - Rango: [{stats['W1_min']:.6f}, {stats['W1_max']:.6f}]")
            print(f"b1 - Media: {stats['b1_mean']:.6f}")
            print(f"W2 - Media: {stats['W2_mean']:.6f}, Std: {stats['W2_std']:.6f}")
            print(f"W2 - Rango: [{stats['W2_min']:.6f}, {stats['W2_max']:.6f}]")
            print(f"b2 - Media: {stats['b2_mean']:.6f}\n")

        self._store_log({"type": "weight_statistics", **stats})
        return stats

    def log_gradient_statistics(self, epoch, dW1, db1, dW2, db2):
        """Compatibility wrapper that logs gradient magnitudes."""
        stats = {
            'epoch': epoch,
            'dW1_mean': np.mean(np.abs(dW1)),
            'dW1_max': np.max(np.abs(dW1)),
            'db1_mean': np.mean(np.abs(db1)),
            'dW2_mean': np.mean(np.abs(dW2)),
            'dW2_max': np.max(np.abs(dW2)),
            'db2_mean': np.mean(np.abs(db2)),
        }

        if self.verbose:
            print(f"Gradientes - Época {epoch}")
            print(f"  dW1: media={stats['dW1_mean']:.2e}, max={stats['dW1_max']:.2e}")
            print(f"  db1: media={stats['db1_mean']:.2e}")
            print(f"  dW2: media={stats['dW2_mean']:.2e}, max={stats['dW2_max']:.2e}")
            print(f"  db2: media={stats['db2_mean']:.2e}")

        self._store_log({"type": "gradient_statistics", **stats})
        return stats

    def check_nan_or_inf(self, W1, b1, W2, b2):
        """Compatibility wrapper: detect NaN/Inf in the main parameter tensors."""
        has_problem = False

        if np.any(np.isnan(W1)) or np.any(np.isinf(W1)):
            print("⚠️  ALERTA: NaN o Inf detectado en W1 (pesos capa oculta)")
            has_problem = True

        if np.any(np.isnan(W2)) or np.any(np.isinf(W2)):
            print("⚠️  ALERTA: NaN o Inf detectado en W2 (pesos capa salida)")
            has_problem = True

        self._store_log({"type": "nan_check", "has_problem": has_problem})
        return has_problem

    def get_logs(self):
        """Return all logs recorded in memory."""
        return self.logs

    def save_weights_snapshot(self, epoch, W1, b1, W2, b2, folder: str = "logs"):
        """Compatibility wrapper that exports weight matrices as text files."""
        folder_path = Path(folder)
        ensure_directory_exists(str(folder_path))
        file_path = folder_path / f"weights_epoch_{epoch}.txt"

        with file_path.open("w", encoding="utf-8") as f:
            f.write(f"Weights snapshot - Epoch {epoch}\n")
            f.write(self._format_matrix_stats("W1", W1) + "\n")
            f.write(self._format_matrix_stats("W2", W2) + "\n")
            f.write(f"b1 shape={b1.shape}, mean={np.mean(b1):.6f}\n")
            f.write(f"b2 shape={b2.shape}, mean={np.mean(b2):.6f}\n\n")
            np.savetxt(f, W1, fmt="%.8e")
            f.write("\n# b1\n")
            np.savetxt(f, b1.reshape(-1, 1), fmt="%.8e")
            f.write("\n# W2\n")
            np.savetxt(f, W2, fmt="%.8e")
            f.write("\n# b2\n")
            np.savetxt(f, b2.reshape(-1, 1), fmt="%.8e")

        if self.verbose:
            print(f"Saved weights snapshot to {file_path}")

    def save_loss(self, epoch, loss, folder: str = "logs"):
        """Compatibility wrapper that appends loss to a text file."""
        folder_path = Path(folder)
        ensure_directory_exists(str(folder_path))
        file_path = folder_path / "loss_log.txt"
        append_log(f"{epoch}\t{float(loss):.8e}", str(file_path))
        if self.verbose:
            print(f"Appended loss to {file_path}: epoch={epoch}, loss={loss:.8e}")

    def print_forward_debug(self, epoch, X, W1, b1, z_hidden, a_hidden, W2, b2, z_output, a_output, sample_index: int = 0):
        """Compatibility wrapper that prints a forward-pass diagnostic."""
        self.log_forward_pass(epoch, X, z_hidden, a_hidden, z_output, a_output, sample_index=sample_index)

        if self.verbose:
            idx = max(0, min(sample_index, X.shape[1] - 1))
            x_col = X[:, idx:idx + 1]
            z_hidden_comp = np.dot(W1, x_col) + b1
            diff_hidden = np.max(np.abs(z_hidden_comp - z_hidden[:, idx:idx + 1]))
            print(f"Sample index: {idx}")
            print(f"Max abs diff between computed z_hidden and cached z_hidden (sample): {diff_hidden:.3e}")
            print("z_hidden (cached, first 8):", z_hidden[:, idx][:8])
            print("z_hidden (computed, first 8):", z_hidden_comp.flatten()[:8])
            print("a_hidden (first 8):", a_hidden[:, idx][:8])

    def print_backpropagation_debug(self, epoch, X, A_hidden, dZ1, dZ2, dW1, db1, dW2, db2):
        """Compatibility wrapper that prints a backpropagation diagnostic."""
        self.log_backpropagation(epoch, X, A_hidden, dZ1, dZ2, dW1, db1, dW2, db2)

        if self.verbose:
            m = X.shape[1]
            recomputed_dW2 = (1.0 / m) * np.dot(dZ2, A_hidden.T)
            recomputed_db2 = (1.0 / m) * np.sum(dZ2, axis=1, keepdims=True)
            diff_dW2 = np.max(np.abs(recomputed_dW2 - dW2))
            diff_db2 = np.max(np.abs(recomputed_db2 - db2))
            print(f"Recomputed dW2 max abs diff: {diff_dW2:.3e}")
            print(f"Recomputed db2 max abs diff: {diff_db2:.3e}")

            recomputed_dW1 = (1.0 / m) * np.dot(dZ1, X.T)
            recomputed_db1 = (1.0 / m) * np.sum(dZ1, axis=1, keepdims=True)
            diff_dW1 = np.max(np.abs(recomputed_dW1 - dW1))
            diff_db1 = np.max(np.abs(recomputed_db1 - db1))
            print(f"Recomputed dW1 max abs diff: {diff_dW1:.3e}")
            print(f"Recomputed db1 max abs diff: {diff_db1:.3e}")

    def save_debug_report(self, filepath: str, title: str = "Debug Report") -> None:
        """Save a human-readable report of all logs."""
        lines = [
            title,
            "=" * len(title),
            f"Generated at: {datetime.now().isoformat(sep=' ', timespec='seconds')}",
            f"Total log entries: {len(self.logs)}",
            "",
        ]

        for i, entry in enumerate(self.logs, start=1):
            lines.append(f"[{i}] {entry.get('type', 'log')}")
            for key, value in entry.items():
                if key in {"type", "timestamp"}:
                    continue
                lines.append(f"  - {key}: {value}")
            lines.append("")

        save_report("\n".join(lines), filepath)
