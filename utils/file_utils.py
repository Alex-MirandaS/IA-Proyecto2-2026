"""
Utilities for file operations used by the educational neural network project.

Provides helpers for logs, reports, exported matrices, training history
and debug outputs. Uses only standard Python libraries: os, json, pathlib, datetime.

Design goals:
- Keep saved files human-readable for educational inspection.
- Preserve numerical formatting so values can be compared with manual calcs.
- Provide simple JSON export for structured debug data.

Why logging and exports matter:
- Logs help trace training progress and reproduce issues found during long runs.
- Exported matrices allow manual verification of computations (transparency).
- Timestamps connect log lines and exported snapshots to epochs or steps.
"""

import os
import json
from pathlib import Path
from datetime import datetime
from typing import Any, Dict


def ensure_directory_exists(path: str) -> None:
    """
    Create directory if it does not exist.

    Args:
        path: directory path
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def generate_timestamp(fmt: str = "%Y-%m-%d_%H-%M-%S") -> str:
    """
    Return a formatted timestamp string.

    Timestamps help track training progress and correlate logs with saved
    snapshots and exported data.
    """
    return datetime.now().strftime(fmt)


def save_matrix_to_txt(matrix: Any, filepath: str, header: str = None, precision: int = 8) -> None:
    """
    Save a 2D matrix to a human-readable text file.

    Requirements satisfied:
    - readable formatting
    - supports educational inspection and manual comparison

    Args:
        matrix: 2D iterable (list of lists, tuples, or array-like)
        filepath: path to the output .txt file
        header: optional header text to include at the top
        precision: number of decimal places for floats
    """
    filepath = Path(filepath)
    ensure_directory_exists(str(filepath.parent))

    # Try to treat matrix as 2D iterable
    # Convert each row to a list of Python scalars
    rows = []
    for row in matrix:
        # row may be iterator; make list
        rows.append([float(x) for x in row])

    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows > 0 else 0

    fmt = f"{{: .{precision}e}}"

    with filepath.open('w', encoding='utf-8') as f:
        f.write(f"# Matrix export\n")
        f.write(f"# Saved: {generate_timestamp()}\n")
        f.write(f"# Shape: ({n_rows}, {n_cols})\n")
        if header:
            f.write(f"# {header}\n")
        f.write("\n")

        for r_idx, row in enumerate(rows):
            line = ' '.join(fmt.format(v) for v in row)
            f.write(line + "\n")


def append_log(message: str, filepath: str) -> None:
    """
    Append a timestamped message into a log file.

    Logs are critical in neural network debugging because training can be
    long-running and intermittent failures need traceable evidence.

    Args:
        message: message text to append
        filepath: path to log file
    """
    filepath = Path(filepath)
    ensure_directory_exists(str(filepath.parent))

    ts = datetime.now().isoformat(sep=' ', timespec='seconds')
    line = f"[{ts}] {message}\n"

    with filepath.open('a', encoding='utf-8') as f:
        f.write(line)


def save_training_history(history: Dict[str, Any], filepath: str) -> None:
    """
    Save training metrics/history into a JSON file.

    Uses a safe conversion to make non-serializable objects (e.g., numpy types)
    into Python primitives via str() fallback.

    Args:
        history: dictionary containing lists of metrics (loss, accuracy, etc.)
        filepath: output JSON path
    """
    filepath = Path(filepath)
    ensure_directory_exists(str(filepath.parent))

    def _convert(obj):
        # Primitive types are returned as-is
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        # Lists & tuples
        if isinstance(obj, (list, tuple)):
            return [_convert(x) for x in obj]
        # Dicts
        if isinstance(obj, dict):
            return {str(k): _convert(v) for k, v in obj.items()}
        # Fallback to string representation (covers numpy scalars/arrays)
        try:
            return float(obj)
        except Exception:
            return str(obj)

    serializable = _convert(history)

    with filepath.open('w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)


def export_debug_step(debug_data: Dict[str, Any], filepath: str) -> None:
    """
    Save forward/backpropagation values for educational inspection.

    This function writes a JSON file containing a cleaned, serializable
    representation of `debug_data`. Matrices are converted to nested lists
    and numbers are preserved as floats where possible.

    Args:
        debug_data: dictionary with debug info (e.g., 'X', 'z_hidden', 'a_hidden')
        filepath: destination path (should end with .json)
    """
    filepath = Path(filepath)
    ensure_directory_exists(str(filepath.parent))

    def _clean(obj):
        # Primitive
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        # List / tuple
        if isinstance(obj, (list, tuple)):
            return [_clean(x) for x in obj]
        # Dict
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        # Array-like objects with 'tolist' (e.g., numpy arrays)
        if hasattr(obj, 'tolist'):
            try:
                return obj.tolist()
            except Exception:
                pass
        # Fallback: try to iterate
        try:
            return [float(x) for x in obj]
        except Exception:
            return str(obj)

    cleaned = _clean(debug_data)

    # Add timestamp to filename content
    payload = {
        'exported_at': generate_timestamp(),
        'debug': cleaned,
    }

    with filepath.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_report(report_text: str, filepath: str) -> None:
    """
    Save a plain-text report into a file with a header timestamp.

    Args:
        report_text: body of the report
        filepath: path to the .txt report
    """
    filepath = Path(filepath)
    ensure_directory_exists(str(filepath.parent))

    with filepath.open('w', encoding='utf-8') as f:
        f.write(f"Report generated: {generate_timestamp()}\n")
        f.write("=" * 80 + "\n\n")
        f.write(report_text)


__all__ = [
    'ensure_directory_exists',
    'save_matrix_to_txt',
    'append_log',
    'save_training_history',
    'export_debug_step',
    'generate_timestamp',
    'save_report',
]
