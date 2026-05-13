"""
Dataset loader and preprocessing utilities for the educational
handwritten-digit classifier (MNIST-style) implemented with NumPy.

This module provides functions to load CSV datasets, split features
and labels, normalize pixel values, one-hot encode labels, shuffle
and split train/test sets, and validate shapes expected by the
neural network implementation.

Only uses: numpy, pathlib, csv, os

The network in this project expects input matrices shaped as
`(num_features, num_samples)` i.e. (784, m) for MNIST.

Educational notes are included explaining why each operation matters.
"""

import csv
import os
from pathlib import Path
from typing import Tuple

import numpy as np

from utils.math_utils import normalize_pixels, one_hot_encode


def load_csv_dataset(filepath: str) -> np.ndarray:
    """
    Load a MNIST-style CSV file where each row is: label,pixel0,pixel1,...

    Returns:
        np.ndarray: shape (num_samples, num_pixels+1) where first column is label

    Educational note:
        CSV is a simple format that students can inspect easily with a text editor.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    data = []
    with path.open('r', newline='') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if not row:
                continue
            # Convert to floats for pixel values; label may remain int
            try:
                data.append([float(x) for x in row])
            except ValueError:
                # Skip header or malformed rows
                continue

    return np.array(data, dtype=np.float64)


def split_features_and_labels(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separate labels from pixel values.

    Args:
        data: np.ndarray from `load_csv_dataset` shape (n, p+1)

    Returns:
        images: np.ndarray shape (n, p) (samples x pixels)
        labels: np.ndarray shape (n,) integer labels

    Educational note:
        Labels are separated early so preprocessing (normalization) is
        applied only to pixel features.
    """
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("Data must be a 2D array with label + pixels")

    labels = data[:, 0].astype(int)
    images = data[:, 1:]

    return images, labels


def normalize_dataset(images: np.ndarray) -> np.ndarray:
    """
    Normalize pixel values from [0,255] to [0,1] and return in shape
    (num_pixels, num_samples) which is the format expected by the network.

    Educational note:
        Normalization reduces the scale of inputs, improving training stability
        and convergence. Here we reuse `normalize_pixels` from `math_utils`.
    """
    if images.ndim != 2:
        raise ValueError("Images must be a 2D array (num_samples, num_pixels)")

    # Convert to floats and normalize per pixel value
    images_norm = normalize_pixels(images)

    # Transpose to shape (num_pixels, num_samples)
    return images_norm.T


def one_hot_encode_labels(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """
    Convert a 1D label array into one-hot matrix shape (num_classes, num_samples).

    Educational note:
        One-hot encoding transforms categorical labels into a vector format
        compatible with softmax outputs and cross-entropy loss.
    """
    labels = np.asarray(labels, dtype=int)
    n = labels.shape[0]
    one_hot = np.zeros((num_classes, n), dtype=np.float32)
    for i, lab in enumerate(labels):
        if lab < 0 or lab >= num_classes:
            raise ValueError(f"Label out of range: {lab}")
        one_hot[:, i] = one_hot_encode(lab, num_classes).flatten()
    return one_hot


def train_test_split(images: np.ndarray, labels: np.ndarray, test_ratio: float = 0.2):
    """
    Split dataset into train and test sets.

    Args:
        images: np.ndarray shape (num_pixels, num_samples) or (num_samples, num_pixels)
        labels: one-hot (num_classes, num_samples) or indices (num_samples,)
        test_ratio: fraction to reserve for testing

    Returns:
        (X_train, X_test, Y_train, Y_test) keeping shapes consistent with inputs

    Educational note:
        A train/test split helps estimate generalization performance on unseen data.
    """
    # Normalize shapes: prefer images as (num_pixels, num_samples)
    img = np.asarray(images)
    lab = np.asarray(labels)

    if img.ndim == 2 and img.shape[0] != 784 and img.shape[1] == 784:
        # maybe (num_samples, num_pixels) -> transpose
        img = img.T

    m = img.shape[1]
    if lab.ndim == 2:
        if lab.shape[1] != m:
            raise ValueError("Number of label columns must match number of samples")
    else:
        if lab.shape[0] != m:
            # maybe labels are (num_samples,)
            if lab.shape[0] == m:
                pass
            else:
                raise ValueError("Labels length does not match number of samples")

    # Determine split index
    test_size = int(np.floor(m * test_ratio))
    train_size = m - test_size

    # Use first train_size for training (dataset should be shuffled beforehand)
    X_train = img[:, :train_size]
    X_test = img[:, train_size:]

    if lab.ndim == 2:
        Y_train = lab[:, :train_size]
        Y_test = lab[:, train_size:]
    else:
        Y_train = lab[:train_size]
        Y_test = lab[train_size:]

    return X_train, X_test, Y_train, Y_test


def shuffle_dataset(images: np.ndarray, labels: np.ndarray, seed: int = None):
    """
    Shuffle dataset (in-place semantic) and return shuffled copies.

    Args:
        images: np.ndarray shape (num_pixels, num_samples)
        labels: corresponding labels (num_classes, num_samples) or (num_samples,)
        seed: optional random seed for reproducibility

    Educational note:
        Shuffling prevents the model from learning spurious order effects
        (e.g., all zeros then all ones) and improves SGD convergence.
    """
    rng = np.random.default_rng(seed)
    img = np.asarray(images)
    lab = np.asarray(labels)

    if img.ndim != 2:
        raise ValueError("Images must be 2D array (num_pixels, num_samples)")

    m = img.shape[1]
    perm = rng.permutation(m)

    img_shuffled = img[:, perm]
    if lab.ndim == 2:
        lab_shuffled = lab[:, perm]
    else:
        lab_shuffled = lab[perm]

    return img_shuffled, lab_shuffled


def validate_dataset_shapes(images: np.ndarray, labels: np.ndarray, num_features: int = 784, num_classes: int = 10) -> bool:
    """
    Ensure dataset shapes match the expected neural network architecture.

    Args:
        images: np.ndarray expected shape (num_features, m)
        labels: either one-hot (num_classes, m) or indices (m,)
        num_features: expected number of input features (default 784)
        num_classes: expected number of classes (default 10)

    Returns:
        bool: True if shapes are valid, False otherwise.

    Educational note:
        Shape validation prevents runtime errors and ensures that matrix
        multiplications in the network will have compatible dimensions.
    """
    img = np.asarray(images)
    lab = np.asarray(labels)

    if img.ndim != 2:
        return False
    if img.shape[0] != num_features:
        return False

    m = img.shape[1]

    if lab.ndim == 2:
        if lab.shape[0] != num_classes:
            return False
        if lab.shape[1] != m:
            return False
    else:
        if lab.shape[0] != m:
            return False

    return True


if __name__ == "__main__":
    # Quick smoke test with synthetic data
    # Create 6 samples of 28x28 flattened (values 0-255)
    n = 6
    pixels = 784
    images = np.random.randint(0, 256, size=(n, pixels))
    labels = np.arange(n) % 10

    imgs_norm = normalize_dataset(images)  # (784, n)
    onehot = one_hot_encode_labels(labels, num_classes=10)
    imgs_shuf, labs_shuf = shuffle_dataset(imgs_norm, onehot, seed=42)
    print("imgs_norm shape:", imgs_norm.shape)
    print("onehot shape:", onehot.shape)
    print("shuffled shapes:", imgs_shuf.shape, labs_shuf.shape)