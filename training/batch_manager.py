"""
Batch manager for mini-batch creation and iteration in training.

This module provides a `BatchManager` class to create, shuffle and
iterate mini-batches while preserving image-label pairing and correct
shapes. It is designed for educational use with a NumPy-only codebase.

Terminology (educational):
- Mini-batch: a subset of the training set used to compute a gradient
  estimate for one parameter update. Common sizes: 16, 32, 64.
- SGD (Stochastic Gradient Descent): uses mini-batches (batch size=1 is
  the most stochastic). Batch GD uses the entire dataset per update.

Why mini-batches?
- Balance computation and noise: small batches introduce noise that can
  help escape local minima; large batches approximate full gradient.
- Memory efficiency: fit subsets in GPU/CPU memory.
- Better parallelism and stable convergence.

Why shuffle batches?
- Prevents the model learning spurious ordering in data (e.g., all digits
  of the same label grouped together).
"""

from typing import List, Tuple, Generator, Optional

import numpy as np


class BatchManager:
    """
    Manage mini-batch creation and iteration.

    Args:
        images: numpy array of images. Expected shape (num_features, num_samples)
                or (num_samples, num_features). The class normalizes to
                (num_features, num_samples) internally.
        labels: numpy array of labels. Can be one-hot (num_classes, num_samples)
                or index vector (num_samples,).
        batch_size: desired mini-batch size (default 32)
        shuffle: whether to shuffle before creating batches
        seed: optional RNG seed for reproducibility
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, batch_size: int = 32,
                 shuffle: bool = True, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self.batch_size = int(batch_size)

        # Normalize images to shape (num_features, num_samples)
        imgs = np.asarray(images)
        if imgs.ndim != 2:
            raise ValueError("images must be a 2D array")

        labs = np.asarray(labels)

        # Infer orientation using labels length/shape to avoid wrong transposes.
        # Common conventions:
        # - images: (num_features, num_samples)
        # - labels (indices): (num_samples,)
        # - labels (one-hot): (num_classes, num_samples)
        # We try to align the sample axis to be the second axis of images.

        if labs.ndim == 1:
            # labels is vector of length samples
            if labs.shape[0] == imgs.shape[1]:
                # already aligned
                pass
            elif labs.shape[0] == imgs.shape[0]:
                # images likely in shape (num_samples, num_features) -> transpose
                imgs = imgs.T
            else:
                raise ValueError("labels length must match number of samples (either axis of images)")

        elif labs.ndim == 2:
            # try to get labels into (num_classes, num_samples)
            if labs.shape[1] == imgs.shape[1]:
                pass
            elif labs.shape[0] == imgs.shape[1]:
                labs = labs.T
            elif labs.shape[1] == imgs.shape[0]:
                imgs = imgs.T
            elif labs.shape[0] == imgs.shape[0]:
                # ambiguous: transpose labels to (num_classes, num_samples)
                labs = labs.T
            else:
                raise ValueError("labels shape incompatible with images")

        self.images = imgs
        self.labels = labs

        # Internal storage for batches
        self.batches: List[Tuple[np.ndarray, np.ndarray]] = []

        # Optionally shuffle and create batches
        if shuffle:
            self.shuffle_batches()
        else:
            self.create_batches(self.images, self.labels, self.batch_size)

    def create_batches(self, images: np.ndarray, labels: np.ndarray, batch_size: int) -> None:
        """
        Create mini-batches from images and labels and store internally.

        Each batch preserves the pairing and keeps shapes consistent:
        - images in a batch have shape (num_features, batch_size)
        - labels either (num_classes, batch_size) or (batch_size,)
        """
        imgs = np.asarray(images)
        labs = np.asarray(labels)

        if imgs.ndim != 2:
            raise ValueError("images must be 2D array (num_features, num_samples)")

        m = imgs.shape[1]
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.batches = []
        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            Xb = imgs[:, start:end]
            if labs.ndim == 2:
                Yb = labs[:, start:end]
            else:
                Yb = labs[start:end]
            self.batches.append((Xb, Yb))

    def shuffle_batches(self) -> None:
        """
        Shuffle the dataset at sample-level and recreate batches.

        Shuffling at sample-level (not shuffling whole batches) ensures
        that each epoch sees data in a different order, improving
        generalization by reducing correlation between consecutive updates.
        """
        m = self.images.shape[1]
        perm = self.rng.permutation(m)
        imgs_shuf = self.images[:, perm]
        if self.labels.ndim == 2:
            labs_shuf = self.labels[:, perm]
        else:
            labs_shuf = self.labels[perm]

        self.create_batches(imgs_shuf, labs_shuf, self.batch_size)

    def get_total_batches(self) -> int:
        """Return the number of mini-batches currently stored."""
        return len(self.batches)

    def iterate_batches(self) -> Generator[Tuple[np.ndarray, np.ndarray, int], None, None]:
        """
        Generator to iterate over stored batches.

        Yields tuples: (X_batch, Y_batch, batch_index)
        where batch_index is 0-based.
        """
        for idx, (Xb, Yb) in enumerate(self.batches):
            yield Xb, Yb, idx


if __name__ == "__main__":
    # Simple smoke test demonstrating BatchManager usage
    np.random.seed(0)
    # Create 100 samples with 784 features
    samples = 100
    features = 784
    X = np.random.randn(features, samples)
    # Labels as indices
    y = np.random.randint(0, 10, size=(samples,))

    bm = BatchManager(X, y, batch_size=32, shuffle=True, seed=42)
    print('Total batches:', bm.get_total_batches())
    for Xb, Yb, idx in bm.iterate_batches():
        print(f'Batch {idx}: Xb.shape={Xb.shape}, Yb.shape={Yb.shape}')
