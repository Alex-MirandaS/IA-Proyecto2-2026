"""
Training history tracker for educational neural network.

Provides a simple `TrainingHistory` class that records epoch- and
iteration-level metrics (loss, accuracy, learning rate) and can export
the collected history to disk via `utils.file_utils.save_training_history`.

Educational notes included explaining why tracking and visualizing
training history is important for debugging and model evaluation.
"""

from typing import Dict, Any, Optional
import numpy as np

from utils.file_utils import save_training_history


class TrainingHistory:
    """
    Store and manage training statistics over time.

    Stored fields:
      - epoch_history: list of epoch indices (1-based)
      - loss_history: list of epoch loss values
      - accuracy_history: list of epoch accuracies
      - lr_history: list of learning rates per epoch
      - iteration_history: list of iteration indices
      - iteration_loss_history: list of losses per iteration

    Why track these values?
      - Loss: primary training objective; decreasing loss indicates the
        model is learning to reduce error.
      - Accuracy: intuitive measure of classification performance.
      - Per-iteration loss: useful to inspect instability within epochs.
      - Learning rate: tracking helps correlate sudden changes in loss
        with optimizer hyperparameters.
    """

    def __init__(self) -> None:
        # Epoch-level
        self.epoch_history = []  # type: list[int]
        self.loss_history = []  # type: list[float]
        self.accuracy_history = []  # type: list[float]
        self.lr_history = []  # type: list[float]

        # Iteration-level (mini-batch) metrics
        self.iteration_history = []  # type: list[int]
        self.iteration_loss_history = []  # type: list[float]

    def add_epoch_metrics(self, epoch: int, loss: float, accuracy: float, learning_rate: float) -> None:
        """
        Add metrics aggregated at epoch end.

        Args:
            epoch: epoch index (1-based recommended)
            loss: average loss for the epoch
            accuracy: accuracy on the evaluation set (0-1)
            learning_rate: learning rate used during the epoch
        """
        self.epoch_history.append(int(epoch))
        self.loss_history.append(float(loss))
        self.accuracy_history.append(float(accuracy))
        self.lr_history.append(float(learning_rate))

    def add_iteration_metrics(self, iteration: int, loss: float) -> None:
        """
        Record a per-iteration (mini-batch) loss value.

        Args:
            iteration: global iteration index (e.g., batch count)
            loss: loss value for that iteration
        """
        self.iteration_history.append(int(iteration))
        self.iteration_loss_history.append(float(loss))

    def get_latest_metrics(self) -> Dict[str, Optional[float]]:
        """
        Return the latest recorded metrics for quick inspection.

        Returns a dict with keys: epoch, loss, accuracy, learning_rate, iteration, iteration_loss
        Values are None if no data available.
        """
        latest = {
            'epoch': self.epoch_history[-1] if self.epoch_history else None,
            'loss': self.loss_history[-1] if self.loss_history else None,
            'accuracy': self.accuracy_history[-1] if self.accuracy_history else None,
            'learning_rate': self.lr_history[-1] if self.lr_history else None,
            'iteration': self.iteration_history[-1] if self.iteration_history else None,
            'iteration_loss': self.iteration_loss_history[-1] if self.iteration_loss_history else None,
        }
        return latest

    def export_history(self, filepath: str) -> None:
        """
        Export the collected history to disk using `utils.file_utils.save_training_history`.

        The saved JSON includes epoch, loss, accuracy, learning rate and
        iteration-level stats. This file can subsequently be used by
        visualization scripts to plot learning curves.

        Args:
            filepath: destination JSON path
        """
        payload: Dict[str, Any] = {
            'epoch': list(self.epoch_history),
            'loss': list(self.loss_history),
            'accuracy': list(self.accuracy_history),
            'learning_rate': list(self.lr_history),
            'iteration': list(self.iteration_history),
            'iteration_loss': list(self.iteration_loss_history),
        }

        save_training_history(payload, filepath)

    def reset_history(self) -> None:
        """
        Clear all stored history.

        Useful when re-running experiments or starting a new training session.
        """
        self.epoch_history.clear()
        self.loss_history.clear()
        self.accuracy_history.clear()
        self.lr_history.clear()
        self.iteration_history.clear()
        self.iteration_loss_history.clear()


if __name__ == '__main__':
    # Quick smoke test
    th = TrainingHistory()
    th.add_iteration_metrics(1, 0.5)
    th.add_epoch_metrics(1, 0.45, 0.82, 0.01)
    print('Latest:', th.get_latest_metrics())
    th.export_history('logs/test_history.json')
    th.reset_history()
    print('After reset:', th.get_latest_metrics())
