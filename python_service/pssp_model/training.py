"""Explicit training and fine-tuning entry points for prepared NumPy datasets.

Outputs require an unused filename in an existing writable directory on a
filesystem supporting hard links. Failed runs discard staged checkpoints.
Dataset collection is deliberately outside CI. Callers provide arrays shaped
``(samples, sequence_length, 20)`` and ``(samples, sequence_length, 3)``.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .model import build_model


@contextmanager
def _new_checkpoint(output_path: str | Path):
    """Stage on the destination filesystem and publish only to an unused name."""
    path = Path(output_path).absolute()
    if path.suffix not in {".keras", ".h5", ".hdf5"}:
        raise ValueError("Choose a new .keras or HDF5 checkpoint path.")
    try:
        path.lstat()  # Includes dangling symlinks; propagate invalid path errors.
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(f"Checkpoint destination already exists: {path}")
    with TemporaryDirectory(dir=path.parent) as directory:
        staging_dir = Path(directory)
        # Exercise the same directory boundary as publication, under a private name.
        probe = staging_dir / "probe"
        probe.touch()
        probe_link = path.parent / f".{staging_dir.name}.link-probe"
        os.link(probe, probe_link)
        probe_link.unlink()
        # ModelCheckpoint recognizes the .h5 spelling of legacy HDF5.
        suffix = ".h5" if path.suffix == ".hdf5" else path.suffix
        staged = staging_dir / ("checkpoint" + suffix)
        yield staged
        # Atomic even if another process claimed the final name during fit.
        os.link(staged, path)


def train_model(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    output_path: str | Path,
    validation_fraction: float = 0.2,
    epochs: int = 50,
    batch_size: int = 64,
):
    """Build and train a model using the historical training recipe."""

    if features.ndim != 3 or labels.ndim != 3:
        raise ValueError("features and labels must both be rank-3 arrays")
    if len(features) != len(labels) or len(features) < 2:
        raise ValueError("features and labels need the same sample count (at least 2)")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    split_index = int((1 - validation_fraction) * len(features))
    if split_index == 0 or split_index == len(features):
        raise ValueError("validation_fraction produces an empty dataset split")

    with _new_checkpoint(output_path) as staged:
        from tensorflow.keras.callbacks import (
            EarlyStopping,
            ModelCheckpoint,
            ReduceLROnPlateau,
        )

        callbacks = [
            ModelCheckpoint(
                str(staged), monitor="val_accuracy", save_best_only=True, mode="max"
            ),
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
            ),
        ]
        model = build_model(
            sequence_length=features.shape[1],
            num_features=features.shape[2],
            num_classes=labels.shape[2],
        )
        history = model.fit(
            features[:split_index],
            labels[:split_index],
            validation_data=(features[split_index:], labels[split_index:]),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
        )
    return model, history


def fine_tune_model(
    model_path: str | Path,
    features: np.ndarray,
    labels: np.ndarray,
    *,
    output_path: str | Path,
    epochs: int = 10,
    batch_size: int = 32,
):
    """Continue training an existing checkpoint on prepared labeled examples."""

    with _new_checkpoint(output_path) as staged:
        from tensorflow.keras.models import load_model

        model = load_model(model_path)
        history = model.fit(features, labels, epochs=epochs, batch_size=batch_size)
        model.save(staged)
    return model, history
