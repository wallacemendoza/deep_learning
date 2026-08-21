"""Reusable Task 3 CIFAR-10 transfer-learning utilities.

The module consumes the immutable Task 2 prepared archive and never rewrites it.
Training is intentionally opt-in; importing this module does not start training.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

SEED = 42
EXPECTED_SHA256 = "d83c55d9c8d84b96ebc02792797dbf5277664b7306086f0348c2990a26736539"
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SPLITS = ("train", "validation", "test")
EXPECTED_SPLIT_COUNTS = {"train": 40_000, "validation": 5_000, "test": 5_000}
EXPECTED_PER_CLASS = {"train": 4_000, "validation": 500, "test": 500}
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 10


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def set_random_seeds(seed: int = SEED) -> None:
    """Set supported Python, NumPy, and TensorFlow seeds."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except (AttributeError, RuntimeError):
            pass
    except ImportError:
        return


def tensorflow_module() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for Task 3 model work.") from exc
    return tf


def hardware_info() -> dict[str, Any]:
    tf = tensorflow_module()
    gpus = [device.name for device in tf.config.list_physical_devices("GPU")]
    return {"accelerator": "GPU" if gpus else "CPU", "gpu_devices": gpus, "cpu_only": not bool(gpus)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_counts(manifest_path: Path) -> tuple[Counter[str], Counter[tuple[str, str]]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest is missing: {manifest_path}")
    records = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    required = {"image_id", "filename", "label", "split", "archive_path"}
    missing = required.difference(records.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if len(records) != sum(EXPECTED_SPLIT_COUNTS.values()):
        raise ValueError(f"Expected 50,000 manifest rows, found {len(records)}")
    if records["image_id"].duplicated().any() or records["archive_path"].duplicated().any():
        raise ValueError("Manifest contains duplicate IDs or archive paths")
    if set(records["label"]) != set(CLASS_NAMES) or set(records["split"]) != set(SPLITS):
        raise ValueError("Manifest does not contain the expected classes and splits")
    return Counter(records["split"]), Counter(zip(records["split"], records["label"]))


def verify_dataset(root: Path | None = None, save_path: Path | None = None) -> dict[str, Any]:
    """Validate the immutable ZIP, manifest, split balance, and obvious overlap."""
    root = root or project_root()
    archive_path = root / "prepared" / "cifar10_prepared.zip"
    manifest_path = root / "prepared" / "prepared_dataset_manifest.csv"
    checksum_path = root / "prepared" / "cifar10_prepared.sha256"
    if not archive_path.is_file():
        raise FileNotFoundError(f"Prepared ZIP is missing: {archive_path}")
    actual_hash = sha256_file(archive_path)
    if actual_hash != EXPECTED_SHA256:
        raise ValueError(f"Prepared ZIP checksum mismatch: {actual_hash}")
    if checksum_path.read_text(encoding="ascii").split()[0] != EXPECTED_SHA256:
        raise ValueError("Prepared checksum sidecar does not match the expected checksum")
    split_counts, class_counts = _manifest_counts(manifest_path)
    if dict(split_counts) != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unexpected split counts: {dict(split_counts)}")
    for split in SPLITS:
        for label in CLASS_NAMES:
            if class_counts[(split, label)] != EXPECTED_PER_CLASS[split]:
                raise ValueError(f"Unexpected count for {split}/{label}")
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Prepared ZIP integrity check failed")
        png_count = sum(name.lower().endswith(".png") for name in archive.namelist())
    if png_count != 50_000:
        raise ValueError(f"Expected 50,000 PNG files in ZIP, found {png_count}")
    records = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    overlap = len(set(records.loc[records.split == "train", "image_id"]) & set(records.loc[records.split != "train", "image_id"]))
    result = {
        "archive": str(archive_path.relative_to(root)),
        "manifest": str(manifest_path.relative_to(root)),
        "sha256": actual_hash,
        "checksum_matches": True,
        "zip_integrity": True,
        "total_images": 50_000,
        "png_count": png_count,
        "split_counts": dict(split_counts),
        "per_class_counts": {split: {label: class_counts[(split, label)] for label in CLASS_NAMES} for split in SPLITS},
        "classes": CLASS_NAMES,
        "obvious_train_nontrain_id_overlap": overlap,
    }
    if overlap:
        raise ValueError("Obvious train/non-train ID overlap detected")
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _extraction_complete(extracted_root: Path) -> bool:
    return all((extracted_root / split).is_dir() and all((extracted_root / split / label).is_dir() for label in CLASS_NAMES) for split in SPLITS)


def extract_prepared_dataset(root: Path | None = None) -> Path:
    """Extract the prepared ZIP once and validate filesystem counts."""
    root = root or project_root()
    archive_path = root / "prepared" / "cifar10_prepared.zip"
    destination = root / "data" / "task3_extracted"
    extracted_root = destination / "cifar10_prepared"
    if not _extraction_complete(extracted_root):
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(destination)
    counts = {}
    for split in SPLITS:
        count = sum(1 for path in (extracted_root / split).rglob("*.png"))
        if count != EXPECTED_SPLIT_COUNTS[split]:
            raise ValueError(f"Extracted {split} count is {count}, expected {EXPECTED_SPLIT_COUNTS[split]}")
        counts[split] = count
    return extracted_root


def build_augmentation_pipeline() -> Any:
    tf = tensorflow_module()
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05, fill_mode="reflect"),
            tf.keras.layers.RandomTranslation(0.05, 0.05, fill_mode="reflect"),
            tf.keras.layers.RandomZoom(0.05, fill_mode="reflect"),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="training_only_augmentation",
    )


def _resize(image: Any, label: Any) -> tuple[Any, Any]:
    tf = tensorflow_module()
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, label


def _preprocess(image: Any, label: Any) -> tuple[Any, Any]:
    tf = tensorflow_module()
    return tf.keras.applications.resnet50.preprocess_input(image), label


def _directory_dataset(directory: Path, label: int, batch_size: int, shuffle: bool) -> Any:
    tf = tensorflow_module()
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels=None,
        color_mode="rgb",
        image_size=(32, 32),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=SEED,
    )
    return dataset.map(lambda image: (image, tf.fill([tf.shape(image)[0]], label)), num_parallel_calls=tf.data.AUTOTUNE)


def build_datasets(data_root: Path, batch_size: int = 32, augment_training: bool = True, train_subset_per_class: int | None = None) -> dict[str, Any]:
    """Build exact prepared train/validation/test datasets with no new split."""
    tf = tensorflow_module()
    datasets = {}
    for split in SPLITS:
        if split == "train" and train_subset_per_class is not None:
            if train_subset_per_class <= 0 or train_subset_per_class > EXPECTED_PER_CLASS["train"]:
                raise ValueError("train_subset_per_class must be between 1 and 4,000")
            class_datasets = []
            for label, class_name in enumerate(CLASS_NAMES):
                class_dataset = _directory_dataset(data_root / split / class_name, label, batch_size, shuffle=True)
                class_datasets.append(class_dataset.unbatch().take(train_subset_per_class).batch(batch_size))
            dataset = class_datasets[0]
            for class_dataset in class_datasets[1:]:
                dataset = dataset.concatenate(class_dataset)
            dataset = dataset.shuffle(train_subset_per_class * NUM_CLASSES, seed=SEED, reshuffle_each_iteration=True)
        else:
            dataset = tf.keras.utils.image_dataset_from_directory(
                data_root / split,
                labels="inferred",
                label_mode="int",
                class_names=CLASS_NAMES,
                color_mode="rgb",
                image_size=(32, 32),
                batch_size=batch_size,
                shuffle=split == "train",
                seed=SEED,
            )
        dataset = dataset.map(_resize, num_parallel_calls=tf.data.AUTOTUNE)
        if split == "train" and augment_training:
            augmentation = build_augmentation_pipeline()
            dataset = dataset.map(lambda image, label: (augmentation(image, training=True), label), num_parallel_calls=tf.data.AUTOTUNE)
        datasets[split] = dataset.map(_preprocess, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    return datasets


def build_resnet50_model(dense_units: int = 256, dropout: float = 0.30, learning_rate: float = 0.001, l2_value: float = 0.0, freeze_backbone: bool = True) -> Any:
    tf = tensorflow_module()
    regularizer = tf.keras.regularizers.l2(l2_value) if l2_value else None
    backbone = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3), name="resnet50_backbone")
    backbone.trainable = not freeze_backbone
    inputs = tf.keras.Input(shape=(224, 224, 3), name="image_input")
    features = backbone(inputs, training=False)
    pooled = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    hidden = tf.keras.layers.Dense(dense_units, activation="relu", kernel_regularizer=regularizer, name="classification_hidden")(pooled)
    dropped = tf.keras.layers.Dropout(dropout, name="classification_dropout")(hidden)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="class_output")(dropped)
    model = tf.keras.Model(inputs, outputs, name="resnet50_cifar10_transfer")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def count_model_parameters(model: Any) -> dict[str, int]:
    return {"total": int(model.count_params()), "trainable": int(np.sum([np.prod(v.shape) for v in model.trainable_weights])), "non_trainable": int(np.sum([np.prod(v.shape) for v in model.non_trainable_weights]))}


def save_model_summary(model: Any, path: Path) -> str:
    lines: list[str] = []
    try:
        model.summary(expand_nested=True, show_trainable=True, print_fn=lines.append)
    except TypeError:
        model.summary(expand_nested=True, print_fn=lines.append)
    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n\nParameter counts:\n" + json.dumps(count_model_parameters(model), indent=2), encoding="utf-8")
    return text


def callbacks(output_dir: Path, model_name: str, patience: int = 2) -> list[Any]:
    tf = tensorflow_module()
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(output_dir / f"{model_name}.keras", monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=1, min_lr=1e-7),
    ]


def history_frame(history: Any) -> pd.DataFrame:
    frame = pd.DataFrame(history.history)
    frame.insert(0, "epoch", np.arange(1, len(frame) + 1))
    return frame


def plot_history(history: Any, output_dir: Path, prefix: str) -> None:
    import matplotlib.pyplot as plt
    frame = history_frame(history)
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, ylabel in (("accuracy", "Accuracy"), ("loss", "Loss")):
        plt.figure(figsize=(8, 5))
        plt.plot(frame["epoch"], frame[metric], label="train")
        plt.plot(frame["epoch"], frame[f"val_{metric}"], label="validation")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"{prefix.title()} {ylabel}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_{metric}.png", dpi=150)
        plt.close()


def evaluate_model(model: Any, dataset: Any, output_dir: Path, prefix: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    loss, accuracy = model.evaluate(dataset, verbose=0)
    probabilities = model.predict(dataset, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    labels = np.concatenate([batch_labels.numpy() for _, batch_labels in dataset], axis=0)
    report = classification_report(labels, predictions, labels=np.arange(NUM_CLASSES), target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=np.arange(NUM_CLASSES))
    pd.DataFrame(report).T.to_csv(output_dir / f"{prefix}_classification_report.csv")
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(output_dir / f"{prefix}_confusion_matrix.csv")
    summary = {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_precision": float(report["weighted avg"]["precision"]),
        "weighted_recall": float(report["weighted avg"]["recall"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": {label: report[label] for label in CLASS_NAMES},
    }
    (output_dir / f"{prefix}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def plot_confusion_matrix(matrix: np.ndarray, output_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set(xticks=np.arange(NUM_CLASSES), yticks=np.arange(NUM_CLASSES), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, title=title, ylabel="True label", xlabel="Predicted label")
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2.0
    for row in range(NUM_CLASSES):
        for column in range(NUM_CLASSES):
            axis.text(column, row, int(matrix[row, column]), ha="center", va="center", color="white" if matrix[row, column] > threshold else "black")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_model(model: Any, train_dataset: Any, validation_dataset: Any, epochs: int, output_dir: Path, model_name: str) -> tuple[Any, float]:
    started = time.perf_counter()
    history = model.fit(train_dataset, validation_data=validation_dataset, epochs=epochs, callbacks=callbacks(output_dir, model_name), verbose=1)
    return history, time.perf_counter() - started
