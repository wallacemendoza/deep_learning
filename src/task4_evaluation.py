"""
D802 Task 4 - Deep Learning Model Evaluation Utilities

Purpose
-------
Evaluate the already-trained Task 3 ResNet50 transfer-learning model without
retraining it. The module generates the Task 4 evidence required for learning
curves, confusion-matrix analysis, overfitting discussion, final-epoch evidence,
and optional CIFAR-10-C corruption robustness testing.

Expected project layout
-----------------------
d802-deep-learning/
    models/tuned_resnet50.keras
    reports/task3/
        baseline_training_history.csv
        tuned_training_history.csv
        baseline_confusion_matrix.csv
        final_confusion_matrix.csv
        baseline_classification_report.csv
        final_classification_report.csv
    reports/task4/
    src/task4_evaluation.py

CIFAR-10-C
----------
Extract the WGU-provided CIFAR-10-C.tar locally. The standard archive contains
a CIFAR-10-C directory with labels.npy plus one .npy file per corruption.
Each corruption file contains 50,000 images: five sequential severity blocks
of 10,000 images each.

This file does not retrain the neural network.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

CIFAR10C_CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]

EXPECTED_CLEAN_METRICS = {
    "test_accuracy": 0.9256,
    "test_loss": 0.2282651662826538,
    "macro_f1": 0.925473968946578,
}

EXPECTED_MODEL_COUNTS = {
    "total": 23_851_274,
    "trainable": 263_562,
    "non_trainable": 23_587_712,
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def load_task3_artifacts(project_root: Path) -> dict[str, pd.DataFrame]:
    """Load the Task 3 CSV artifacts reused in Task 4."""
    task3 = project_root / "reports" / "task3"
    mapping = {
        "baseline_history": task3 / "baseline_training_history.csv",
        "tuned_history": task3 / "tuned_training_history.csv",
        "baseline_confusion": task3 / "baseline_confusion_matrix.csv",
        "final_confusion": task3 / "final_confusion_matrix.csv",
        "baseline_report": task3 / "baseline_classification_report.csv",
        "final_report": task3 / "final_classification_report.csv",
    }
    return {name: read_csv_required(path) for name, path in mapping.items()}


def _epoch_column(frame: pd.DataFrame) -> np.ndarray:
    if "epoch" in frame.columns:
        return frame["epoch"].to_numpy()
    return np.arange(1, len(frame) + 1)


def plot_accuracy_curve(
    baseline: pd.DataFrame,
    tuned: pd.DataFrame,
    output_path: Path,
) -> None:
    """Generate Task 4 accuracy-curve evidence."""
    ensure_dir(output_path.parent)
    plt.figure(figsize=(8, 5))
    plt.plot(_epoch_column(baseline), baseline["accuracy"], marker="o", label="Baseline train")
    plt.plot(_epoch_column(baseline), baseline["val_accuracy"], marker="o", label="Baseline validation")
    plt.plot(_epoch_column(tuned), tuned["accuracy"], marker="o", label="Tuned train")
    plt.plot(_epoch_column(tuned), tuned["val_accuracy"], marker="o", label="Tuned validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Baseline and Tuned Model Accuracy by Epoch")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_loss_curve(
    baseline: pd.DataFrame,
    tuned: pd.DataFrame,
    output_path: Path,
) -> None:
    """Generate Task 4 loss-curve evidence."""
    ensure_dir(output_path.parent)
    plt.figure(figsize=(8, 5))
    plt.plot(_epoch_column(baseline), baseline["loss"], marker="o", label="Baseline train")
    plt.plot(_epoch_column(baseline), baseline["val_loss"], marker="o", label="Baseline validation")
    plt.plot(_epoch_column(tuned), tuned["loss"], marker="o", label="Tuned train")
    plt.plot(_epoch_column(tuned), tuned["val_loss"], marker="o", label="Tuned validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Baseline and Tuned Model Loss by Epoch")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _matrix_from_csv(frame: pd.DataFrame) -> np.ndarray:
    numeric = frame.select_dtypes(include=[np.number])
    matrix = numeric.to_numpy()
    if matrix.shape != (10, 10):
        # Common case: an integer index column was parsed as numeric.
        if matrix.shape == (10, 11):
            matrix = matrix[:, -10:]
        else:
            raise ValueError(f"Expected a 10x10 confusion matrix, got {matrix.shape}.")
    return matrix.astype(int)


def plot_confusion_matrix(
    matrix_frame: pd.DataFrame,
    output_path: Path,
    title: str = "Final Tuned Model Confusion Matrix",
) -> None:
    """Generate a labeled confusion matrix image."""
    matrix = _matrix_from_csv(matrix_frame)
    ensure_dir(output_path.parent)

    plt.figure(figsize=(8, 7))
    image = plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.colorbar(image)
    plt.xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(range(10), CLASS_NAMES)
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title(title)

    threshold = matrix.max() / 2.0
    for row in range(10):
        for col in range(10):
            plt.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
                fontsize=8,
            )
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def build_error_analysis(
    matrix_frame: pd.DataFrame,
    output_path: Path,
    top_n: int = 20,
) -> pd.DataFrame:
    """Rank the largest off-diagonal misclassification counts."""
    matrix = _matrix_from_csv(matrix_frame)
    rows = []
    for actual in range(10):
        for predicted in range(10):
            if actual == predicted:
                continue
            rows.append(
                {
                    "actual_class": CLASS_NAMES[actual],
                    "predicted_class": CLASS_NAMES[predicted],
                    "error_count": int(matrix[actual, predicted]),
                }
            )
    result = (
        pd.DataFrame(rows)
        .sort_values(["error_count", "actual_class", "predicted_class"], ascending=[False, True, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    ensure_dir(output_path.parent)
    result.to_csv(output_path, index=False)
    return result


def final_epoch_summary(tuned_history: pd.DataFrame) -> dict[str, float]:
    """Return the final recorded tuned-training epoch for Task 4 B1 evidence."""
    row = tuned_history.iloc[-1]
    epoch = int(row["epoch"]) if "epoch" in tuned_history.columns else int(len(tuned_history))
    return {
        "epoch": epoch,
        "accuracy": float(row["accuracy"]),
        "loss": float(row["loss"]),
        "val_accuracy": float(row["val_accuracy"]),
        "val_loss": float(row["val_loss"]),
        "learning_rate": float(row["learning_rate"]) if "learning_rate" in tuned_history.columns else float("nan"),
    }


def save_final_epoch_evidence(
    tuned_history: pd.DataFrame,
    output_path: Path,
) -> dict[str, float]:
    """
    Save a clean evidence figure containing the final epoch values.

    WGU specifically asks for a screenshot showing the final training epoch.
    The notebook also prints the same values so a literal notebook screenshot
    can be captured for the final supporting-evidence PDF.
    """
    summary = final_epoch_summary(tuned_history)
    ensure_dir(output_path.parent)

    labels = [
        "Final epoch",
        "Training accuracy",
        "Training loss",
        "Validation accuracy",
        "Validation loss",
        "Learning rate",
    ]
    values = [
        f"{summary['epoch']}",
        f"{summary['accuracy']:.5f}",
        f"{summary['loss']:.6f}",
        f"{summary['val_accuracy']:.5f}",
        f"{summary['val_loss']:.6f}",
        f"{summary['learning_rate']:.8f}",
    ]

    plt.figure(figsize=(7.5, 3.6))
    plt.axis("off")
    table = plt.table(
        cellText=[[a, b] for a, b in zip(labels, values)],
        colLabels=["Metric", "Final recorded value"],
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.5)
    plt.title("Task 4 B1 - Final Tuned Training Epoch", pad=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return summary


def verify_final_model(model_path: Path) -> dict[str, int]:
    """Load the final model and verify the expected Task 3 parameter counts."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Final model not found: {model_path}")
    import tensorflow as tf
    model = tf.keras.models.load_model(model_path, compile=False)
    total = int(model.count_params())
    trainable = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    non_trainable = int(sum(np.prod(v.shape) for v in model.non_trainable_weights))
    result = {"total": total, "trainable": trainable, "non_trainable": non_trainable}

    if result != EXPECTED_MODEL_COUNTS:
        raise ValueError(
            "Loaded model parameter counts do not match the verified Task 3 final model. "
            f"Expected {EXPECTED_MODEL_COUNTS}, got {result}."
        )
    return result


def safe_extract_tar(tar_path: Path, destination: Path) -> Path:
    """Extract CIFAR-10-C.tar while rejecting path traversal."""
    destination = ensure_dir(destination).resolve()
    with tarfile.open(tar_path, "r") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"Unsafe archive member: {member.name}")
        archive.extractall(destination)
    return locate_cifar10c_root(destination)


def locate_cifar10c_root(path: Path) -> Path:
    """
    Resolve a directory containing labels.npy and corruption .npy files.

    Accepts either the CIFAR-10-C directory itself or its parent directory.
    """
    path = path.resolve()
    candidates = [path, path / "CIFAR-10-C"]
    for candidate in candidates:
        if (candidate / "labels.npy").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate CIFAR-10-C files under {path}. "
        "Expected labels.npy and corruption .npy files."
    )


def _predict_classes(
    model,
    images: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Resize 32x32 CIFAR images to 224x224 and apply ResNet50 preprocessing."""
    import tensorflow as tf
    predictions = []
    for start in range(0, len(images), batch_size):
        batch = np.asarray(images[start:start + batch_size], dtype=np.float32)
        batch = tf.image.resize(batch, (224, 224))
        batch = tf.keras.applications.resnet50.preprocess_input(batch)
        probs = model(batch, training=False).numpy()
        predictions.append(np.argmax(probs, axis=1))
    return np.concatenate(predictions)


def _balanced_sample_indices(
    labels: np.ndarray,
    n_samples: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Select a deterministic class-balanced subset of CIFAR-10 labels.

    When n_samples is divisible by 10, the same number of examples is
    selected from each CIFAR-10 class.
    """
    labels = np.asarray(labels)

    if n_samples >= len(labels):
        return np.arange(len(labels))

    classes = np.unique(labels)

    if len(classes) != 10:
        raise ValueError(
            f"Expected 10 CIFAR-10 classes, found {len(classes)}."
        )

    base_per_class = n_samples // len(classes)
    remainder = n_samples % len(classes)

    rng = np.random.default_rng(seed)
    selected = []

    for position, class_id in enumerate(classes):
        class_indices = np.flatnonzero(labels == class_id)

        take = base_per_class
        if position < remainder:
            take += 1

        if take > len(class_indices):
            raise ValueError(
                f"Requested {take} samples from class {class_id}, "
                f"but only {len(class_indices)} are available."
            )

        chosen = rng.choice(
            class_indices,
            size=take,
            replace=False,
        )

        selected.extend(chosen.tolist())

    selected = np.asarray(selected, dtype=int)
    rng.shuffle(selected)

    return selected


def evaluate_cifar10c(
    model_path: Path,
    cifar10c_root: Path,
    output_dir: Path,
    batch_size: int = 64,
    max_images_per_severity: int | None = None,
    corruptions: Iterable[str] = CIFAR10C_CORRUPTIONS,
) -> pd.DataFrame:
    """
    Evaluate the Task 3 final model on CIFAR-10-C.

    The standard CIFAR-10-C layout stores five severity blocks of 10,000
    images in each corruption .npy file. Depending on the archive version,
    labels.npy may contain either 10,000 labels reused for each severity block
    or 50,000 labels aligned directly with all five severity blocks.

    max_images_per_severity:
        None = full 10,000 images per severity.
        An integer can be used for a smoke test before the full evaluation.
        Subsets are drawn class-balanced and deterministically, so smoke-test
        accuracy is not distorted by class order in the source arrays.
    """
    output_dir = ensure_dir(output_dir)
    root = locate_cifar10c_root(cifar10c_root)
    labels = np.load(root / "labels.npy", mmap_mode="r")

    if len(labels) not in (10_000, 50_000):
        raise ValueError(
            f"Expected either 10,000 or 50,000 CIFAR-10-C labels, found {len(labels)}."
        )

    print("CIFAR-10-C labels:", len(labels))

    import tensorflow as tf
    model = tf.keras.models.load_model(model_path, compile=False)
    counts = {
        "total": int(model.count_params()),
        "trainable": int(sum(np.prod(v.shape) for v in model.trainable_weights)),
        "non_trainable": int(sum(np.prod(v.shape) for v in model.non_trainable_weights)),
    }
    if counts != EXPECTED_MODEL_COUNTS:
        raise ValueError(f"Unexpected final-model parameter counts: {counts}")

    rows = []
    for corruption in corruptions:
        corruption_path = root / f"{corruption}.npy"
        if not corruption_path.is_file():
            raise FileNotFoundError(f"Missing CIFAR-10-C corruption file: {corruption_path}")

        images = np.load(corruption_path, mmap_mode="r")
        if images.shape[0] != 50_000:
            raise ValueError(
                f"{corruption}: expected 50,000 images, found shape {images.shape}."
            )

        for severity in range(1, 6):
            start = (severity - 1) * 10_000
            stop = severity * 10_000
            severity_images = images[start:stop]

            if len(labels) == 50_000:
                severity_labels = labels[start:stop]
            else:
                severity_labels = labels

            if max_images_per_severity is not None:
                n = min(
                    int(max_images_per_severity),
                    len(severity_images),
                )

                sample_indices = _balanced_sample_indices(
                    severity_labels,
                    n_samples=n,
                    seed=2026 + severity,
                )

                severity_images = severity_images[sample_indices]
                severity_labels = np.asarray(
                    severity_labels
                )[sample_indices]

            predicted = _predict_classes(model, severity_images, batch_size)
            accuracy = accuracy_score(np.asarray(severity_labels), predicted)
            rows.append(
                {
                    "corruption": corruption,
                    "severity": severity,
                    "n_images": int(len(severity_labels)),
                    "accuracy": float(accuracy),
                    "error_rate": float(1.0 - accuracy),
                    "clean_accuracy_reference": EXPECTED_CLEAN_METRICS["test_accuracy"],
                    "accuracy_drop_from_clean": float(
                        EXPECTED_CLEAN_METRICS["test_accuracy"] - accuracy
                    ),
                }
            )
            print(
                f"{corruption:20s} severity={severity} "
                f"n={len(severity_labels):5d} accuracy={accuracy:.4f}"
            )

    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "cifar10c_by_corruption_and_severity.csv", index=False)

    corruption_summary = (
        result.groupby("corruption", as_index=False)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            min_accuracy=("accuracy", "min"),
            max_accuracy=("accuracy", "max"),
            mean_accuracy_drop=("accuracy_drop_from_clean", "mean"),
        )
        .sort_values("mean_accuracy", ascending=False)
    )
    corruption_summary.to_csv(output_dir / "cifar10c_by_corruption.csv", index=False)

    severity_summary = (
        result.groupby("severity", as_index=False)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            min_accuracy=("accuracy", "min"),
            max_accuracy=("accuracy", "max"),
            mean_accuracy_drop=("accuracy_drop_from_clean", "mean"),
        )
    )
    severity_summary.to_csv(output_dir / "cifar10c_by_severity.csv", index=False)

    overall = {
        "clean_accuracy": EXPECTED_CLEAN_METRICS["test_accuracy"],
        "mean_corruption_accuracy": float(result["accuracy"].mean()),
        "mean_accuracy_drop_from_clean": float(result["accuracy_drop_from_clean"].mean()),
        "best_corruption": str(corruption_summary.iloc[0]["corruption"]),
        "best_corruption_mean_accuracy": float(corruption_summary.iloc[0]["mean_accuracy"]),
        "worst_corruption": str(corruption_summary.iloc[-1]["corruption"]),
        "worst_corruption_mean_accuracy": float(corruption_summary.iloc[-1]["mean_accuracy"]),
        "evaluated_conditions": int(len(result)),
        "full_evaluation": max_images_per_severity is None,
        "max_images_per_severity": max_images_per_severity,
        "sampling_method": (
            "full_dataset"
            if max_images_per_severity is None
            else "class_balanced_stratified"
        ),
        "total_evaluated_images": int(result["n_images"].sum()),
    }
    (output_dir / "cifar10c_summary.json").write_text(
        json.dumps(overall, indent=2), encoding="utf-8"
    )

    plot_cifar10c_corruption_accuracy(corruption_summary, output_dir / "cifar10c_corruption_accuracy.png")
    plot_cifar10c_severity_accuracy(severity_summary, output_dir / "cifar10c_severity_accuracy.png")
    return result


def plot_cifar10c_corruption_accuracy(summary: pd.DataFrame, output_path: Path) -> None:
    ordered = summary.sort_values("mean_accuracy", ascending=True)
    plt.figure(figsize=(9, 6))
    plt.barh(ordered["corruption"], ordered["mean_accuracy"])
    plt.axvline(EXPECTED_CLEAN_METRICS["test_accuracy"], linestyle="--", label="Clean CIFAR-10 accuracy")
    plt.xlabel("Mean accuracy across severity levels")
    plt.title("CIFAR-10-C Accuracy by Corruption Type")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_cifar10c_severity_accuracy(summary: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(summary["severity"], summary["mean_accuracy"], marker="o", label="Mean corrupted accuracy")
    plt.axhline(EXPECTED_CLEAN_METRICS["test_accuracy"], linestyle="--", label="Clean CIFAR-10 accuracy")
    plt.xticks([1, 2, 3, 4, 5])
    plt.xlabel("Corruption severity")
    plt.ylabel("Accuracy")
    plt.title("CIFAR-10-C Accuracy by Corruption Severity")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def generate_task4_core_evidence(project_root: Path) -> dict[str, object]:
    """Generate Task 4 evidence that does not require CIFAR-10-C inference."""
    artifacts = load_task3_artifacts(project_root)
    task4 = ensure_dir(project_root / "reports" / "task4")

    plot_accuracy_curve(
        artifacts["baseline_history"],
        artifacts["tuned_history"],
        task4 / "accuracy_curve.png",
    )
    plot_loss_curve(
        artifacts["baseline_history"],
        artifacts["tuned_history"],
        task4 / "loss_curve.png",
    )
    plot_confusion_matrix(
        artifacts["final_confusion"],
        task4 / "final_confusion_matrix.png",
    )
    errors = build_error_analysis(
        artifacts["final_confusion"],
        task4 / "error_analysis.csv",
    )
    final_epoch = save_final_epoch_evidence(
        artifacts["tuned_history"],
        task4 / "final_epoch_evidence.png",
    )

    summary = {
        "final_epoch": final_epoch,
        "top_misclassifications": errors.head(10).to_dict(orient="records"),
        "expected_clean_metrics": EXPECTED_CLEAN_METRICS,
    }
    (task4 / "task4_core_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate D802 Task 4 evaluation evidence.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--cifar10c-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--max-images-per-severity",
        type=int,
        default=None,
        help="Use a smaller number for a smoke test. Omit for full evaluation.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    print("Project root:", root)

    core = generate_task4_core_evidence(root)
    print(json.dumps(core["final_epoch"], indent=2))

    model_path = args.model or (root / "models" / "tuned_resnet50.keras")
    if model_path.is_file():
        print("Final model counts:", verify_final_model(model_path))
    else:
        print("Final model not found; core Task 4 evidence was still generated.")

    if args.cifar10c_root is not None:
        if not model_path.is_file():
            raise FileNotFoundError("CIFAR-10-C evaluation requires the final .keras model.")
        evaluate_cifar10c(
            model_path=model_path,
            cifar10c_root=args.cifar10c_root,
            output_dir=root / "reports" / "task4",
            batch_size=args.batch_size,
            max_images_per_severity=args.max_images_per_severity,
        )


if __name__ == "__main__":
    main()