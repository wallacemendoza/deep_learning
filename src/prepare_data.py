"""Prepare deterministic B3-B6 configuration from the B1 audit.

This module creates split assignments and summaries from the B1 report. Image
transforms are reusable and dynamic; no transformed image batches are saved and
no model is trained in this step.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42
SOURCE_WIDTH = 32
SOURCE_HEIGHT = 32
SOURCE_CHANNELS = 3
MODEL_WIDTH = 224
MODEL_HEIGHT = 224
MODEL_CHANNELS = 3
CLASS_NAMES = [
	"airplane",
	"automobile",
	"bird",
	"cat",
	"deer",
	"dog",
	"frog",
	"horse",
	"ship",
	"truck",
]
NUM_CLASSES = 10
ELIGIBLE_STATUSES = {"ACCEPTED", "FLAGGED"}
SPLIT_NAMES = ("train", "validation", "test")


def project_root() -> Path:
	return Path(__file__).resolve().parents[1]


def fail(message: str) -> "NoReturn":
	print(f"ERROR: {message}", file=sys.stderr)
	raise SystemExit(1)


def set_deterministic_seeds() -> Any:
	"""Set Python, NumPy, and TensorFlow seeds when TensorFlow is available."""

	random.seed(RANDOM_SEED)
	np.random.seed(RANDOM_SEED)
	try:
		import tensorflow as tf

		tf.random.set_seed(RANDOM_SEED)
		return tf
	except ImportError:
		return None


def load_audit_records(report_path: Path) -> pd.DataFrame:
	if not report_path.is_file():
		fail(f"B1 cleaning report is missing: {report_path}")
	records = pd.read_csv(report_path, dtype=str, keep_default_na=False)
	required = {"image_id", "filename", "label", "status"}
	missing = required.difference(records.columns)
	if missing:
		fail(f"B1 cleaning report is missing columns: {sorted(missing)}")
	if (records["status"] == "REJECTED").any():
		rejected = int((records["status"] == "REJECTED").sum())
	else:
		rejected = 0
	eligible = records[records["status"].isin(ELIGIBLE_STATUSES)].copy()
	if rejected:
		print(f"Excluded rejected B1 records: {rejected}")
	if len(eligible) != 50000:
		fail(f"Expected 50,000 eligible labeled records, found {len(eligible)}.")
	if not set(eligible["label"]).issubset(CLASS_NAMES):
		fail("B1 contains an unexpected class label.")
	return eligible.sort_values(["label", "image_id", "filename"], kind="mergesort").reset_index(drop=True)


def create_dataset_splits(records: pd.DataFrame) -> pd.DataFrame:
	"""Create 80/10/10 stratified assignments with random_state 42."""

	train_records, holdout_records = train_test_split(
		records,
		test_size=10000,
		random_state=RANDOM_SEED,
		stratify=records["label"],
	)
	validation_records, test_records = train_test_split(
		holdout_records,
		test_size=5000,
		random_state=RANDOM_SEED,
		stratify=holdout_records["label"],
	)
	assignments = []
	for split_name, split_records in (
		("train", train_records),
		("validation", validation_records),
		("test", test_records),
	):
		split_copy = split_records.copy()
		split_copy["split"] = split_name
		assignments.append(split_copy)
	return pd.concat(assignments, ignore_index=True).sort_values(
		["label", "image_id", "filename"], kind="mergesort"
	).reset_index(drop=True)


def validate_splits(assignments: pd.DataFrame) -> None:
	required = {"image_id", "filename", "label", "status", "split"}
	if not required.issubset(assignments.columns):
		fail("Split assignments are missing required columns.")
	if set(assignments["split"]) != set(SPLIT_NAMES):
		fail("Split assignments contain invalid split names.")
	if len(assignments) != 50000:
		fail(f"Expected 50,000 split assignments, found {len(assignments)}.")
	if assignments["image_id"].duplicated().any() or assignments["filename"].duplicated().any():
		fail("Data leakage detected: duplicate image ID or filename across splits.")
	if (assignments["status"] == "REJECTED").any():
		fail("Rejected B1 records entered a split.")
	if not set(assignments["label"]).issubset(CLASS_NAMES):
		fail("Split assignments contain an unexpected class label.")
	split_counts = assignments["split"].value_counts().to_dict()
	expected_counts = {"train": 40000, "validation": 5000, "test": 5000}
	if split_counts != expected_counts:
		fail(f"Unexpected split totals: {split_counts}")
	class_counts = assignments.groupby(["split", "label"]).size()
	for split_name, expected_per_class in (("train", 4000), ("validation", 500), ("test", 500)):
		for class_name in CLASS_NAMES:
			if int(class_counts.get((split_name, class_name), 0)) != expected_per_class:
				fail(f"Unexpected {split_name} count for {class_name}.")


def pad_to_square(image: Image.Image) -> Image.Image:
	"""Pad the shorter dimension before any resize, preserving aspect ratio."""

	width, height = image.size
	if width == height:
		return image.copy()
	side = max(width, height)
	left = (side - width) // 2
	top = (side - height) // 2
	return ImageOps.expand(image, border=(left, top, side - width - left, side - height - top), fill=0)


def resize_image(image: Image.Image, size: tuple[int, int] = (MODEL_WIDTH, MODEL_HEIGHT)) -> Image.Image:
	return pad_to_square(image).resize(size, Image.Resampling.BILINEAR)


def build_augmentation_pipeline() -> Any:
	"""Build mild training-only augmentation; validation and test skip this."""

	try:
		import tensorflow as tf
	except ImportError as exc:
		fail(f"TensorFlow is required to build the augmentation pipeline: {exc}")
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


def preprocess_for_resnet50(image: Image.Image, training: bool = False) -> Any:
	"""Resize dynamically after padding, then apply official ResNet50 preprocessing."""

	try:
		import tensorflow as tf
		from tensorflow.keras.applications.resnet50 import preprocess_input
	except ImportError as exc:
		fail(f"TensorFlow is required for ResNet50 preprocessing: {exc}")
	rgb_image = image.convert("RGB")
	resized = resize_image(rgb_image)
	tensor = tf.convert_to_tensor(np.asarray(resized, dtype=np.float32))
	tensor = tf.expand_dims(tensor, axis=0)
	if training:
		tensor = build_augmentation_pipeline()(tensor, training=True)
	return preprocess_input(tensor)


def planned_classification_output() -> dict[str, Any]:
	"""Describe the future Dense(10, activation='softmax') output design."""

	return {
		"units": NUM_CLASSES,
		"activation": "softmax",
		"description": "Ten mutually exclusive CIFAR-10 classes; highest probability is the predicted class.",
	}


def generate_split_assignments(assignments: pd.DataFrame, output_path: Path) -> None:
	assignments[["image_id", "filename", "label", "status", "split"]].rename(
		columns={"status": "audit_status"}
	).to_csv(output_path, index=False)


def generate_split_summary(assignments: pd.DataFrame, output_path: Path) -> None:
	rows = []
	for split_name in SPLIT_NAMES:
		split_records = assignments[assignments["split"] == split_name]
		counts = split_records["label"].value_counts()
		total = len(split_records)
		rows.append(
			{
				"split": split_name,
				"total": total,
				"percentage": total / len(assignments) * 100,
				**{class_name: int(counts.get(class_name, 0)) for class_name in CLASS_NAMES},
			}
		)
	pd.DataFrame(rows, columns=["split", "total", "percentage", *CLASS_NAMES]).to_csv(output_path, index=False)


def main() -> None:
	tf = set_deterministic_seeds()
	root = project_root()
	reports = root / "reports"
	records = load_audit_records(reports / "cleaning_report.csv")
	assignments = create_dataset_splits(records)
	validate_splits(assignments)
	output_assignments = reports / "split_assignments.csv"
	output_summary = reports / "split_summary.csv"
	generate_split_assignments(assignments, output_assignments)
	generate_split_summary(assignments, output_summary)
	augmentation = build_augmentation_pipeline() if tf is not None else None
	output_config = planned_classification_output()
	if tf is not None and augmentation is not None:
		sample_path = root / "extracted" / "cifar10_audit" / "train_images" / "train" / "1.png"
		if sample_path.is_file():
			with Image.open(sample_path) as sample:
				sample_tensor = preprocess_for_resnet50(sample, training=False)
			if tuple(sample_tensor.shape) != (1, MODEL_HEIGHT, MODEL_WIDTH, MODEL_CHANNELS):
				fail(f"Unexpected sample preprocessing shape: {sample_tensor.shape}")
	print("CIFAR-10 DATA PREPARATION CONFIGURATION COMPLETE")
	print(f"Eligible labeled images: {len(assignments)}")
	print(f"Train: {int((assignments['split'] == 'train').sum())}")
	print(f"Validation: {int((assignments['split'] == 'validation').sum())}")
	print(f"Test: {int((assignments['split'] == 'test').sum())}")
	print(f"Classes: {NUM_CLASSES}")
	print("Source resolution: 32 x 32 x 3")
	print("Planned model resolution: 224 x 224 x 3")
	print("Padding: Before resize when required")
	print("Standard CIFAR-10 padding required: No")
	print("Training augmentation: Enabled")
	print("Validation augmentation: Disabled")
	print("Test augmentation: Disabled")
	print(f"Output units: {output_config['units']}")
	print(f"Output activation: {output_config['activation']}")
	print("Split validation: PASSED")


if __name__ == "__main__":
	main()
