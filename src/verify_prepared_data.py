"""Build and verify the Requirement C prepared CIFAR-10 dataset archive."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, NoReturn

from PIL import Image

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SPLITS = ("train", "validation", "test")
EXPECTED_COUNTS = {"train": 40000, "validation": 5000, "test": 5000}
EXPECTED_PER_CLASS = {"train": 4000, "validation": 500, "test": 500}
MAX_BYTES = 200 * 1024 * 1024


def fail(message: str) -> NoReturn:
	print(f"ERROR: {message}", file=sys.stderr)
	raise SystemExit(1)


def project_root() -> Path:
	return Path(__file__).resolve().parents[1]


def load_assignments(path: Path) -> list[dict[str, str]]:
	if not path.is_file():
		fail(f"Split assignments are missing: {path}")
	with path.open(newline="", encoding="utf-8") as source:
		rows = list(csv.DictReader(source))
	required = {"image_id", "filename", "label", "audit_status", "split"}
	if not rows or not required.issubset(rows[0]):
		fail("Split assignments are missing required columns or rows.")
	if len(rows) != 50000:
		fail(f"Expected 50,000 assignments, found {len(rows)}.")
	if len({row["image_id"] for row in rows}) != len(rows) or len({row["filename"] for row in rows}) != len(rows):
		fail("Duplicate image IDs or filenames exist in split assignments.")
	if any(row["audit_status"] == "REJECTED" for row in rows):
		fail("Rejected records are present in split assignments.")
	if any(row["label"] not in CLASS_NAMES or row["split"] not in SPLITS for row in rows):
		fail("Invalid class or split exists in assignments.")
	return sorted(rows, key=lambda row: (row["split"], CLASS_NAMES.index(row["label"]), int(row["image_id"])))


def source_image_path(root: Path, filename: str) -> Path:
	path = root / "extracted" / "cifar10_audit" / "train_images" / "train" / filename
	if not path.is_file():
		fail(f"Source image is missing from the complete audit extraction: {filename}")
	return path


def prepared_summary(assignments: list[dict[str, str]]) -> dict[str, Any]:
	by_split_class = {
		split: dict(Counter(row["label"] for row in assignments if row["split"] == split))
		for split in SPLITS
	}
	return {
		"dataset_name": "CIFAR-10 prepared dataset",
		"total_images": len(assignments),
		"train_count": sum(row["split"] == "train" for row in assignments),
		"validation_count": sum(row["split"] == "validation" for row in assignments),
		"test_count": sum(row["split"] == "test" for row in assignments),
		"class_count": len(CLASS_NAMES),
		"class_names": CLASS_NAMES,
		"class_distribution_by_split": by_split_class,
		"source_resolution": "32 x 32 x 3 RGB",
		"planned_model_resolution": "224 x 224 x 3 RGB",
		"random_seed": 42,
		"padding_policy": "Pad shorter dimension before resizing when required; standard CIFAR-10 images require no padding.",
		"augmentation_policy": "Dynamic training-only augmentation; no augmented copies are stored.",
		"resnet50_preprocessing": "tensorflow.keras.applications.resnet50.preprocess_input applied dynamically after resize.",
		"external_unlabeled_test_policy": "The 300,000 unlabeled external test images are excluded from this supervised prepared dataset.",
		"cifar10c_policy": "CIFAR-10-C is excluded and preserved for later robustness evaluation.",
	}


def build_archive(root: Path, assignments: list[dict[str, str]]) -> tuple[Path, Path]:
	prepared = root / "prepared"
	staging = root / "extracted" / "prepared_cifar10"
	if staging.exists():
		shutil.rmtree(staging)
	staging_root = staging / "cifar10_prepared"
	staging_root.mkdir(parents=True)
	manifest_rows = []
	for row in assignments:
		source = source_image_path(root, row["filename"])
		destination = staging_root / row["split"] / row["label"] / row["filename"]
		destination.parent.mkdir(parents=True, exist_ok=True)
		shutil.copyfile(source, destination)
		manifest_rows.append(
			{
				"image_id": row["image_id"],
				"filename": row["filename"],
				"label": row["label"],
				"split": row["split"],
				"audit_status": row["audit_status"],
				"original_width": 32,
				"original_height": 32,
				"channels": 3,
				"padding_required": False,
				"model_target_width": 224,
				"model_target_height": 224,
				"archive_path": f"cifar10_prepared/{row['split']}/{row['label']}/{row['filename']}",
			}
		)
	manifest_fields = list(manifest_rows[0])
	with (staging_root / "prepared_dataset_manifest.csv").open("w", newline="", encoding="utf-8") as output:
		writer = csv.DictWriter(output, fieldnames=manifest_fields)
		writer.writeheader()
		writer.writerows(manifest_rows)
	(staging_root / "dataset_summary.json").write_text(
		json.dumps(prepared_summary(assignments), indent=2, sort_keys=True), encoding="utf-8"
	)
	archive_path = prepared / "cifar10_prepared.zip"
	manifest_path = prepared / "prepared_dataset_manifest.csv"
	if archive_path.exists():
		archive_path.unlink()
	with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
		for file_path in sorted(staging_root.rglob("*")):
			if file_path.is_file():
				archive.write(file_path, file_path.relative_to(staging).as_posix())
	shutil.copyfile(staging_root / "prepared_dataset_manifest.csv", manifest_path)
	checksum = hashlib.sha256(archive_path.read_bytes()).hexdigest()
	(prepared / "cifar10_prepared.sha256").write_text(f"{checksum}  cifar10_prepared.zip\n", encoding="ascii")
	return archive_path, manifest_path


def verify_archive(root: Path, archive_path: Path, manifest_path: Path) -> dict[str, Any]:
	if not archive_path.is_file() or not manifest_path.is_file():
		fail("Prepared ZIP or manifest is missing.")
	archive_size = archive_path.stat().st_size
	if archive_size >= MAX_BYTES:
		fail(f"Prepared ZIP exceeds the 200 MB limit: {archive_size} bytes.")
	with manifest_path.open(newline="", encoding="utf-8") as source:
		manifest = list(csv.DictReader(source))
	if len(manifest) != 50000:
		fail(f"Manifest has {len(manifest)} rows instead of 50,000.")
	manifest_paths = {row["archive_path"] for row in manifest}
	if len(manifest_paths) != len(manifest) or len({row["image_id"] for row in manifest}) != len(manifest):
		fail("Manifest contains duplicate image IDs or archive paths.")
	invalid_manifest = sum(
		row["label"] not in CLASS_NAMES
		or row["split"] not in SPLITS
		or row["original_width"] != "32"
		or row["original_height"] != "32"
		or row["channels"] != "3"
		or row["padding_required"].lower() != "false"
		for row in manifest
	)
	if invalid_manifest:
		fail(f"Manifest has {invalid_manifest} invalid records.")
	with zipfile.ZipFile(archive_path) as archive:
		if archive.testzip() is not None:
			fail("ZIP integrity check failed.")
		members = {name for name in archive.namelist() if name.lower().endswith(".png")}
		if members != manifest_paths:
			fail(f"Manifest/archive mismatch: missing={len(manifest_paths - members)}, extra={len(members - manifest_paths)}")
		split_counts = Counter()
		class_counts = Counter()
		invalid_images = wrong_resolution = wrong_channels = 0
		content_hashes: dict[str, str] = {}
		for row in manifest:
			try:
				with archive.open(row["archive_path"]) as image_file:
					with Image.open(image_file) as image:
						image.load()
						split_counts[row["split"]] += 1
						class_counts[(row["split"], row["label"])] += 1
						if image.mode != "RGB":
							wrong_channels += 1
						if image.size != (32, 32):
							wrong_resolution += 1
						content_hashes[row["image_id"]] = hashlib.sha256(image.tobytes()).hexdigest()
			except (OSError, ValueError, KeyError):
				invalid_images += 1
		if invalid_images or wrong_resolution or wrong_channels:
			fail(f"Image validation failed: invalid={invalid_images}, resolution={wrong_resolution}, channels={wrong_channels}")
	if dict(split_counts) != EXPECTED_COUNTS:
		fail(f"Unexpected split counts: {dict(split_counts)}")
	for split in SPLITS:
		for label in CLASS_NAMES:
			if class_counts[(split, label)] != EXPECTED_PER_CLASS[split]:
				fail(f"Unexpected class count for {split}/{label}.")
	by_hash: defaultdict[str, set[str]] = defaultdict(set)
	for row in manifest:
		by_hash[content_hashes[row["image_id"]]].add(row["split"])
	leakage = sum(len(splits) > 1 for splits in by_hash.values())
	if leakage:
		fail(f"Cross-split content leakage detected: {leakage}")
	flagged = sum(row["audit_status"] == "FLAGGED" for row in manifest)
	rejected = sum(row["audit_status"] == "REJECTED" for row in manifest)
	if flagged != 4178 or rejected != 0:
		fail(f"Audit preservation mismatch: flagged={flagged}, rejected={rejected}")
	return {
		"bytes": archive_size,
		"mb": archive_size / 1_000_000,
		"sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
		"manifest_rows": len(manifest),
		"split_counts": dict(split_counts),
		"class_counts": {split: {label: class_counts[(split, label)] for label in CLASS_NAMES} for split in SPLITS},
		"flagged": flagged,
		"rejected": rejected,
		"leakage": leakage,
	}


def main() -> None:
	root = project_root()
	assignments = load_assignments(root / "reports" / "split_assignments.csv")
	archive_path, manifest_path = build_archive(root, assignments)
	result = verify_archive(root, archive_path, manifest_path)
	print("PREPARED DATASET VERIFICATION PASSED")
	print(f"Archive: {archive_path.relative_to(root)}")
	print(f"Size: {result['bytes']} bytes ({result['mb']:.3f} MB)")
	print(f"Total images: {result['manifest_rows']}")
	print(f"Training: {result['split_counts']['train']}")
	print(f"Validation: {result['split_counts']['validation']}")
	print(f"Test: {result['split_counts']['test']}")
	print("Classes: 10")
	print("Source image resolution: 32 x 32 x 3 RGB")
	print(f"Flagged B1 records retained: {result['flagged']}")
	print(f"Rejected records included: {result['rejected']}")
	print(f"Cross-split leakage: {result['leakage']}")
	print("Manifest records: 50000")
	print("Archive integrity: PASS")
	print("Image integrity: PASS")
	print("Split validation: PASS")
	print("Class balance: PASS")
	print("WGU 200 MB size check: PASS")
	print(f"SHA-256: {result['sha256']}")


if __name__ == "__main__":
	main()
