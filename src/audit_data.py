"""Audit the supplied CIFAR-10 data for B1 and B2.

The audit extracts only into the ignored ``extracted/`` workspace, preserves
the raw archives, and writes factual CSV and JSON reports. It does not resize,
rewrite, or remove source images.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import sys
import subprocess
import tarfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError


EXPECTED_CLASSES = {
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
}
EXPECTED_WIDTH = 32
EXPECTED_HEIGHT = 32
EXPECTED_CHANNELS = 3
PLANNED_WIDTH = 224
PLANNED_HEIGHT = 224
PLANNED_CHANNELS = 3
NOISE_FLAG_THRESHOLD = 18.0
BLUR_FLAG_THRESHOLD = 8.0
SAFE_FILENAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


def project_root() -> Path:
	"""Return the repository root based on this file, not the current shell."""

	return Path(__file__).resolve().parents[1]


def fail(message: str) -> "NoReturn":
	print(f"ERROR: {message}", file=sys.stderr)
	raise SystemExit(1)


def extract_cifar10(raw_zip: Path, extraction_root: Path) -> tuple[Path, Path, int]:
	"""Extract labeled training data and inspect test archive metadata."""

	if not raw_zip.is_file():
		fail(f"Required archive is missing: {raw_zip}")
	labels_csv = extraction_root / "trainLabels.csv"
	train_root = extraction_root / "train_images"
	train_files = image_files(train_root) if train_root.is_dir() else []
	if len(train_files) == 50000 and labels_csv.is_file():
		return train_root, labels_csv, count_test_members(extraction_root / "test.7z")
	if extraction_root.exists():
		shutil.rmtree(extraction_root)
	extraction_root.mkdir(parents=True)
	try:
		with zipfile.ZipFile(raw_zip) as archive:
			archive.extractall(extraction_root)
	except (OSError, zipfile.BadZipFile) as exc:
		fail(f"CIFAR-10 ZIP could not be extracted: {exc}")

	train_archive = extraction_root / "train.7z"
	test_archive = extraction_root / "test.7z"
	for required in (train_archive, test_archive, labels_csv):
		if not required.is_file():
			fail(f"Required CIFAR-10 file is missing after ZIP extraction: {required.name}")

	train_root.mkdir()
	try:
		seven_zip = shutil.which("7z") or shutil.which("7z.exe")
		if not seven_zip:
			seven_zip_path = Path("C:/Program Files/7-Zip/7z.exe")
			seven_zip = str(seven_zip_path) if seven_zip_path.is_file() else None
		if seven_zip:
			subprocess.run(
				[seven_zip, "x", str(train_archive), f"-o{train_root}", "-y", "-bso0", "-bsp0"],
				check=True,
			)
			test_count = count_test_members(test_archive, seven_zip)
		else:
			import py7zr

			with py7zr.SevenZipFile(train_archive, mode="r") as archive:
				archive.extractall(path=train_root)
			with py7zr.SevenZipFile(test_archive, mode="r") as archive:
				test_count = sum(name.lower().startswith("test/") and name.lower().endswith(".png") for name in archive.getnames())
	except (OSError, subprocess.CalledProcessError) as exc:
		fail(f"CIFAR-10 7z extraction failed: {exc}")
	return train_root, labels_csv, test_count


def count_test_members(test_archive: Path, seven_zip: str | None = None) -> int:
	"""Count PNG members in test.7z without extracting its large test set."""

	if seven_zip is None:
		seven_zip = shutil.which("7z") or shutil.which("7z.exe")
		if not seven_zip:
			seven_zip_path = Path("C:/Program Files/7-Zip/7z.exe")
			seven_zip = str(seven_zip_path) if seven_zip_path.is_file() else None
	try:
		if seven_zip:
			listing = subprocess.run(
				[seven_zip, "l", "-slt", str(test_archive)],
				check=True,
				capture_output=True,
				text=True,
			).stdout
			return sum(line.lower().startswith("path = test\\") and line.lower().endswith(".png") for line in listing.splitlines())
		import py7zr

		with py7zr.SevenZipFile(test_archive, mode="r") as archive:
			return sum(name.lower().startswith("test/") and name.lower().endswith(".png") for name in archive.getnames())
	except (OSError, subprocess.CalledProcessError) as exc:
		fail(f"CIFAR-10 test archive could not be inspected: {exc}")


def image_files(root: Path) -> list[Path]:
	"""Return image files under an extracted archive in deterministic order."""

	return sorted(
		path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
	)


def image_index(paths: list[Path]) -> dict[str, list[Path]]:
	index: dict[str, list[Path]] = defaultdict(list)
	for path in paths:
		index[path.name].append(path)
	return index


def laplacian_and_noise(rgb: np.ndarray) -> tuple[float, float, bool, bool]:
	"""Calculate transparent low-resolution indicators without altering the image."""

	gray = rgb.mean(axis=2)
	padded = np.pad(gray, 1, mode="edge")
	laplacian = (
		padded[:-2, 1:-1]
		+ padded[2:, 1:-1]
		+ padded[1:-1, :-2]
		+ padded[1:-1, 2:]
		- 4.0 * gray
	)
	local_mean = (
		padded[:-2, :-2]
		+ padded[:-2, 1:-1]
		+ padded[:-2, 2:]
		+ padded[1:-1, :-2]
		+ padded[1:-1, 1:-1]
		+ padded[1:-1, 2:]
		+ padded[2:, :-2]
		+ padded[2:, 1:-1]
		+ padded[2:, 2:]
	) / 9.0
	noise_score = float(np.std(gray - local_mean))
	blur_score = float(np.var(laplacian))
	return noise_score, blur_score, noise_score > NOISE_FLAG_THRESHOLD, blur_score < BLUR_FLAG_THRESHOLD


def valid_filename(filename: str) -> bool:
	return bool(filename) and bool(SAFE_FILENAME_PATTERN.fullmatch(filename)) and filename.lower().endswith(".png")


def load_labels(labels_csv: Path) -> pd.DataFrame:
	labels = pd.read_csv(labels_csv, dtype=str, keep_default_na=False)
	if labels.empty:
		fail("trainLabels.csv contains no records.")
	normalized = {str(column).strip().lower(): column for column in labels.columns}
	label_column = normalized.get("label")
	if label_column is None:
		label_column = labels.columns[-1]
	id_column = normalized.get("id") or normalized.get("image_id") or labels.columns[0]
	return labels.rename(columns={id_column: "image_id", label_column: "label"})[["image_id", "label"]]


def inspect_cifar10c(raw_tar: Path) -> dict[str, Any]:
	if not raw_tar.is_file():
		fail(f"Required CIFAR-10-C archive is missing: {raw_tar}")
	try:
		with tarfile.open(raw_tar, mode="r") as archive:
			members = archive.getmembers()
	except (OSError, tarfile.TarError) as exc:
		fail(f"CIFAR-10-C archive could not be opened: {exc}")
	return {
		"archive_exists": True,
		"archive_member_count": len(members),
		"policy": "Preserved as an intentional corruption robustness benchmark and excluded from ordinary CIFAR-10 cleaning.",
	}


def audit_records(labels: pd.DataFrame, train_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
	paths = image_files(train_root)
	by_name = image_index(paths)
	records: list[dict[str, Any]] = []
	seen_ids: Counter[str] = Counter()
	seen_filenames: Counter[str] = Counter()
	dimensions: Counter[str] = Counter()
	class_distribution: Counter[str] = Counter()
	noise_flags = blur_flags = 0
	missing_images = unreadable = invalid_dimensions = invalid_channels = invalid_labels = 0
	unusual_names = duplicate_count = 0

	for row in labels.to_dict(orient="records"):
		image_id = str(row.get("image_id", "")).strip()
		label = str(row.get("label", "")).strip()
		filename = image_id if Path(image_id).suffix else f"{image_id}.png"
		seen_ids[image_id] += 1
		seen_filenames[filename] += 1
		reasons: list[str] = []
		flag_reasons: list[str] = []
		label_valid = label in EXPECTED_CLASSES
		filename_valid = valid_filename(filename)
		if not image_id or not label:
			reasons.append("missing image identifier or label")
		if not label_valid:
			invalid_labels += 1
			reasons.append("unexpected or blank class label")
		if not filename_valid:
			unusual_names += 1
			reasons.append("unusual filename or extension")
		candidate_paths = by_name.get(Path(filename).name, [])
		image_path = candidate_paths[0] if len(candidate_paths) == 1 else None
		width = height = channels = None
		file_size = None
		decode_valid = False
		noise_score = blur_score = None
		noise_flag = blur_flag = False

		if image_path is None:
			missing_images += 1
			reasons.append("missing or ambiguous image file")
		else:
			file_size = image_path.stat().st_size
			if file_size == 0:
				reasons.append("zero-byte image")
			else:
				try:
					with Image.open(image_path) as image:
						image.load()
						width, height = image.size
						channels = len(image.getbands())
						pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
						decode_valid = bool(np.isfinite(pixels).all())
						if decode_valid:
							noise_score, blur_score, noise_flag, blur_flag = laplacian_and_noise(pixels)
				except (OSError, UnidentifiedImageError, ValueError):
					unreadable += 1
					reasons.append("unreadable image or decoding failure")
			if not decode_valid and file_size:
				reasons.append("nonfinite or invalid pixel data")

		dimension_valid = width == EXPECTED_WIDTH and height == EXPECTED_HEIGHT
		channel_valid = channels == EXPECTED_CHANNELS
		if width is not None:
			dimensions[f"{width}x{height}x{channels}"] += 1
		if not dimension_valid and image_path is not None:
			invalid_dimensions += 1
			reasons.append("unexpected image dimensions")
		if not channel_valid and image_path is not None:
			invalid_channels += 1
			reasons.append("unexpected channel count")
		if noise_flag:
			noise_flags += 1
			flag_reasons.append("noise indicator exceeded threshold")
		if blur_flag:
			blur_flags += 1
			flag_reasons.append("Laplacian variance below blur flag threshold")
		if label:
			class_distribution[label] += 1

		records.append(
			{
				"image_id": image_id,
				"filename": filename,
				"label": label,
				"status": "REJECTED" if reasons else "FLAGGED" if flag_reasons else "ACCEPTED",
				"width": width,
				"height": height,
				"channels": channels,
				"file_size_bytes": file_size,
				"decode_valid": decode_valid,
				"label_valid": label_valid,
				"filename_valid": filename_valid,
				"dimension_valid": dimension_valid,
				"noise_score": noise_score,
				"noise_flag": noise_flag,
				"blur_score": blur_score,
				"blur_flag": blur_flag,
				"occlusion_policy": "retain legitimate occlusion; no automated rejection",
				"rejection_reason": "; ".join(reasons),
				"flag_reason": "; ".join(flag_reasons),
			}
		)

	for record in records:
		if seen_ids[record["image_id"]] > 1 or seen_filenames[record["filename"]] > 1:
			duplicate_count += 1
			record["status"] = "REJECTED"
			suffix = "duplicate image identifier or filename"
			record["rejection_reason"] = f"{record['rejection_reason']}; {suffix}".strip("; ")

	rejected = sum(record["status"] == "REJECTED" for record in records)
	flagged = sum(record["status"] == "FLAGGED" for record in records)
	accepted = sum(record["status"] == "ACCEPTED" for record in records)
	summary = {
		"training_records": len(labels),
		"training_images": len(paths),
		"class_distribution": dict(sorted(class_distribution.items())),
		"actual_dimensions_found": dict(sorted(dimensions.items())),
		"accepted_count": accepted,
		"flagged_count": flagged,
		"rejected_count": rejected,
		"missing_image_count": missing_images,
		"missing_label_count": sum(not str(value).strip() for value in labels["label"]),
		"duplicate_count": duplicate_count,
		"unreadable_image_count": unreadable,
		"invalid_dimension_count": invalid_dimensions,
		"invalid_channel_count": invalid_channels,
		"invalid_label_count": invalid_labels,
		"unusual_filename_count": unusual_names,
		"noise_flag_count": noise_flags,
		"blur_flag_count": blur_flags,
	}
	return records, summary


def write_reports(records: list[dict[str, Any]], summary: dict[str, Any], root: Path, test_count: int, cifar10c: dict[str, Any]) -> None:
	reports = root / "reports"
	reports.mkdir(exist_ok=True)
	csv_path = reports / "cleaning_report.csv"
	json_path = reports / "dataset_summary.json"
	try:
		with csv_path.open("w", newline="", encoding="utf-8") as output:
			writer = csv.DictWriter(output, fieldnames=list(records[0]))
			writer.writeheader()
			writer.writerows(records)
		output_summary = {
			"dataset_name": "CIFAR-10",
			"audit_timestamp": datetime.now(timezone.utc).isoformat(),
			"source_archive": "data/raw/cifar-10.zip",
			"test_images_if_available": test_count,
			"class_count": len(summary["class_distribution"]),
			"class_names": sorted(summary["class_distribution"]),
			"expected_width": EXPECTED_WIDTH,
			"expected_height": EXPECTED_HEIGHT,
			"expected_channels": EXPECTED_CHANNELS,
			"planned_training_width": PLANNED_WIDTH,
			"planned_training_height": PLANNED_HEIGHT,
			"planned_training_channels": PLANNED_CHANNELS,
			"noise_methodology": "Noise was flagged, not rejected, using the standard deviation of the high-frequency residual from a 3x3 local mean filter; threshold > 18.0 pixel levels.",
			"blur_methodology": "Blurriness was flagged, not rejected, using variance of a 3x3 Laplacian; threshold < 8.0.",
			"occlusion_policy": "Occlusion can be legitimate variation; no automated occlusion rejection is performed, and objective integrity checks remain the basis for rejection.",
			"cifar10c_policy": cifar10c["policy"],
			"source_resolution_policy": "Source images remain 32 x 32 x 3 RGB during auditing and storage; 224 x 224 x 3 is planned for later ResNet50 preprocessing, without creating additional source detail.",
			**summary,
			"cifar10c_archive": cifar10c,
		}
		json_path.write_text(json.dumps(output_summary, indent=2, sort_keys=True), encoding="utf-8")
	except OSError as exc:
		fail(f"Could not write audit reports: {exc}")


def main() -> None:
	root = project_root()
	raw = root / "data" / "raw"
	extraction_root = root / "extracted" / "cifar10_audit"
	train_root, labels_csv, test_count = extract_cifar10(raw / "cifar-10.zip", extraction_root)
	labels = load_labels(labels_csv)
	records, summary = audit_records(labels, train_root)
	if not records or summary["training_images"] == 0:
		fail("No labeled training images were discovered.")
	cifar10c = inspect_cifar10c(raw / "CIFAR-10-C.tar")
	write_reports(records, summary, root, test_count, cifar10c)
	print("CIFAR-10 DATA AUDIT COMPLETE")
	print(f"Training records: {summary['training_records']}")
	print(f"Images inspected: {summary['training_images']}")
	print(f"Accepted: {summary['accepted_count']}")
	print(f"Flagged: {summary['flagged_count']}")
	print(f"Rejected: {summary['rejected_count']}")
	print(f"Classes: {len(summary['class_distribution'])}")
	print("Source resolution: 32 x 32 x 3")
	print("Planned ResNet50 resolution: 224 x 224 x 3")
	print("Cleaning report: reports/cleaning_report.csv")
	print("Dataset summary: reports/dataset_summary.json")


if __name__ == "__main__":
	main()
