<strong> **DO NOT DISTRIBUTE OR PUBLICLY POST SOLUTIONS TO THESE LABS. MAKE ALL FORKS OF THIS REPOSITORY WITH SOLUTION CODE PRIVATE. PLEASE REFER TO THE STUDENT CODE OF CONDUCT AND ETHICAL EXPECTATIONS FOR COLLEGE OF INFORMATION TECHNOLOGY STUDENTS FOR SPECIFICS. ** </strong>

# WESTERN GOVERNORS UNIVERSITY

## D802 - DEEP LEARNING

Welcome to D802 Deep Learning!

For specific task instructions and requirements for this assessment, please refer to the course page.

## Project Purpose

This repository contains the WGU D802 Deep Learning Task 2 CIFAR-10 data audit,
preprocessing design, deterministic split preparation, and prepared dataset
verification work. The implementation is the technical source of truth for the
Task 2 report.

## Environment Setup

From the repository root, create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The local raw WGU archives are intentionally ignored by Git because of their
size. The expected local files are:

```text
data/raw/cifar-10.zip
data/raw/CIFAR-10-C.tar
```

## Reproducible Workflow

Run the audit to regenerate:

```powershell
python src/audit_data.py
```

Outputs:

```text
reports/cleaning_report.csv
reports/dataset_summary.json
```

Generate deterministic stratified assignments and preprocessing configuration:

```powershell
python src/prepare_data.py
```

Outputs:

```text
reports/split_assignments.csv
reports/split_summary.csv
```

Build and verify the prepared Requirement C dataset:

```powershell
python src/verify_prepared_data.py
```

Expected result:

```text
PREPARED DATASET VERIFICATION PASSED
```

Prepared artifacts:

```text
prepared/cifar10_prepared.zip
prepared/prepared_dataset_manifest.csv
prepared/cifar10_prepared.sha256
```

The prepared ZIP is tracked through Git LFS. It contains the original 32 x 32
RGB images assigned to the train, validation, and test splits. Resizing to
224 x 224 and training augmentation are dynamic operations and are not stored
as permanent image copies.

## CIFAR-10-C

CIFAR-10-C is preserved separately as an intentional corruption robustness
benchmark. It is not part of normal supervised training preparation and is not
cleaned or modified by the Task 2 pipeline.