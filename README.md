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

## Task 3: Deep Learning Model

Task 3 consumes the immutable `prepared/cifar10_prepared.zip` artifact created
in Task 2. The implementation uses the exact 40,000/5,000/5,000 labeled
train/validation/test splits, ten CIFAR-10 classes, and seed 42. It dynamically
resizes 32 x 32 RGB images to 224 x 224 and applies the official ResNet50
preprocessing function. Training-only augmentation uses horizontal flipping,
rotation, translation, zoom, and contrast changes; validation and test data are
never augmented.

The model is an ImageNet-pretrained ResNet50 with a frozen convolutional
backbone, global average pooling, a compact dense/dropout classification head,
and a ten-unit softmax output. Reusable implementation functions are in
`src/task3_model.py`; the end-to-end notebook is
`notebooks/D802_Task3_Deep_Learning_Model.ipynb`.

From the repository root, install the declared environment and launch Jupyter:

```powershell
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook
```

Run the notebook from its first cell through its last cell. It validates the
prepared ZIP before extraction, writes temporary extracted images under the
ignored `data/task3_extracted/` directory, trains a baseline, performs a small
KerasTuner random search, trains the selected model on the full training split,
and evaluates only after model selection on the untouched test split.

Task 3 outputs are written to `reports/task3/`, including dataset validation,
model summary, histories, plots, tuning results, metrics, classification
reports, confusion matrices, and model comparison. Best models are saved under
`models/` as `.keras` files. ResNet50 is computationally expensive; CPU runs
may take substantially longer than GPU runs. The notebook records Python,
TensorFlow, Keras, NumPy, scikit-learn, and accelerator information.