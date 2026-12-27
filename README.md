# CAPA-RS

Candidate-Aware Paired Abstention with Readout Calibration (CAPA-RS) for remote sensing
scene classification, comprising In-Vocabulary Explicit Abstention (IVEA), Class-Masked
Paired Calibration (CMPC), and Multi-Evidence Abstention Arbitration (MEAA). This
repository contains a compact inference and calibration subset.

## Contents

- `src/model.py`: frozen backbone wrapper and answer-slot feature extraction
- `src/head.py`: candidate readout, abstention slot, and low-rank output residual
- `src/meaa.py`: multi-evidence arbitration rules
- `src/metrics.py`: open-set metrics
- `train.py`: training entry point for the UCM benchmark
- `evaluate.py`: evaluation entry point for AID, UCM, and NWPU-RESISC45

## Setup

```
pip install -r requirements.txt
```

The code expects a locally available adapted backbone checkpoint and dataset files.
Paths are supplied through command-line arguments. No model weights or datasets are
included in this repository.

## Training

```
python train.py --config configs/ucm.json --checkpoint /path/to/backbone --out runs/ucm
```

## Evaluation

```
python evaluate.py --dataset ucm --checkpoint /path/to/backbone \
    --head runs/ucm/head.pt --classes data/ucm/classes.json \
    --seen data/ucm/seen.json --test-split data/ucm/test.txt \
    --train-split data/ucm/train.txt --out results/ucm
```

Supported `--dataset` values: `aid`, `ucm`, `nwpu`.
