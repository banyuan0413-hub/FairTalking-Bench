# FairTalking-Bench
<<<<<<< HEAD
official implement of FairTalking-Bench for NeurIPS 2026
=======

This repository currently provides **anonymized training, testing, and evaluation code** for four deepfake detectors used in FairTalking-Bench:

| Detector | Directory | Type |
|----------|-----------|------|
| Xception | `Xception+FTCN/` | Frame-level |
| FTCN | `Xception+FTCN/` | Video-level |
| ForensicsAdapter | `ForensicsAdapter/` | Frame-level |
| TALL | `TALL4Deepfake/` | Video-level |

> **Note:** This release contains code only (no datasets, pretrained weights, or experiment logs). Please prepare your own data paths and checkpoints before running.

## Repository Structure

```
FairTalking-Bench/
├── Xception+FTCN/        # Xception & FTCN (shared training framework)
├── ForensicsAdapter/     # ForensicsAdapter
└── TALL4Deepfake/        # TALL
```

---

## 1. Xception & FTCN (`Xception+FTCN/`)

Shared codebase with detector-specific configs.

### Configs
- Xception: `config/detector/xception.yaml`
- FTCN: `config/detector/ftcn.yaml`
- Global train/test: `config/train_config.yaml`, `config/test_config.yaml`

Please update dataset paths in the YAML files (e.g., `rgb_dir`, `dataset_json_folder`, `log_dir`) before running.

### Training
```bash
cd Xception+FTCN

# Xception
python train.py --detector_path ./config/detector/xception.yaml

# FTCN
python train.py --detector_path ./config/detector/ftcn.yaml
```

### Testing
```bash
python test.py --detector_path ./config/detector/xception.yaml --weights_path /path/to/ckpt.pth
python test.py --detector_path ./config/detector/ftcn.yaml --weights_path /path/to/ckpt.pth

# Single-method / subset testing
python test_single.py --detector_path ./config/detector/xception.yaml --weights_path /path/to/ckpt.pth
```

### Evaluation
```bash
# Cross testing + evaluation
python cross_test_and_eval.py

# Batch evaluation
python batch_eval_from_list.py
python batch_eval_for_imbalanced.py
python batch_eval_with_bootstrap.py
```

---

## 2. ForensicsAdapter (`ForensicsAdapter/`)

### Configs
- Train: `config/train.yaml`
- Test: `config/test.yaml`

Update `dataset_json_folder`, `log_dir`, and related paths before running.

### Training
```bash
cd ForensicsAdapter
python train.py --config_path ./config/train.yaml
```

### Testing
```bash
python test.py --detector_path ./config/test.yaml --weights_path /path/to/ckpt.pth
python test_v2.py --detector_path ./config/test.yaml --weights_path /path/to/ckpt.pth
```

### Evaluation / Complexity Analysis
```bash
python calculate_and_save_complexity.py
python calculate_and_save_complexityv2.py
python calculate_complexity_for_test.py
```

Optional dependency install:
```bash
bash install.sh
```

---

## 3. TALL (`TALL4Deepfake/`)

### Setup
```bash
cd TALL4Deepfake
pip install -r requirements.txt
```

Set dataset paths via CLI arguments (`--data_dir`, `--data_txt_dir`) or replace placeholders such as `##path_for_dataset##`.

### Training
```bash
CUDA_VISIBLE_DEVICES=0 python main.py --dataset DeepDiffusion \
  --input-size 112 --num_clips 8 --output_dir ./output \
  --opt adamw --lr 1.5e-5 --epochs 60 --sched cosine \
  --duration 4 --batch-size 4 --thumbnail_rows 2 \
  --disable_scaleup --pretrained --warmup-epochs 10 \
  --no-amp --model TALL_SWIN --hpe_to_token \
  --data_dir /path/to/dataset --data_txt_dir /path/to/list_txt
```

### Testing / Evaluation
```bash
CUDA_VISIBLE_DEVICES=0 python test.py --dataset DeepDiffusion \
  --input_size 112 --duration 4 --batch-size 4 --thumbnail_rows 2 \
  --disable_scaleup --pretrained --no-amp --model TALL_SWIN \
  --hpe_to_token --initial_checkpoint /path/to/ckpt.pth \
  --eval --num_crops 1 --num_clips 8 \
  --data_dir /path/to/dataset --data_txt_dir /path/to/list_txt
```

Utility scripts for split generation are under `datasets/` and the repository root (e.g., `make_method_shift_splits.py`, `make_train_txt_final.py`).

---

## License & Anonymity

All author-identifying information has been anonymized for double-blind review. Please cite the corresponding original detector papers if you use these implementations.
>>>>>>> 32580fa (重构目录结构，更新训练及测试代码)
