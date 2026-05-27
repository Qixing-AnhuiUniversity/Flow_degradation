# Reproducibility Guide

## Environment

The experiments were run with Python, PyTorch, NumPy, Pandas, scikit-learn, SciPy, h5py, matplotlib, and tqdm. A minimal install is:

```bash
pip install torch numpy pandas scipy scikit-learn h5py matplotlib tqdm openpyxl
```

GPU is recommended for full 1000-epoch/step training.

## Data

Place the PHM/NASA data folders under the same layout expected by the training script:

```text
PHM/
  1. Algae Raceway/
  2. Composite Aging/
  ...
  17. Turbofan Engine Degradation Simulation Data Set 2/
```

For newly downloaded NASA PCoE data, the original experiments also used:

```text
/home/user/Downloads/PHM_PCoE_new_downloads_2026-05-11/
```

If your local paths differ, change `--phm_root`, `--new_pcoe_root`, and `--ncmapss_data_dir`.

## Reproducing Anomaly Detection

Run one dataset:

```bash
python code/core/train_phm_raw_window_glow_anomaly.py \
  --dataset ims \
  --epochs 1000 \
  --iter 1000 \
  --out_dir runs/reproduce_anomaly_detection
```

Run all supported datasets:

```bash
python code/core/train_phm_raw_window_glow_anomaly.py \
  --dataset all \
  --epochs 1000 \
  --iter 1000 \
  --out_dir runs/reproduce_anomaly_detection_all
```

Per-dataset scripts are available in:

```text
code/per_dataset_code/<dataset>/run_epoch1000.sh
```

## Reproducing Time-scale Localization

The 48-train / 12-unseen time-scale localization experiment is stored in:

```text
results/scale_attribution_48train_12unseen/
```

Use the scripts copied in:

```text
results/scale_attribution_48train_12unseen/code/
```

or the code snapshots in:

```text
code/core/
```

## Reproducing Strong Baselines and Squeeze Ablation

```bash
python code/supplemental_experiments/run_strong_temporal_baselines_and_squeeze_ablation.py \
  --datasets all \
  --epochs 8 \
  --max_train 512 \
  --max_val 256 \
  --max_eval 1024 \
  --seq_len 128 \
  --max_channels 24 \
  --pca_components 64
```

The existing run outputs are under:

```text
results/strong_temporal_baselines/
```

## Output Files

For every anomaly-detection dataset, the important files are:

```text
final_metrics.json       final detection metrics
eval_anomaly_scores.csv  per-window scores, labels, thresholds
val_normal_scores.csv    validation-normal scores
data_meta.json           dataset protocol and input metadata
train_log.csv            training log
best_glow.pt             trained checkpoint
*.png                    diagnostic figures
```

