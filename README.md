# Multi-scale Conditional Normalizing Flow for Industrial Degradation Anomaly Detection

This folder is an open-source release package for the paper:

**Industrial Equipment Degradation Anomaly Detection Based on Multi-scale Conditional Normalizing Flow**

The package contains the final manuscript files, source code, per-dataset training scripts, numeric results, trained checkpoints, visualization figures, baseline results, and analysis reports used for the final paper.

## Directory Layout

```text
paper/
  _health5.tex, _health5.pdf                         Final manuscript provided by the authors
  experiment_section_topconf_ablation_revised.tex    Experiment section with added ablations/baselines

code/
  core/                                              Main implementation and figure/evaluation scripts
  per_dataset_code/                                  One runnable training folder per PHM task
  supplemental_experiments/                          Baselines, ablations, and sensitivity experiments
  algorithm_code_multiscale_conditional_glow/        Compact algorithm code snapshot

results/
  anomaly_detection_epoch1000/training_results/      24-task 1000-epoch/step anomaly-detection outputs
  scale_attribution_48train_12unseen/                48/12 time-scale attribution experiment
  strong_temporal_baselines/                         OmniAnomaly/USAD/TranAD/etc. baseline comparison
  numeric_results_20260511/                          Earlier consolidated numeric result tables

figures/
  paper_style_score_scatter/                         Paper-style anomaly detection scatter plots
  for_paper_figure/                                  Figures referenced by the paper draft

analysis/
  Chinese and English analysis reports, result summaries, and ablation reports

metadata/
  file_manifest.tsv                                  Complete file list and file sizes
  anomaly_detection_summary_24tasks.csv              Compact 24-task detection summary
```

## Main Entry Points

- `code/core/train_phm_raw_window_glow_anomaly.py`: main raw-window Haar multi-scale conditional Glow anomaly-detection training script.
- `code/core/model_c_z.py`: conditional Glow model with 1D Haar squeeze.
- `code/per_dataset_code/*/run_epoch1000.sh`: per-dataset reproduction scripts used for the 1000-run outputs.
- `code/supplemental_experiments/run_strong_temporal_baselines_and_squeeze_ablation.py`: strong temporal baselines and standard-vs-Haar squeeze ablation.
- `results/anomaly_detection_epoch1000/training_results/*/final_metrics.json`: final per-dataset detection metrics.
- `results/scale_attribution_48train_12unseen/wavelet_detail_48train_12unseen_full_input_analysis.md`: time-scale localization analysis.

## Important Notes

This release does **not** include the original raw PHM/NASA data archives. Those data sets are publicly distributed by their original owners and should be downloaded from the NASA Prognostics Data Repository / PHM data sources according to their own terms.

The folder includes trained checkpoints (`best_glow.pt`) and result CSV/PNG files. If you want a lighter code-only release, you can remove:

```text
results/anomaly_detection_epoch1000/training_results/*/best_glow.pt
```

## Results Included

- 24 public PHM tasks for degradation anomaly detection.
- 1000-epoch/step Haar multi-scale conditional Flow runs.
- Window-level metrics: ROC-AUC, PR-AUC, F1, precision, recall, accuracy, FAR, MAR.
- Per-window score CSV files, thresholds, validation scores, first-alarm summaries, and metadata.
- 48 seen + 12 unseen injected anomaly time-scale localization experiments.
- Strong time-series anomaly detection baselines: OmniAnomaly, USAD, TranAD, Anomaly Transformer, TimesNet/PatchTST-style, DAGMM, MSCRED-style, MTAD-GAT, GDN, THOC, and RealNVP Flow.
- Standard squeeze vs Haar squeeze ablation.

