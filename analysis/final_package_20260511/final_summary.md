# Final Summary of the Multi-Time-Scale Glow Equipment State Monitoring Package

This folder summarizes the main completed materials: raw-window adaptation for all data sets, anomaly detection, multi-time-scale anomaly attribution, 48-variant injection training with unseen-injection generalization tests, and train-injection-size ablations using 12/24/36/72/96 variants.

## Directory Structure

- `code/`: Complete code for loading all adapted data sets and running training, evaluation, visualization, and injection ablations. 
- `numeric_results/`: All key CSV tables, including anomaly detection, direct scale localization, 48-injection generalization, and training-injection-size ablations. 
- `visualizations/`: All latest visualization figures, including anomaly-detection scatter plots, score histograms, scale-localization figures, and injection-attribution heatmaps. 
- `anomaly_detection_epoch1000_runs/`: Complete anomaly-detection run folders for 24 data sets, including checkpoints, `train_log.csv`, `final_metrics.json`, anomaly-score CSV files, and original diagnostic figures. 
- `reverification_20260511/`: Complete re-verification results. This folder contains the 24-dataset anomaly-detection results rerun on two GPUs, regenerated reports/visualizations, rerun 48-injection attribution experiments, and training-injection-size ablations. 
- `analysis/`: Analysis reports, including this overview and the original experiment-level reports. 

## Covered Data Sets

The current release covers 24 evaluable data sets, including C-MAPSS/PHM08, N-CMAPSS, IMS/FEMTO Bearings, NASA Milling, NASA Battery, Randomized Battery, Capacitor, MOSFET, IGBT, Composites, Algae, HIRF Battery, Satellite Power, Aluminum Lap Joint, and Battery ALT.

## Overall Anomaly-Detection Results

- 1000-epoch/step verification: complete anomaly-detection run folders are available for 24 data sets. For all folders with `train_log.csv`, the final `global_step` is 1000. The default main-training arguments are `--epochs 1000 --iter 1000`.
- Mean ROC-AUC: 0.9144. 
- Mean F1: 0.8366, median F1: 0.9583. 
- Number of tasks with ROC-AUC >= 0.95: 19/24. 
- Anomaly detection is performed by the multi-scale Glow / wavelet-detail code-length anomaly score. A longer code length means that the window is harder to compress under the normal distribution and is therefore more likely to be anomalous.

### Relatively Weak Anomaly-Detection Data Sets
| Dataset | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| Aluminum Lap Joint | 0.4352 | 0.0000 | 0.0000 | 0.0000 |
| Battery ALT | 0.5530 | 0.0345 | 0.5000 | 0.0179 |
| NASA Battery | 0.5589 | 0.2996 | 0.5000 | 0.2139 |
| FEMTO Bearing | 0.6874 | 0.6513 | 0.7299 | 0.5880 |
| NASA Milling | 0.7466 | 0.7154 | 0.6884 | 0.7446 |

## 48 Training Injections and Unseen-Injection Generalization

In the 48-injection experiment, training uses 16 synthetic variants for each short-, middle-, and long-scale anomaly class. Testing uses 18 unseen variants, with 6 variants for each class.

- Mean overall scale-localization accuracy on unseen injections: 91.43%. 
- Mean Macro-F1 on unseen injections: 0.9137. 
- Mean short-/middle-/long-scale accuracy: 97.82% / 81.66% / 94.81%. 

## Training-Injection-Size Ablation

The ablation fixes the same unseen test-injection set and changes only the size of the training-injection library. The results show that more diverse training variants make unseen-anomaly time-scale attribution more stable, with performance saturating around 72 to 96 variants.

| Training injections | Short | Middle | Long | Overall | Macro-F1 |
|---:|---:|---:|---:|---:|---:|
| 12 | 96.52% | 42.59% | 72.00% | 70.37% | 0.6482 |
| 24 | 96.98% | 58.19% | 90.91% | 82.03% | 0.8107 |
| 36 | 97.94% | 88.82% | 80.71% | 89.16% | 0.8912 |
| 72 | 98.15% | 83.67% | 91.72% | 91.18% | 0.9116 |
| 96 | 97.91% | 83.86% | 93.06% | 91.61% | 0.9159 |

### Weak Data Sets with 96 Training Injections
| Dataset | Short | Middle | Long | Overall |
|---|---|---|---|---|
| IMS Bearings | 96.56% | 58.76% | 69.98% | 75.10% |
| Aluminum Lap Joint | 98.15% | 72.22% | 72.22% | 80.86% |
| FEMTO Bearing | 99.85% | 69.21% | 77.01% | 82.02% |
| C-MAPSS FD002 | 91.72% | 74.60% | 89.57% | 85.30% |
| PHM08 FD002 | 91.72% | 74.60% | 89.57% | 85.30% |
| PHM08 FD004 | 94.37% | 76.59% | 89.54% | 86.84% |

## Method Scope and Limitations

Conservative conclusion supported by the experiments: 

> The proposed multi-time-scale Glow monitoring framework can output an overall anomaly score and estimate the dominant anomaly time scale through a supervised wavelet-detail attribution head. Multi-variant injection ablations show that this attribution head generalizes well to anomaly morphologies not seen during training.

Overstatements to avoid: 

- Do not claim that all real faults have ground-truth short/middle/long labels or have been fully validated. The current time-scale localization is mainly validated through controlled multi-variant synthetic-injection protocols.
- Do not simply state that the Glow block with the largest code length is always the anomaly time scale. A more accurate statement is that multi-scale code lengths provide scale-wise evidence, and the supervised attribution head learns the mapping between this evidence and the anomaly time scale.

## Recommended Paper Wording

The paper should focus on multi-time-scale equipment state monitoring. In this formulation, state monitoring has two functions: anomaly detection and anomaly time-scale attribution. Anomaly detection determines whether the state deviates from the normal distribution, while time-scale attribution determines whether the anomaly is closer to a short-time disturbance, a middle-scale drift, or a long-term degradation trend.

## Key File Index

- Core summary table: `numeric_results/core_detection_and_scale_attribution_summary.csv`
- 1000-run anomaly-detection verification table: `numeric_results/epoch1000_anomaly_detection_run_verification.csv`
- Full anomaly-detection table: `numeric_results/comprehensive_all_anomaly_detection_metrics.csv`
- Full 48-injection generalization table: `numeric_results/attr48_overall_scale_attribution_metrics.csv`
- Full injection-size ablation table: `numeric_results/ablation_overall_scale_attribution_metrics.csv`
- Anomaly-detection scatter-plot directory: `visualizations/anomaly_detection_scatter/`
- Complete anomaly-detection run directory for each data set: `anomaly_detection_epoch1000_runs/`
- Rerun and verification report: `reverification_20260511/reverification_summary.md`
- 48-injection generalization figure directory: `visualizations/wavelet_48train_unseen/`
- Injection-size ablation figure directory: `visualizations/train_size_ablation/`
