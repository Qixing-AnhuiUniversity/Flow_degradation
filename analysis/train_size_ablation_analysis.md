# Training-Injection-Size Ablation for the Wavelet-Detail Supervised Attribution Head

The numbers of training injection variants are 12, 24, 36, 72, and 96. Each setting keeps the number of short-, middle-, and long-scale variants balanced. Testing uses the same set of 18 injection variants not seen during training.

## Average Results

### Unseen-Injection Generalization Results

| Training injections | Short | Middle | Long | Overall | Macro-F1 |
|---:|---:|---:|---:|---:|---:|
| 12 | 96.52% | 42.59% | 72.00% | 70.37% | 0.6482 |
| 24 | 96.98% | 58.19% | 90.91% | 82.03% | 0.8107 |
| 36 | 97.94% | 88.82% | 80.71% | 89.16% | 0.8912 |
| 72 | 98.15% | 83.67% | 91.72% | 91.18% | 0.9116 |
| 96 | 97.91% | 83.86% | 93.06% | 91.61% | 0.9159 |

### Seen-Injection Results on Independent Windows

| Training injections | Short | Middle | Long | Overall | Macro-F1 |
|---:|---:|---:|---:|---:|---:|
| 12 | 97.08% | 98.29% | 99.86% | 98.41% | 0.9840 |
| 24 | 97.70% | 97.23% | 99.30% | 98.08% | 0.9807 |
| 36 | 97.96% | 96.12% | 98.99% | 97.69% | 0.9769 |
| 72 | 98.01% | 88.36% | 93.39% | 93.25% | 0.9325 |
| 96 | 98.12% | 85.86% | 91.61% | 91.86% | 0.9186 |

## Per-Data-Set Overall Accuracy on Unseen Injections

| Dataset | 12 | 24 | 36 | 72 | 96 |
|---|---:|---:|---:|---:|---:|
| Algae Raceway | 72.2% | 90.6% | 94.7% | 95.4% | 95.1% |
| Aluminum Lap Joint | 71.6% | 66.7% | 74.7% | 80.2% | 80.9% |
| Battery ALT | 72.2% | 88.0% | 95.7% | 94.1% | 94.1% |
| C-MAPSS FD001 | 66.0% | 77.0% | 85.6% | 94.6% | 95.1% |
| C-MAPSS FD002 | 71.6% | 80.6% | 84.0% | 84.8% | 85.3% |
| C-MAPSS FD003 | 65.0% | 77.7% | 85.0% | 95.4% | 96.2% |
| C-MAPSS FD004 | 71.4% | 83.3% | 86.0% | 87.0% | 86.8% |
| Capacitor Electrical Stress | 72.5% | 93.5% | 95.9% | 94.4% | 94.6% |
| Capacitor Electrical Stress-2 | 72.2% | 77.8% | 90.7% | 91.0% | 91.4% |
| Composite Laminate Fatigue | 69.4% | 76.1% | 85.2% | 90.7% | 92.1% |
| FEMTO Bearing | 66.9% | 76.6% | 79.7% | 81.4% | 82.0% |
| HIRF Battery | 72.2% | 93.8% | 99.3% | 94.4% | 94.4% |
| IGBT Accelerated Aging | 71.4% | 72.5% | 86.1% | 88.6% | 94.4% |
| IMS Bearings | 64.2% | 70.0% | 73.6% | 74.5% | 75.1% |
| MOSFET Thermal Aging | 73.8% | 97.2% | 97.9% | 98.0% | 97.7% |
| N-CMAPSS | 72.4% | 95.3% | 98.3% | 94.8% | 94.4% |
| NASA Battery | 72.3% | 95.6% | 95.2% | 98.9% | 98.2% |
| NASA Milling | 73.1% | 77.5% | 94.8% | 95.0% | 94.6% |
| PHM08 FD001 | 66.0% | 77.0% | 85.6% | 94.6% | 95.1% |
| PHM08 FD002 | 71.6% | 80.6% | 84.0% | 84.8% | 85.3% |
| PHM08 FD003 | 65.0% | 77.7% | 85.0% | 95.4% | 96.2% |
| PHM08 FD004 | 71.4% | 83.3% | 86.0% | 87.0% | 86.8% |
| Randomized Battery | 72.2% | 77.4% | 98.1% | 97.9% | 97.3% |
| Small Satellite Power | 72.2% | 83.1% | 98.6% | 95.2% | 95.2% |

## Files

- Overall result: `runs/wavelet_detail_attribution_train_size_ablation_20260511/overall_scale_attribution_metrics.csv`
- Variant-level result: `runs/wavelet_detail_attribution_train_size_ablation_20260511/variant_scale_attribution_metrics.csv`
- Mean result by training-library size: `runs/wavelet_detail_attribution_train_size_ablation_20260511/mean_metrics_by_train_size.csv`
- Long-form confusion matrix: `runs/wavelet_detail_attribution_train_size_ablation_20260511/confusion_counts.csv`
- Figure directory: `runs/wavelet_detail_attribution_train_size_ablation_20260511/figures`