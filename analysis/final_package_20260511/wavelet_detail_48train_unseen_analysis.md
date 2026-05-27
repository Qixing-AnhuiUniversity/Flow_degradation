# Wavelet-Detail Supervised Attribution Head with 48 Training Injections and Unseen Injections

This experiment trains the attribution head with 48 synthetic anomaly variants, with 16 variants for each short-, middle-, and long-scale class. Two test protocols are used: 

1. `seen_48_eval_windows`: the same 48 injection morphologies, injected into independent evaluation windows, used to test whether the attribution head can learn the training library. 
2. `unseen_18_generalization`: 18 injection morphologies never seen during training, with 6 variants per scale, used to evaluate generalization. 

## Results for the 48 Seen Injection Variants on Independent Windows

- Mean overall accuracy: 91.97%; median: 93.11%; mean Macro-F1: 0.9196. 
- Mean short-/middle-/long-scale accuracy: 97.74% / 86.65% / 91.53%. 

| Dataset | Short | Middle | Long | Overall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Algae Raceway | 99.1% | 88.9% | 92.6% | 93.5% | 0.935 |
| Composite Laminate Fatigue | 99.4% | 95.3% | 94.2% | 96.3% | 0.963 |
| NASA Milling | 99.8% | 92.4% | 94.0% | 95.4% | 0.954 |
| IMS Bearings | 97.6% | 72.3% | 82.4% | 84.1% | 0.841 |
| NASA Battery | 99.2% | 92.9% | 94.3% | 95.4% | 0.954 |
| C-MAPSS FD001 | 99.4% | 88.1% | 89.1% | 92.2% | 0.922 |
| C-MAPSS FD002 | 93.2% | 72.2% | 88.9% | 84.8% | 0.847 |
| C-MAPSS FD003 | 98.9% | 88.4% | 90.8% | 92.7% | 0.927 |
| C-MAPSS FD004 | 93.1% | 73.3% | 89.3% | 85.2% | 0.851 |
| IGBT Accelerated Aging | 97.5% | 86.6% | 91.2% | 91.8% | 0.918 |
| Randomized Battery | 99.8% | 93.7% | 96.2% | 96.5% | 0.965 |
| Capacitor Electrical Stress | 95.8% | 91.7% | 95.6% | 94.4% | 0.944 |
| MOSFET Thermal Aging | 97.6% | 93.0% | 93.7% | 94.8% | 0.948 |
| HIRF Battery | 99.5% | 94.7% | 93.5% | 95.9% | 0.959 |
| N-CMAPSS | 99.1% | 94.8% | 94.3% | 96.0% | 0.961 |
| PHM08 FD001 | 99.4% | 88.1% | 89.1% | 92.2% | 0.922 |
| PHM08 FD002 | 93.2% | 72.2% | 88.9% | 84.8% | 0.847 |
| PHM08 FD003 | 98.9% | 88.4% | 90.8% | 92.7% | 0.927 |
| PHM08 FD004 | 93.1% | 73.3% | 89.3% | 85.2% | 0.851 |
| FEMTO Bearing | 99.6% | 78.9% | 87.1% | 88.5% | 0.885 |
| Capacitor Electrical Stress-2 | 99.7% | 90.9% | 96.4% | 95.7% | 0.957 |
| Small Satellite Power | 99.5% | 92.9% | 93.2% | 95.2% | 0.952 |
| Aluminum Lap Joint | 93.8% | 85.4% | 88.2% | 89.1% | 0.892 |
| Battery ALT | 99.6% | 91.4% | 93.9% | 95.0% | 0.950 |

## Generalization Results on 18 Unseen Injection Variants

- Mean overall accuracy: 91.43%; median: 94.10%; mean Macro-F1: 0.9137. 
- Mean short-/middle-/long-scale accuracy: 97.82% / 81.66% / 94.81%. 

| Dataset | Short | Middle | Long | Overall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Algae Raceway | 100.0% | 85.7% | 97.6% | 94.4% | 0.944 |
| Composite Laminate Fatigue | 97.9% | 87.6% | 100.0% | 95.2% | 0.952 |
| NASA Milling | 100.0% | 84.0% | 99.8% | 94.6% | 0.946 |
| IMS Bearings | 96.7% | 56.3% | 75.4% | 76.1% | 0.760 |
| NASA Battery | 99.9% | 95.6% | 99.7% | 98.4% | 0.984 |
| C-MAPSS FD001 | 100.0% | 80.1% | 99.7% | 93.3% | 0.932 |
| C-MAPSS FD002 | 91.8% | 72.0% | 91.7% | 85.2% | 0.851 |
| C-MAPSS FD003 | 100.0% | 82.9% | 99.9% | 94.3% | 0.942 |
| C-MAPSS FD004 | 94.1% | 75.0% | 92.4% | 87.2% | 0.870 |
| IGBT Accelerated Aging | 94.2% | 82.5% | 96.7% | 91.1% | 0.911 |
| Randomized Battery | 99.8% | 92.2% | 98.4% | 96.8% | 0.968 |
| Capacitor Electrical Stress | 95.3% | 97.7% | 92.3% | 95.1% | 0.952 |
| MOSFET Thermal Aging | 95.7% | 98.4% | 97.3% | 97.1% | 0.971 |
| HIRF Battery | 99.9% | 84.1% | 100.0% | 94.6% | 0.946 |
| N-CMAPSS | 100.0% | 83.5% | 100.0% | 94.5% | 0.945 |
| PHM08 FD001 | 100.0% | 80.1% | 99.7% | 93.3% | 0.932 |
| PHM08 FD002 | 91.8% | 72.0% | 91.7% | 85.2% | 0.851 |
| PHM08 FD003 | 100.0% | 82.9% | 99.9% | 94.3% | 0.942 |
| PHM08 FD004 | 94.1% | 75.0% | 92.4% | 87.2% | 0.870 |
| FEMTO Bearing | 99.9% | 67.9% | 89.7% | 85.8% | 0.856 |
| Capacitor Electrical Stress-2 | 98.6% | 88.9% | 83.3% | 90.3% | 0.903 |
| Small Satellite Power | 100.0% | 85.2% | 100.0% | 95.1% | 0.950 |
| Aluminum Lap Joint | 98.1% | 68.5% | 77.8% | 81.5% | 0.813 |
| Battery ALT | 100.0% | 81.8% | 100.0% | 93.9% | 0.939 |

## Files

- Overall result: `runs/wavelet_detail_supervised_attribution_48train_unseen_20260511/overall_scale_attribution_metrics.csv`
- Variant-level result: `runs/wavelet_detail_supervised_attribution_48train_unseen_20260511/variant_scale_attribution_metrics.csv`
- Long-form confusion matrix: `runs/wavelet_detail_supervised_attribution_48train_unseen_20260511/confusion_counts.csv`
- Figure directory: `runs/wavelet_detail_supervised_attribution_48train_unseen_20260511/figures`

## Interpretation of Conclusions

- High `seen_48_eval_windows` accuracy indicates that the attribution head has enough capacity to learn short/middle/long-scale patterns from wavelet/detail code-length features.
- If `unseen_18_generalization` drops noticeably, the attribution head still depends on the injected waveform families; this is the more conservative generalization result that should be reported in the paper.
- A rigorous statement is that multi-scale Glow/wavelet code lengths provide scale-wise evidence, and after calibration with diverse synthetic injections, the supervised attribution head can estimate the dominant time scale of unknown anomalies.