# Anomaly Time-Scale Localization with 48 Training Injections and 12 Unseen Injections

This experiment reevaluates anomaly time-scale localization on the 24 data sets in `full_input_epoch1000_reaudit_20260513`.
The attribution head is trained with 48 synthetic injection variants, 16 each for short-, middle-, and long-scale anomalies. Testing uses 12 variants not seen during training, 4 per scale.

## Results for the 48 Seen Injection Variants on Independent Windows

- Mean overall accuracy: 91.30%; median: 91.45%; mean Macro-F1: 0.9131. 
- Mean short-/middle-/long-scale accuracy: 98.39% / 86.34% / 89.17%. 

| Dataset | Short | Middle | Long | Overall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Algae Raceway | 99.4% | 83.9% | 92.1% | 91.8% | 0.918 |
| Composite Laminate Fatigue | 99.7% | 89.3% | 94.9% | 94.6% | 0.946 |
| NASA Milling | 99.6% | 85.5% | 89.4% | 91.5% | 0.915 |
| IMS Bearings | 99.6% | 71.6% | 83.1% | 84.8% | 0.847 |
| NASA Battery | 99.8% | 100.0% | 100.0% | 99.9% | 0.999 |
| C-MAPSS FD001 | 99.6% | 84.6% | 84.1% | 89.5% | 0.895 |
| C-MAPSS FD002 | 94.4% | 75.3% | 85.8% | 85.2% | 0.852 |
| C-MAPSS FD003 | 98.4% | 99.1% | 81.2% | 92.9% | 0.929 |
| C-MAPSS FD004 | 94.6% | 75.8% | 85.9% | 85.5% | 0.855 |
| IGBT Accelerated Aging | 97.9% | 84.8% | 91.2% | 91.3% | 0.913 |
| Randomized Battery | 99.6% | 99.9% | 99.2% | 99.6% | 0.996 |
| Capacitor Electrical Stress | 97.8% | 81.6% | 87.7% | 89.0% | 0.890 |
| MOSFET Thermal Aging | 99.2% | 81.7% | 91.8% | 90.9% | 0.909 |
| HIRF Battery | 99.5% | 86.5% | 88.7% | 91.6% | 0.916 |
| N-CMAPSS | 98.8% | 94.1% | 93.9% | 95.6% | 0.956 |
| PHM08 FD001 | 99.6% | 84.6% | 84.1% | 89.5% | 0.895 |
| PHM08 FD002 | 94.4% | 75.3% | 85.8% | 85.2% | 0.852 |
| PHM08 FD003 | 98.4% | 99.1% | 81.2% | 92.9% | 0.929 |
| PHM08 FD004 | 94.6% | 75.8% | 85.9% | 85.5% | 0.855 |
| FEMTO Bearing | 99.9% | 72.2% | 83.5% | 85.2% | 0.852 |
| Capacitor Electrical Stress-2 | 99.2% | 80.5% | 94.5% | 91.4% | 0.914 |
| Small Satellite Power | 99.9% | 99.1% | 88.8% | 95.9% | 0.959 |
| Aluminum Lap Joint | 98.6% | 93.1% | 93.8% | 95.1% | 0.952 |
| Battery ALT | 98.9% | 99.0% | 93.3% | 97.1% | 0.971 |

## Generalization Results on 12 Unseen Injection Variants

- Mean overall accuracy: 84.19%; median: 85.07%; mean Macro-F1: 0.8394. 
- Mean short-/middle-/long-scale accuracy: 98.96% / 68.47% / 85.14%. 

| Dataset | Short | Middle | Long | Overall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Algae Raceway | 100.0% | 61.7% | 98.8% | 86.8% | 0.863 |
| Composite Laminate Fatigue | 100.0% | 87.3% | 97.9% | 95.1% | 0.951 |
| NASA Milling | 99.0% | 68.3% | 100.0% | 89.1% | 0.888 |
| IMS Bearings | 99.6% | 34.6% | 78.1% | 70.8% | 0.693 |
| NASA Battery | 100.0% | 75.0% | 75.0% | 83.3% | 0.833 |
| C-MAPSS FD001 | 100.0% | 62.9% | 100.0% | 87.6% | 0.872 |
| C-MAPSS FD002 | 95.8% | 55.8% | 81.0% | 77.6% | 0.774 |
| C-MAPSS FD003 | 100.0% | 99.2% | 72.3% | 90.5% | 0.903 |
| C-MAPSS FD004 | 96.0% | 54.6% | 77.7% | 76.1% | 0.760 |
| IGBT Accelerated Aging | 96.0% | 77.7% | 68.1% | 80.6% | 0.808 |
| Randomized Battery | 100.0% | 75.0% | 75.0% | 83.3% | 0.833 |
| Capacitor Electrical Stress | 97.5% | 84.0% | 100.0% | 93.8% | 0.938 |
| MOSFET Thermal Aging | 100.0% | 75.0% | 98.8% | 91.2% | 0.911 |
| HIRF Battery | 100.0% | 74.6% | 100.0% | 91.5% | 0.914 |
| N-CMAPSS | 99.4% | 75.6% | 99.6% | 91.5% | 0.914 |
| PHM08 FD001 | 100.0% | 62.9% | 100.0% | 87.6% | 0.872 |
| PHM08 FD002 | 95.8% | 55.8% | 81.0% | 77.6% | 0.774 |
| PHM08 FD003 | 100.0% | 99.2% | 72.3% | 90.5% | 0.903 |
| PHM08 FD004 | 96.0% | 54.6% | 77.7% | 76.1% | 0.760 |
| FEMTO Bearing | 99.8% | 31.7% | 73.8% | 68.4% | 0.670 |
| Capacitor Electrical Stress-2 | 100.0% | 54.2% | 72.9% | 75.7% | 0.755 |
| Small Satellite Power | 100.0% | 73.8% | 93.3% | 89.0% | 0.889 |
| Aluminum Lap Joint | 100.0% | 75.0% | 75.0% | 83.3% | 0.833 |
| Battery ALT | 100.0% | 75.0% | 75.0% | 83.3% | 0.833 |

## Files

- Overall result: `runs/full_input_epoch1000_reaudit_20260513/scale_attribution_48train_12unseen/overall_scale_attribution_metrics.csv`
- Variant-level result: `runs/full_input_epoch1000_reaudit_20260513/scale_attribution_48train_12unseen/variant_scale_attribution_metrics.csv`
- Long-form confusion matrix: `runs/full_input_epoch1000_reaudit_20260513/scale_attribution_48train_12unseen/confusion_counts.csv`
- Figure directory: `runs/full_input_epoch1000_reaudit_20260513/scale_attribution_48train_12unseen/figures`
- Integrated signal-code-length response figure for the 12 unseen injections: `runs/full_input_epoch1000_reaudit_20260513/scale_attribution_48train_12unseen/figures/unseen_12_injected_signal_code_length_response.png`
- Directory of separate three-panel figures for the 12 unseen injections: `runs/full_input_epoch1000_reaudit_20260513/scale_attribution_48train_12unseen/figures/unseen_12_separate_figures`
- Long-form block code-length response table for the 12 unseen injections: `runs/full_input_epoch1000_reaudit_20260513/scale_attribution_48train_12unseen/unseen_12_block_response_long.csv`

## Interpretation

This evaluates dominant time-scale attribution after an anomaly has been detected; it is not an evaluation against native real-fault type labels in the original data sets.
Therefore, high accuracy on the 12 unseen injections indicates that the supervised wavelet-detail attribution head can map new short-, middle-, and long-scale anomalies to the corresponding scale.

The additional integrated figure for the 12 unseen injections shows three types of information: the injected signal shape, the distribution of code-length increments across blocks, and the block that most often gives the maximum response.
Note that the maximum-response block in the right panel is not the final decision rule of the supervised attribution head. The attribution head uses the full wavelet-detail code-length statistics, so even if the single maximum response of some short- or middle-scale anomalies leans toward Block 4, the classifier may still correctly identify the time scale through the joint multi-block pattern.
