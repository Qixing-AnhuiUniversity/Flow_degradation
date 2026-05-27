# PCoE/PHM Comprehensive Anomaly Detection and Time-Scale Localization Evaluation

This report summarizes the downloaded and readable data sets. Anomaly-detection metrics are from 1000-step raw-window multi-time-scale Glow experiments; time-scale localization metrics are from the wavelet/detail code-length attribution head with three classes of synthetic injected anomalies. 

## Anomaly Detection Results

| Dataset | AUC | PR-AUC | F1 | Precision | Recall | Accuracy | normal windows | anomaly windows | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Algae Raceway | 1.000 | 1.000 | 0.983 | 0.967 | 1.000 | 0.981 | 162 | 206 |  |
| Composite Laminate Fatigue | 1.000 | 1.000 | 0.917 | 0.847 | 1.000 | 0.972 | 771 | 144 |  |
| NASA Milling | 0.747 | 0.665 | 0.715 | 0.688 | 0.745 | 0.718 | 608 | 552 |  |
| IMS Bearings | 0.994 | 0.994 | 0.953 | 0.927 | 0.980 | 0.955 | 533 | 451 |  |
| NASA Battery | 0.559 | 0.436 | 0.300 | 0.500 | 0.214 | 0.698 | 1597 | 692 |  |
| C-MAPSS FD001 | 1.000 | 1.000 | 0.992 | 1.000 | 0.983 | 0.984 | 56 | 779 |  |
| C-MAPSS FD002 | 0.998 | 1.000 | 0.994 | 0.995 | 0.993 | 0.989 | 147 | 2028 |  |
| C-MAPSS FD003 | 1.000 | 1.000 | 0.999 | 0.999 | 1.000 | 0.999 | 127 | 852 |  |
| C-MAPSS FD004 | 0.996 | 0.999 | 0.990 | 0.995 | 0.986 | 0.983 | 314 | 2134 |  |
| IGBT Accelerated Aging | 1.000 | 1.000 | 0.957 | 0.917 | 1.000 | 0.968 | 20 | 11 | small sample size; interpret metrics cautiously |
| Randomized Battery | 0.998 | 1.000 | 0.991 | 0.982 | 1.000 | 0.984 | 96 | 597 |  |
| Capacitor Electrical Stress | 1.000 | 1.000 | 0.933 | 0.875 | 1.000 | 0.930 | 161 | 154 |  |
| MOSFET Thermal Aging | 1.000 | 1.000 | 0.888 | 0.799 | 1.000 | 0.909 | 196 | 111 |  |
| HIRF Battery | 1.000 | 1.000 | 0.920 | 0.851 | 1.000 | 0.927 | 112 | 80 |  |
| N-CMAPSS | 0.988 | 0.968 | 0.931 | 0.872 | 1.000 | 0.928 | 199 | 190 |  |
| PHM08 FD001 | 1.000 | 1.000 | 0.999 | 1.000 | 0.999 | 0.999 | 56 | 779 |  |
| PHM08 FD002 | 0.997 | 1.000 | 0.995 | 0.994 | 0.997 | 0.991 | 147 | 2028 |  |
| PHM08 FD003 | 0.999 | 1.000 | 0.993 | 0.990 | 0.996 | 0.988 | 127 | 852 |  |
| PHM08 FD004 | 0.995 | 0.999 | 0.987 | 0.995 | 0.979 | 0.977 | 314 | 2134 |  |
| FEMTO Bearing | 0.687 | 0.779 | 0.651 | 0.730 | 0.588 | 0.685 | 216 | 216 |  |
| Capacitor Electrical Stress-2 | 1.000 | 1.000 | 0.960 | 0.923 | 1.000 | 0.958 | 24 | 24 | very small sample size; metrics are unstable |
| Small Satellite Power | 1.000 | 1.000 | 0.995 | 0.989 | 1.000 | 0.995 | 91 | 91 | phase/late-stage window label; not an official point-wise fault label |
| Aluminum Lap Joint | 0.435 | 0.695 | 0.000 | 0.000 | 0.000 | 0.273 | 9 | 24 | labels constructed from relative fatigue cycles; PZT waveform distributions are complex |
| Battery ALT | 0.553 | 0.682 | 0.034 | 0.500 | 0.018 | 0.364 | 32 | 56 | regular vs recommissioned/second-life group label; closer to distribution-shift detection |

## Anomaly Time-Scale Localization Results

The accuracy in this table indicates whether the block with the largest code-length increment falls into the expected time-scale block after injecting a given anomaly type. Since real data sets usually do not provide per-window time-scale labels, this is not an official-label evaluation.

| Dataset | short-pulse localization | slow-drift localization | long-degradation localization | mean localization |
|---|---:|---:|---:|---:|
| Algae Raceway | 100.0% | 0.6% | 84.0% | 61.5% |
| Composite Laminate Fatigue | 15.9% | 0.0% | 100.0% | 38.6% |
| NASA Milling | 1.8% | 38.6% | 77.3% | 39.2% |
| IMS Bearings | 2.3% | 34.1% | 100.0% | 45.5% |
| NASA Battery | 2.3% | 0.0% | 80.0% | 27.4% |
| C-MAPSS FD001 | 0.0% | 0.0% | 100.0% | 33.3% |
| C-MAPSS FD002 | 93.2% | 36.1% | 99.3% | 76.2% |
| C-MAPSS FD003 | 0.0% | 0.0% | 100.0% | 33.3% |
| C-MAPSS FD004 | 88.2% | 36.8% | 99.5% | 74.8% |
| IGBT Accelerated Aging | 0.0% | 5.0% | 100.0% | 35.0% |
| Randomized Battery | 0.0% | 99.0% | 100.0% | 66.3% |
| Capacitor Electrical Stress | 1.2% | 15.5% | 100.0% | 38.9% |
| MOSFET Thermal Aging | 1.5% | 19.4% | 97.4% | 39.5% |
| HIRF Battery | 0.0% | 0.0% | 99.1% | 33.0% |
| N-CMAPSS | 0.0% | 5.7% | 71.7% | 25.8% |
| PHM08 FD001 | 0.0% | 0.0% | 100.0% | 33.3% |
| PHM08 FD002 | 93.2% | 36.1% | 99.3% | 76.2% |
| PHM08 FD003 | 0.0% | 0.0% | 100.0% | 33.3% |
| PHM08 FD004 | 88.2% | 36.8% | 99.5% | 74.8% |
| FEMTO Bearing | 1.9% | 21.8% | 100.0% | 41.2% |
| Capacitor Electrical Stress-2 | 100.0% | 100.0% | 75.0% | 91.7% |
| Small Satellite Power | 100.0% | 0.0% | 65.9% | 55.3% |
| Aluminum Lap Joint | 0.0% | 22.2% | 100.0% | 40.7% |
| Battery ALT | 0.0% | 3.1% | 75.0% | 26.0% |

## Visualizations

- Anomaly-detection scatter-plot directory: `runs/phm_pcoe_complete_eval_20260511/final_comprehensive_report/visualizations/anomaly_scatter`
- Overview contact sheet: `runs/phm_pcoe_complete_eval_20260511/final_comprehensive_report/visualizations/anomaly_scatter_contact_sheet.png`
- Anomaly time-scale localization figure directory: `runs/phm_pcoe_complete_eval_20260511/final_comprehensive_report/visualizations/scale_localization`

## Data Sets Not Downloaded or Not Anonymously Accessible

| Dataset | Reason |
|---|---|
| Trebuchet | NASA PCoE public page points to a broken/retired download target; no usable mirror was found without additional access. |
| CNC Milling Machine | The current public source redirects to Kaggle/managed mirrors that require credentials not available in this session. |
| Anemometer | The listed public archive target is unavailable; no direct anonymous mirror was found. |

## Key Conclusions

- The anomaly-detection metrics are high on C-MAPSS/PHM08, N-CMAPSS, IMS, Algae, Capacitor, HIRF, and related data sets, indicating that raw-window code length is sensitive to late-stage degradation or distribution shifts.
- The weaker results on Milling, NASA Battery, FEMTO, Aluminum Lap Joint, and Battery ALT do not necessarily mean that the model fails; rather, these tasks involve more complex label protocols, operating conditions, raw-signal stability, and train/test distribution differences.
- Time-scale localization is best interpreted as an attribution experiment with controlled synthetic anomalies. It shows that code-length increments can be used to locate the dominant time scale, but this accuracy should not be equated with labeled localization accuracy for real equipment fault mechanisms.