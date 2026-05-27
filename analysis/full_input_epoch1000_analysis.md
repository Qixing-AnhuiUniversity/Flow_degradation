# Full-Input Multi-Scale Conditional Glow Anomaly Detection: 1000-Step Rerun Analysis
## Run Configuration
- Code directory: `runs/full_input_epoch1000_reaudit_20260513/per_dataset_code/`, one independent code folder per data set. 
- Result directory: `runs/full_input_epoch1000_reaudit_20260513/training_results/`. 
- Each data set was rerun with `--epochs 1000 --iter 1000`; `epochs` is set to 1000 and training stops after 1000 optimization steps.
- GPU: the runs were distributed across two RTX 4090 GPUs.
- Input principle: all numeric raw signals that can be represented as one-dimensional temporal inputs to Glow are included. For MOSFET/Capacitor data with extremely many transient records, consecutive grouped statistical windows are built using all samples, so transient rows are not discarded while avoiding an untrainably large expansion of hundreds of thousands of individual transients.

## Input Completeness Audit
| Dataset | input channels | conditioning channels | training windows | validation windows | evaluation windows | normal windows | anomaly windows |
|---|---:|---:|---:|---:|---:|---:|---:|
| algae | 10 | 2 | 130 | 32 | 783 | 162 | 206 |
| aluminum_lap_joint | 12 | 2 | 7 | 2 | 47 | 9 | 24 |
| battery_alt | 4 | 2 | 22162 | 5540 | 52289 | 27702 | 24587 |
| battery_nasa | 53 | 2 | 1278 | 319 | 2765 | 1597 | 692 |
| battery_randomized | 63 | 2 | 77 | 19 | 950 | 96 | 597 |
| capacitor | 8 | 2 | 1098 | 275 | 6911 | 1373 | 1396 |
| capacitor2 | 2 | 2 | 19 | 5 | 66 | 24 | 24 |
| cmapss_fd001 | 21 | 3 | 217 | 54 | 20631 | 271 | 6230 |
| cmapss_fd002 | 21 | 3 | 593 | 148 | 53759 | 741 | 16221 |
| cmapss_fd003 | 21 | 3 | 637 | 159 | 24720 | 796 | 6844 |
| cmapss_fd004 | 21 | 3 | 1552 | 388 | 61249 | 1940 | 16999 |
| composites | 504 | 2 | 617 | 154 | 1495 | 771 | 144 |
| femto_bearing | 2 | 2 | 1208 | 302 | 7534 | 1510 | 1510 |
| hirf | 17 | 1 | 6219 | 1555 | 25931 | 7774 | 5210 |
| igbt | 4 | 1 | 338 | 85 | 694 | 423 | 153 |
| ims | 4 | 1 | 240 | 60 | 984 | 533 | 451 |
| milling | 6 | 3 | 166 | 41 | 1305 | 684 | 621 |
| mosfet | 24 | 1 | 1050 | 262 | 2375 | 1312 | 654 |
| ncmapss | 28 | 6 | 2377 | 594 | 10687 | 1668 | 1624 |
| phm08_fd001 | 21 | 3 | 217 | 54 | 20631 | 271 | 6230 |
| phm08_fd002 | 21 | 3 | 593 | 148 | 53759 | 741 | 16221 |
| phm08_fd003 | 21 | 3 | 637 | 159 | 24720 | 796 | 6844 |
| phm08_fd004 | 21 | 3 | 1552 | 388 | 61249 | 1940 | 16999 |
| satellite_power | 7 | 3 | 328 | 82 | 1640 | 410 | 410 |

## Anomaly-Detection Numeric Results
| Dataset | AUC | PR-AUC | F1 | Precision | Recall | Accuracy | FAR | MAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| algae | 1.0000 | 1.0000 | 0.9880 | 0.9763 | 1.0000 | 0.9864 | 0.0309 | 0.0000 |
| aluminum_lap_joint | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| battery_alt | 0.9565 | 0.9133 | 0.8834 | 0.8707 | 0.8964 | 0.8887 | 0.1182 | 0.1036 |
| battery_nasa | 0.8160 | 0.5967 | 0.5232 | 0.5754 | 0.4798 | 0.7357 | 0.1534 | 0.5202 |
| battery_randomized | 0.9857 | 0.9892 | 0.9950 | 0.9900 | 1.0000 | 0.9913 | 0.0625 | 0.0000 |
| capacitor | 1.0000 | 1.0000 | 0.9705 | 0.9426 | 1.0000 | 0.9693 | 0.0619 | 0.0000 |
| capacitor2 | 1.0000 | 1.0000 | 0.9600 | 0.9231 | 1.0000 | 0.9583 | 0.0833 | 0.0000 |
| cmapss_fd001 | 1.0000 | 1.0000 | 0.9998 | 0.9998 | 0.9997 | 0.9995 | 0.0037 | 0.0003 |
| cmapss_fd002 | 0.9971 | 0.9999 | 0.9950 | 0.9969 | 0.9930 | 0.9904 | 0.0675 | 0.0070 |
| cmapss_fd003 | 0.9999 | 1.0000 | 0.9925 | 0.9850 | 1.0000 | 0.9864 | 0.1307 | 0.0000 |
| cmapss_fd004 | 0.9950 | 0.9994 | 0.9917 | 0.9904 | 0.9931 | 0.9851 | 0.0845 | 0.0069 |
| composites | 0.7148 | 0.3450 | 0.2427 | 0.4032 | 0.1736 | 0.8295 | 0.0480 | 0.8264 |
| femto_bearing | 0.9982 | 0.9980 | 0.9560 | 0.9162 | 0.9993 | 0.9540 | 0.0914 | 0.0007 |
| hirf | 1.0000 | 1.0000 | 0.8813 | 0.7878 | 1.0000 | 0.8919 | 0.1805 | 0.0000 |
| igbt | 1.0000 | 1.0000 | 0.9000 | 0.8182 | 1.0000 | 0.9410 | 0.0804 | 0.0000 |
| ims | 0.9953 | 0.9954 | 0.9700 | 0.9711 | 0.9690 | 0.9726 | 0.0244 | 0.0310 |
| milling | 0.8647 | 0.8414 | 0.7674 | 0.6671 | 0.9034 | 0.7395 | 0.4094 | 0.0966 |
| mosfet | 1.0000 | 1.0000 | 0.8461 | 0.7332 | 1.0000 | 0.8789 | 0.1814 | 0.0000 |
| ncmapss | 0.9514 | 0.9010 | 0.9289 | 0.8782 | 0.9858 | 0.9256 | 0.1331 | 0.0142 |
| phm08_fd001 | 1.0000 | 1.0000 | 0.9999 | 0.9998 | 1.0000 | 0.9998 | 0.0037 | 0.0000 |
| phm08_fd002 | 0.9961 | 0.9998 | 0.9932 | 0.9969 | 0.9895 | 0.9870 | 0.0675 | 0.0105 |
| phm08_fd003 | 0.9999 | 1.0000 | 0.9945 | 0.9890 | 1.0000 | 0.9901 | 0.0955 | 0.0000 |
| phm08_fd004 | 0.9952 | 0.9994 | 0.9912 | 0.9915 | 0.9909 | 0.9842 | 0.0742 | 0.0091 |
| satellite_power | 1.0000 | 1.0000 | 0.9546 | 0.9131 | 1.0000 | 0.9524 | 0.0951 | 0.0000 |

## Overall Conclusions
- Excellent performance: algae, aluminum_lap_joint, capacitor, capacitor2, cmapss_fd001, cmapss_fd002, cmapss_fd003, cmapss_fd004, femto_bearing, ims, phm08_fd001, phm08_fd002, phm08_fd003, phm08_fd004, satellite_power. These data sets have high AUC and F1 simultaneously, indicating that full-input code lengths clearly separate normal and abnormal windows.
- Good performance: battery_alt, battery_randomized, hirf, igbt, mosfet, ncmapss. These data sets are generally usable, but still show some false alarms or missed alarms under the chosen threshold.
- Clear weak cases: battery_nasa, composites, milling. These data sets require more specialized modeling or a finer labeling protocol.

## Key Data-Set Analysis
- `NASA Battery`: AUC=0.8160, F1=0.5232. This is a clear improvement over the earliest version that used only V/I/T curves, but adding recent charge/impedance information did not further improve performance. The reason is that charge/impedance measurements are not strictly synchronized one-to-one with discharge cycles; the most recent measurement may introduce condition mismatch. In addition, the labels are generated by an SOH threshold, and samples in the intermediate degradation region are ignored, making the threshold boundary harder.
- `Composites`: AUC=0.7148, F1=0.2427. After including all PZT sensor and actuator channels, the input reaches 504 channels, but performance decreases. The issue is not insufficient information; rather, different paths, excitations, and sensor locations are mixed into a single one-dimensional Glow without explicit geometric structure among channels. Full input therefore models many path and excitation differences as distribution changes, which can dilute the actual damage-degradation signal. This data set is more suitable for path-conditioned modeling, graph-structured modeling, or multi-branch architectures.
- `Milling`: AUC=0.8647, F1=0.7674. All six raw signals are included, but the false-alarm rate remains high. The cutting process contains strong operating disturbances and local impacts, and the anomaly score is sensitive to condition changes. The VB-threshold labels are also coarse, so high-disturbance but not-yet-worn windows can be predicted as anomalous.
- `MOSFET`, `HIRF`, `Satellite`, `Capacitor`: Recall is close to 1, while precision is lower, indicating that the model tends to issue early alarms. This conservative mode is acceptable for state monitoring, but low-false-alarm online deployment would require threshold calibration or a consecutive-alarm rule.
- `C-MAPSS/PHM08/N-CMAPSS/IMS/FEMTO/Randomized Battery`: The full-input setting gives stable performance, suggesting that multi-scale Glow works best on data with continuous degradation, relatively regular operating conditions, and structured sensor sequences.

## Clarification on Full Input
Here, full input does not mean indiscriminately feeding every file byte into the model. It means that all information parseable as numeric time series, curves, operating conditions, or cycle-level statistics is included in the input windows or conditioning variables. Images, text notes, path names, and other non-one-dimensional numeric information cannot be directly modeled by the current one-dimensional Glow. Claiming truly multimodal full information would require an additional image encoder or multimodal fusion module.

## File Index
- Per-dataset code: `runs/full_input_epoch1000_reaudit_20260513/per_dataset_code/<dataset>/train_<dataset>_full_input.py`. 
- Per-dataset result: `runs/full_input_epoch1000_reaudit_20260513/training_results/<dataset>/final_metrics.json`. 
- Per-dataset visualization: under the same result directory `score_scatter.png`, `score_timeline.png`, `score_histogram.png`, `health_score_overlay.png`, `multiscale_block_scores.png`. 
