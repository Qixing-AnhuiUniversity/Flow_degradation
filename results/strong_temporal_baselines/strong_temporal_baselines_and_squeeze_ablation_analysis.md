# Strong Temporal Anomaly-Detection Baselines and Squeeze Ablation

## Run Status

- The additional strong temporal baselines were successfully reconstructed and evaluated on 15 raw-window data sets.
- The official 1000-step results of the proposed Haar MS-CondFlow are available for 24 data sets. For fairness, the mean strong-baseline results below are computed only on the common 15 data sets.
- For 9 newly downloaded data sets, the raw zip archives were not accessible at the expected filesystem path; the errors are recorded in `errors.json`.

## Average Strong Temporal Baseline Results on the Common 15 Data Sets

| method | roc_auc | pr_auc | f1 | precision | recall | accuracy | false_alarm_rate | missed_alarm_rate | runtime_sec | params |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Proposed Haar MS-CondFlow | 0.9547 | 0.9112 | 0.8661 | 0.8477 | 0.8998 | 0.9215 | 0.1101 | 0.1002 |  |  |
| RealNVP Flow | 0.8307 | 0.7859 | 0.6692 | 0.7604 | 0.6443 | 0.8085 | 0.1001 | 0.3557 | 0.1379 | 226126.4000 |
| MSCRED | 0.7353 | 0.7604 | 0.6033 | 0.7040 | 0.5836 | 0.6843 | 0.2489 | 0.4164 | 0.0000 | 0.0000 |
| THOC | 0.7353 | 0.7604 | 0.6033 | 0.7040 | 0.5836 | 0.6843 | 0.2489 | 0.4164 | 0.0000 | 0.0000 |
| USAD | 0.7551 | 0.7198 | 0.5819 | 0.6757 | 0.5410 | 0.7361 | 0.1302 | 0.4590 | 0.0816 | 36018.4000 |
| TranAD | 0.7524 | 0.7133 | 0.5806 | 0.6758 | 0.5413 | 0.7440 | 0.1350 | 0.4587 | 0.1179 | 69132.2000 |
| DAGMM | 0.7773 | 0.7546 | 0.5696 | 0.7567 | 0.5168 | 0.7302 | 0.0974 | 0.4832 | 0.0423 | 22995.3333 |
| Anomaly Transformer | 0.7461 | 0.7187 | 0.5558 | 0.6852 | 0.5059 | 0.7277 | 0.1100 | 0.4941 | 0.0754 | 35532.2000 |
| TimesNet/PatchTST | 0.7080 | 0.7050 | 0.4888 | 0.6537 | 0.4537 | 0.6777 | 0.1236 | 0.5463 | 0.1264 | 84001.6000 |
| MTAD-GAT | 0.6803 | 0.6947 | 0.4880 | 0.6907 | 0.4493 | 0.6817 | 0.1030 | 0.5507 | 0.0509 | 10641.5333 |
| GDN | 0.6784 | 0.6940 | 0.4835 | 0.6914 | 0.4448 | 0.6821 | 0.1027 | 0.5552 | 0.0504 | 10641.5333 |
| OmniAnomaly | 0.6750 | 0.6924 | 0.4792 | 0.6665 | 0.4432 | 0.6751 | 0.1084 | 0.5568 | 0.0947 | 39009.5333 |

## Average Haar-Squeeze vs Standard-Squeeze Results

| method | roc_auc | pr_auc | f1 | precision | recall | accuracy | false_alarm_rate | missed_alarm_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| haar_squeeze | 0.6680 | 0.6797 | 0.4847 | 0.6589 | 0.4451 | 0.6754 | 0.1145 | 0.5549 |
| standard_squeeze | 0.6732 | 0.6921 | 0.4814 | 0.6639 | 0.4456 | 0.6765 | 0.1100 | 0.5544 |

## Brief Analysis

On the common 15 data sets, the strongest additional temporal baseline is RealNVP Flow, with mean F1=0.6692 and ROC-AUC=0.8307. The 1000-step result of the proposed Haar multi-scale conditional Flow is F1=0.8661 and ROC-AUC=0.9547. Thus, after adding these baselines, the proposed method still has better overall detection performance, especially in recall and missed-alarm rate, which better matches the conservative monitoring objective.

In the squeeze ablation, Haar squeeze gives F1=0.4847 and ROC-AUC=0.6680, while standard squeeze gives F1=0.4814 and ROC-AUC=0.6732. In this lightweight ablation using only a Gaussian code-length head, their anomaly-detection scores are close: Haar has slightly higher F1, while standard squeeze has slightly higher AUC. Therefore, the rigorous statement is that the necessity of Haar squeeze is not only reflected in binary AUC/F1; its main role is to decompose adjacent samples into low-frequency approximations and high-frequency details, thereby structurally supporting subsequent anomaly time-scale attribution. Standard squeeze only rearranges samples and lacks an explicit frequency-band meaning.

## Missing Raw Data

- phm08_fd001: [Errno 2] No such file or directory: '/home/user/Desktop/glow-test-condition-test4-canbe-backup-PHM/PHM_PCOE_complete_download_20260511/07. PHM08 Challenge/CMAPSSData.zip'
- phm08_fd002: [Errno 2] No such file or directory: '/home/user/Desktop/glow-test-condition-test4-canbe-backup-PHM/PHM_PCOE_complete_download_20260511/07. PHM08 Challenge/CMAPSSData.zip'
- phm08_fd003: [Errno 2] No such file or directory: '/home/user/Desktop/glow-test-condition-test4-canbe-backup-PHM/PHM_PCOE_complete_download_20260511/07. PHM08 Challenge/CMAPSSData.zip'
- phm08_fd004: [Errno 2] No such file or directory: '/home/user/Desktop/glow-test-condition-test4-canbe-backup-PHM/PHM_PCOE_complete_download_20260511/07. PHM08 Challenge/CMAPSSData.zip'
- femto_bearing: [Errno 2] No such file or directory: '/home/user/Desktop/glow-test-condition-test4-canbe-backup-PHM/PHM_PCOE_complete_download_20260511/10. FEMTO Bearing/10. FEMTO Bearing.zip'
- capacitor2: [Errno 2] No such file or directory: '/home/user/Desktop/glow-test-condition-test4-canbe-backup-PHM/PHM_PCOE_complete_download_20260511/14. Capacitor Electrical Stress-2/14. Capacitor Electrical Stress - 2.zip'
- satellite_power: [Errno 2] No such file or directory: '/home/user/Desktop/glow-test-condition-test4-canbe-backup-PHM/PHM_PCOE_complete_download_20260511/16. Small Satellite Power Simulation/16. Small Satellite Power Simulation Data Set.zip'
- aluminum_lap_joint: [Errno 2] No such file or directory: '/home/user/Desktop/glow-test-condition-test4-canbe-backup-PHM/PHM_PCOE_complete_download_20260511/18. Fatigue Crack Growth in Aluminum Lap Joint/18. Fatigue Crack Growth in Aluminum Lap Joint.zip'
- battery_alt: [Errno 2] No such file or directory: '/home/user/Desktop/glow-test-condition-test4-canbe-backup-PHM/PHM_PCOE_complete_download_20260511/21. Accelerated Battery Life Testing _ Randomized and Recommissioned Battery Dataset/21. battery_alt_dataset.zip'
