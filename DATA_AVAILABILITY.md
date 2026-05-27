# Data Availability

This open-source package intentionally does not redistribute the original PHM/NASA data archives.

The code expects raw data from public PHM/NASA repositories, including but not limited to:

- NASA Prognostics Data Repository / PCoE data sets
- C-MAPSS turbofan degradation data
- N-CMAPSS turbofan degradation data
- IMS Bearings
- NASA Milling
- NASA Battery
- Randomized Battery
- Power electronics aging data
- Capacitor electrical stress data
- HIRF Battery
- FEMTO Bearing
- Aluminum Lap Joint fatigue crack growth
- Satellite power simulation
- Algae Raceway

The exact split protocol and constructed labels are recorded in each dataset folder:

```text
results/anomaly_detection_epoch1000/training_results/<dataset>/data_meta.json
```

The compact metric summary is:

```text
metadata/anomaly_detection_summary_24tasks.csv
```

If a raw archive path differs on your machine, pass the path through the command-line arguments of `train_phm_raw_window_glow_anomaly.py`.

