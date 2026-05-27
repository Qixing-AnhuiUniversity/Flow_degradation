# Multi-Time-Scale Conditional Glow Algorithm Code

This directory is a standalone snapshot of the core implementation for the multi-time-scale conditional Glow state-monitoring method. It is intended for paper organization, experiment reproduction, and migration to other projects.

## Files

| File | Purpose |
|---|---|
| `model_c_z.py` | Main multi-time-scale conditional Glow model. It contains `Flow`, `Block`, and `Glow`. The core structure is `ActNorm -> invertible 1x1 conv -> conditional affine coupling`, with one-dimensional Haar squeeze/split operations for multi-scale latent outputs. |
| `train_cmapss_multiscale_glow_rul_v2.py` | C-MAPSS RUL training script. It uses multi-scale pooled Glow latent features for RUL regression and jointly optimizes NLL and RUL losses. |
| `train_ncmapss_multiscale_glow_rul.py` | N-CMAPSS RUL adaptation script. It reuses the C-MAPSS multi-scale Glow RUL head and adapts it to `.h5` data. |
| `train_phm_raw_window_glow_anomaly.py` | Raw-window anomaly-detection script. It constructs anomaly scores from total NLL and scale-wise latent NLL values, supporting `total`, `top`, `block_mean`, `block_max`, and `multiscale_mean` scoring modes. |
| `run_scale_wise_anomaly_experiment.py` | Scale-wise anomaly experiment script. It reads `block*_latent_nll`, computes scale-wise excess code length, dominant scale, scale-wise F1/AUC, and heatmaps. |
| `run_injected_scale_response_experiment.py` | Synthetic scale-response experiment script. It injects short pulses, slow drifts, and long shifts into normal windows, feeds them into a trained Glow model, and evaluates block-wise code-length increments. |
| `draw_multiscale_glow_algorithm_figure.py` | Diagram-generation script for the multi-time-scale conditional Glow framework. |

## Method Mapping

The core workflow is:

1. Build sliding observation windows `X` from equipment sensor sequences and condition windows `Y` from operating-condition variables.
2. Feed `(X, Y)` into the conditional Glow model.
3. Each Glow block first applies a one-dimensional Haar squeeze, reducing temporal resolution and increasing channel dimension.
4. Each block stacks several invertible flow steps.
5. Non-top blocks split out the latent variable at the current scale, while the top block outputs the coarsest-scale latent variable.
6. RUL prediction uses statistical pooling of multi-scale latent features for regression.
7. Anomaly detection uses negative log-likelihood and multi-scale latent NLL as anomaly scores.
8. Scale-localization experiments use latent NLL values from different blocks to attribute whether the anomaly is mainly short-, middle-, or long-scale.
9. Synthetic-injection experiments further verify whether short pulses, slow drifts, and long shifts produce different block-wise code-length increments.

## Role in the Paper

This code corresponds to the unified state-monitoring framework in the paper:

- Long-scale latent variables describe global aging state and RUL-related degradation.
- Middle-scale latent variables describe local degradation trends and operating-response drift.
- Short-scale latent variables describe transient faults, impulse-like anomalies, and local abnormal states.
- NLL / latent NLL is interpreted as sample code length under the normal model; a longer code length indicates a higher anomaly likelihood.

## Notes

1. The files are kept in the same relative-import layout so that they can be run directly.
2. Data paths, training parameters, and output paths should be adapted to the local data layout.
3. For formal paper experiments, thresholds, calibrators, and score modes must be selected only on validation data; test data should be used only for final evaluation.
4. This directory contains core algorithm code only. It does not include full PHM data archives or all historical run outputs.
