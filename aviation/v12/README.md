# V12 · A320 fuel potential models on CUDA

[简体中文](README.zh-CN.md)

Shanwei Yang and Zhiye Xu · Research code for comparing simulated fuel use at two Mach numbers over the same air distance.

[Model and features](scripts/03_train_fair_models_and_ablations.py) · [Training driver](scripts/03b_train_exact_potential_and_param_matched.py) · [Windows GPU setup](https://github.com/TonyMaxwell17/CUDA-Setup-Windows)

## Run from this directory

Use a dedicated Python 3.13 environment with an NVIDIA driver compatible with the cu132 wheels. Select a Python interpreter configured with the official wheel. The [bilingual CUDA tutorial](https://github.com/TonyMaxwell17/CUDA-Setup-Windows) covers the driver, wheel and device checks.

~~~powershell
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install numpy==2.5.4 pandas==3.0.6 matplotlib==3.11.2
python scripts/03b_train_exact_potential_and_param_matched.py --smoke
python scripts/03b_train_exact_potential_and_param_matched.py
~~~

The [original environment pins](requirements-ml.txt) are provided for comparison. Smoke mode runs five epochs per seed. The full command trains up to 100 epochs per seed, writing predictions and metrics to results/ and checkpoints to models/. Keep assertions enabled. The driver prints the interpreter, CUDA status and gradient device. If CUDA is unavailable it announces CPU execution.

After training, regenerate the compact error comparison using `python scripts/plot_model_comparison.py`. The script uses the newly generated result tables when available and the archived tables otherwise.

## What changed since V8.1

V8.1 used a fixed pair of speeds and a fixed length. V12 compares fuel potentials at each Mach setting over 16 steps. Each input combines altitude, temperature, temperature gradient, remaining mass, Mach and length. Wind is excluded for this air-distance problem. Differencing the shared potential cancels the 34 Mach-independent columns of a cubic basis, leaving 21 active terms. A shared-mass ablation tests the role of the Mach-specific mass path.

![Architecture and physical constraints](figures/framework_v12.png)

*V12 manuscript framework. The image also shows the downstream decision gate, beyond the scope of the training driver in this directory.*

## Replayed full runs

| Model | Parameters | Validation MAE (g) | Locked MAE (g) | Locked median absolute error (g) |
| --- | ---: | ---: | ---: | ---: |
| MLP | 30,843 | 6.458 | 31.722 | 0.233 |
| LSTM | 33,388 | 6.898 | 36.366 | 0.201 |

The validation choice among the two primary shared-potential models was the MLP. The third shared-mass model is an ablation. The mean is sensitive to large errors. Review the per-simulator and tail columns before interpreting the median. The locked cohort contains 100 historical flights, 2,700 scenarios and 10,800 correlated simulator outputs. The October retrospective set contains 359 flights. Simulator agreement does not show actual fuel savings.

[Validation](reference/v12_nowind_val.csv) · [October](reference/v12_nowind_oct.csv) · [Locked cohort](reference/v12_nowind_locked.csv)

![Mean and median errors across the three cohorts](figures/replayed_error_comparison.png)

On 2 January 2027, the published reduced inputs were used for a five-epoch smoke run and a complete training replay on RTX 5070 Laptop GPU, PyTorch 2.12.0+cu132. Five seeds were used per architecture, with a total of 15 fits. The validation, October and locked-cohort tables matched the archived metrics exactly in every numeric column except measured training time. The recorded replay times were 53.53 s (MLP), 48.52 s (LSTM), and 41.26 s (shared-mass ablation). They include training and inference in the driver. [GPU replay record](reference/gpu_replay.json) · [Cohort audit](reference/cohort_split_audit_v12.csv) · [Cubic design audit](reference/cubic_prior_design_audit_v12.json)

## Additional archived research graphics

The following manuscript figures and corresponding aggregate tables in reference/ are retained for context. The calibration, OOD and earlier V11 ablation stages were generated in the original research, and their full training pipeline was outside this replay.

| Graphic | Vector PDF | Supporting data |
| --- | --- | --- |
| Fair comparison and controlled ablations | [PDF](figures/fair_ablation_v12.pdf) | [Ablation table](reference/v11_controlled_ablations.csv), [locked cohort](reference/v12_nowind_locked.csv) |
| Physical consistency and extrapolation | [PDF](figures/phys_consistency_ood_v12.pdf) | [Consistency](reference/physical_consistency_v12.csv), [OOD](reference/ood_extrapolation_v12.csv) |
| Calibration and risk coverage | [PDF](figures/calibration_risk_v12.pdf) | [Calibration](reference/calibration_summary_v12.csv), [risk](reference/risk_coverage_curves_v12.csv) |

![Fair comparison and ablations](figures/fair_ablation_v12.png)

![Physical consistency and extrapolation](figures/phys_consistency_ood_v12.png)

![Calibration and risk coverage](figures/calibration_risk_v12.png)

## Data provenance

The data directory contains reduced derived inputs, frozen split indices and simulated targets. The training driver preserves row ordering. The original raw data and manuscript are excluded. See [data attribution](../README.md#3-verification-and-attribution) for the underlying flight data, mass distribution and reanalysis fields. This package covers model training, not raw-data reconstruction or the entire manuscript.
