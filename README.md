# Machine Learning Lab

PyTorch experiments in aircraft fuel modelling, time series and language modelling, alongside a small OpenCV tracking exercise.

## [V12 · Physics-informed CUDA training](aviation/v12/)

Compare an LSTM and an MLP using a shared fuel potential, a cubic prior and 16-step profiles. The LSTM has a lower median absolute error on the locked cohort, while the MLP has the lower mean. [Training code](aviation/v12/scripts/03b_train_exact_potential_and_param_matched.py) · [Windows CUDA setup in English and Chinese](https://github.com/TonyMaxwell17/CUDA-Setup-Windows)

![V12 model error comparison](aviation/v12/figures/replayed_error_comparison.png)

The 15-fit CUDA replay reproduced all validation, October and locked-cohort numeric metrics except measured training durations. See the [replay record](aviation/v12/reference/gpu_replay.json).

## A320 V8.1 · Does a sequence model need the temperature sequence?

[Training loop](aviation/neural/train.py) · [Independent NumPy inference](aviation/neural/predict_verify.py) · [Data and methods](aviation/) · [Full metrics](aviation/neural/metrics.csv)

Three networks with **2,084 trainable parameters each** learn the simulated fuel difference between two speeds over a fixed distance. On 359 October flights, the model fed a repeated mean temperature had slightly lower average error than the model given all four ordered temperatures. Replacing mass with the median profile had a much larger effect.

![Validation loss for all nine fits and holdout error for four nonlinear models](aviation/figures/learning.png)

| Learner | Test MAE (g) | 95th percentile absolute error (g) | Sign disagreements |
| --- | ---: | ---: | ---: |
| Linear regression | 5.729 | 20.081 | 166 |
| Cubic regression | 0.332 | 1.082 | 0 |
| MLP | 0.448 | 1.500 | 33 |
| Mean-temperature LSTM | 0.309 | 0.874 | 30 |
| Sequence LSTM | 0.336 | 0.945 | 30 |

The cubic baseline was added after preliminary analysis. The sequence LSTM missed 30 of 71 positive OpenAP contrasts, despite sub-gram mean absolute error. The experiment measures agreement with simulators. It cannot establish real aircraft fuel savings or guide flight operations.

### Verify the saved predictions

From the repository root, use a fresh Python environment. The first check needs only NumPy and runs offline after installation.

~~~sh
python -m pip install numpy
python aviation/neural/predict_verify.py
~~~

The script reconstructs all three sequence LSTMs from plain arrays, checks their averaged outputs, then checks scores, sign changes, masks and splits. See [the reproduction guide](aviation/) to train from scratch.

## Other experiments

| Project | What to inspect |
| --- | --- |
| [Aircraft fuel regression](aviation/study/boost.py) | Gradient boosting on reported fuel intervals, a ten-bin baseline and [route transfer tests](aviation/study/transfer.py). |
| [Encoder–decoder Transformer](language/transformer.py) | Causal decoding, teacher forcing, TensorBoard, checkpoints and a small CPU test. |
| [Character GRU](language/char_gru.py) | Corpus-derived vocabulary, truncated backpropagation and autoregressive sampling. |
| [Building demand](time-series/energy.py) | Hour embeddings and an LSTM compared with 24-hour persistence. |
| [Synthetic sensor fusion](time-series/sensor_fusion.py) | Compare current-frame XGBoost with learned sequence features and optional SHAP analysis. |
| [Face tracking](vision/face_tracking.py) | Offline Haar detection and image-centre error. No identity database or actuator commands. |

[Language setup](language/) · [Time-series setup](time-series/) · [Vision setup](vision/)

The aviation study is joint work by Shanwei Yang and Zhiye Xu. This repository packages the machine learning studies from V8.1 and V12 and revised versions of earlier exercises. [Source credits, limits and reproduction details](aviation/README.md) accompany the data. The older [Transformer](https://github.com/TonyMaxwell17/LLM_Training-Transformer) and [vision](https://github.com/TonyMaxwell17/AI-Face-Recognition) projects remain available separately.
