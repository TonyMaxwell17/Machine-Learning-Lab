# A320 fuel modelling · V8.1

**Shanwei Yang and Zhiye Xu** · Research code and derived data. This snapshot separates two experiments. The neural surrogate learns simulator responses. The tree model predicts reported interval fuel consumption. Their errors have different units, targets and evaluation samples.

## 1. Reproduce the neural surrogate

Run commands from the repository root in a disposable checkout. Training overwrites result files. Keep Python assertions enabled. The original training environment used Python 3.11.15, NumPy 2.4.4 and CPU PyTorch 2.12.1. Scoring uses NumPy and pandas. For a compact setup use the following commands in a clean Python 3.11 environment.

~~~sh
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.4.4 pandas matplotlib
python aviation/neural/train.py
python aviation/neural/export_weights.py
python aviation/neural/score.py
python aviation/neural/predict_verify.py
python aviation/neural/learning_curve.py
python aviation/neural/plot.py
~~~

The study originally used the Python 3.12 physics environment for scoring and plotting. Arial is used for the [paper plot](figures/surrogate.pdf). Versions and fonts can affect numeric precision and rendering. The public snapshot includes the compact NumPy inference weights. The training command generates all nine local PyTorch checkpoints and predictions.csv required by score.py.

### Data and evaluation

[scenarios.csv](neural/scenarios.csv) contains 4,611 source intervals, each evaluated at three mass profiles, plus one demonstration row. The example is excluded from fitting and evaluation. One input sequence has shape 4 × 3. Altitude (ft) and mass (kg) are repeated at each step alongside the temperature (K) of that segment. The four outputs in kg are simulated fuel at Mach 0.771 minus fuel at 0.768 over 68.012 km. B6, B4 and IAE denote OpenAP engine scenarios and PS denotes Poll–Schumann. A negative value indicates lower simulated consumption at the faster setting.

| Split | Source intervals | Scenarios | Selection |
| --- | ---: | ---: | --- |
| Train | 1,484 | 4,452 | September training routes |
| Development | 391 | 1,173 | Every fifth sorted September route, held out from fitting |
| Test | 2,736 | 8,208 | October, 359 flights and 67 directed routes |

The 32,832 test outputs share flights, profiles and model inputs. Treating these as independent observations would overstate precision. The route bootstrap in [score.py](neural/score.py) uses 5,000 draws and compares MAE with the sequence LSTM. It omits retraining variability. The novel-route slice is recorded separately.

- [train.py](neural/train.py) fits scaling on training cases, uses deterministic single-thread CPU execution and disables MKLDNN. AdamW uses learning rate 0.003, weight decay 0.0001 and batches of 128. Stop after 16 epochs without improvement or 120 epochs. Restore the lowest development MSE for seeds 17, 29 and 43, then average predictions.
- The recurrent models have 20 hidden units. MeanLSTM repeats the mean input over four steps. The MLP uses two 40-unit tanh layers. The exploratory cubic fit uses altitude, mass and mean temperature.
- [fit.csv](neural/fit.csv) records selected epochs. [epochs.csv](neural/epochs.csv) contains all 1,070 training and validation entries. [scored.csv](neural/scored.csv) gives per-case predictions. In [metrics.csv](neural/metrics.csv), rmse_g and p95_g are distinct quantities.
- [Input masking](neural/mask.csv) raises full LSTM MAE from 0.336 g to 2.005 g with estimated temperature, 45.112 g with the median mass profile and 45.987 g with both substitutions. See [ranges.csv](neural/ranges.csv) for the sign range across scenarios. The mass and temperature inputs are estimates.

For a single example, supply altitude in ft, mass in kg and four temperatures in K. The output is in kg. The verifier warns about inputs outside its marginal training ranges.

~~~sh
python aviation/neural/predict_verify.py 35000 64000 220 221 222 223
~~~

### Optional simulation regeneration

Use a separate Python 3.12 environment with [physics dependencies](study/recorder/requirements.txt). Run `python -m pip install -r aviation/study/recorder/requirements.txt` followed by `python aviation/neural/generate.py`. The generator uses a version-specific pycontrails interface. The upstream CSVs retain only columns required for simulation and a single recorder reference mass. The archived scenarios are sufficient to train without those solvers. The physics helper modules are included for the generator. Rebuilding every upstream paper table is outside this snapshot.

## 2. Predict reported interval fuel with boosted trees

Use a separate Python 3.13 environment. The working directory matters for these scripts.

~~~sh
cd aviation/study
python -m pip install -r requirements-trees.txt
python boost.py
python transfer.py
~~~

The model fits fuel rate using duration-squared weights. On 949 held-out flights, the flight-weighted interval RMSE was 82.85 kg against 96.70 kg for the ten-bin baseline. Comparing total errors instead reversed model preference on 274 flights. Inspect [scores](study/results/boost_sensitivity.csv), [transfer slices](study/results/transfer.csv) and [leave-one-route-out results](study/results/route_omission.csv).

## 3. Verification and attribution

A CPU replay from the supplied scenarios reproduced all nine selected fits and 1,070 logged epochs. The largest independent NumPy versus PyTorch prediction difference was 4.28 × 10⁻⁸ kg. The replay used Python 3.13.14, PyTorch 2.7.0.dev20250310+cu124 in CPU mode and NumPy 2.4.6. Scoring used NumPy 2.3.5 and pandas 2.3.3. The tree summary and transfer tables matched after refitting. This check did not rerun the upstream physical solvers.

The interval and trajectory derivatives use [Sun, Spinielli and Strohmeier, v1](https://doi.org/10.5281/zenodo.19184662), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Mass profiles use the [2022 challenge distribution](https://doi.org/10.4121/8cb8484b-dbe7-4750-8b87-a5b1dbc621b4.v2), CC BY 4.0. The populations are separate. Temperature nodes use [NCEP/NCAR Reanalysis 1](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html), provided by NOAA PSL, Boulder, Colorado, USA. The demonstration mass is derived from the traffic 2.13 sample by Xavier Olive under its [MIT notice](study/recorder/traffic-license.md). See the [earlier study's source register](https://github.com/TonyMaxwell17/Aviary-Mission-Analysis/blob/paper/a320-fuel-v3/study/Sources.md) for provenance. Applicable source terms remain in force.
