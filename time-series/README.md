# Synthetic time series

Run from this directory in a Python environment with PyTorch, NumPy, pandas and XGBoost.

~~~sh
python -m pip install torch "numpy<2.5" pandas xgboost
python energy.py
python sensor_fusion.py
~~~

The building example learns one-hour-ahead synthetic demand from 24 temperatures and hour embeddings. Scaling uses only the first 800 hours. The last 200 predictions are compared with 24-hour persistence. A CPU run gave MAEs of 2.602 and 3.499 in synthetic load units.

The sensor example generates a camera curvature proxy, range, speed and lagged steering proxy. It trains an LSTM on five preceding frames, freezes its features and compares XGBoost with and without them using a chronological split. This toy regression uses simulated signals and has no vehicle interface. Run `python -m pip install shap matplotlib` and `python sensor_fusion.py --shap` for a waterfall plot on the first held-out row. SHAP describes the fitted tree's output for that row.

The CPU replay gave a current-frame MAE of 0.993 and a combined MAE of 1.045. Adding recurrent features did not improve this synthetic task. The target is constructed mainly from current inputs.

![First held-out row](sensor_attribution.png)
