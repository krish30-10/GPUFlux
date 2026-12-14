# Milestone 19 — reproducible one-hour-ahead forecast runner

`src/gpuflux/forecast_runner.py` fits an expanding-history seasonal-naive, univariate Ridge and application-aware Ridge baseline. For target hour `t`, all input features are the preceding hour's SM and QPS, and Ridge training labels stop at `t-1`. The fixed Ridge alpha defaults to 1.0; this is **not** an independently tuned or validated model. Predictions are clipped to [0,100].

```bash
python experiments/run_forecasts.py \
  --aligned /kaggle/working/gpuflux_aligned_application_resource.csv \
  --first-target-hour 48 --ridge-alpha 1.0 \
  --output /kaggle/working/gpuflux_reproduced_forecasts.csv
```

Requires the `analysis` optional dependencies (`scikit-learn`). This new, simplified specification is **not guaranteed to reproduce historical Step16 coefficients or MAEs**; compare outputs on matched target timestamps before interpreting any differences.

The output includes `target_time_s`, `issued_time_s`, `training_cutoff_time_s`, `training_observations`, and original Step16-compatible forecast columns. **Issue times are modelled as previous-hour observation timestamps**, not wall-clock execution times measured by an online service. A real deployment must record observed issuance and feature-availability times. The original dataset remains previously examined; generating forecasts on it is not independent validation.

Future independent testing must freeze model and feature choices using a separate training/validation period and only then evaluate on genuinely unseen data.
