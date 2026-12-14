# Milestone 32: Chronological telemetry-based safety-margin calibration

## Research question
Can a safety margin estimated from earlier observed GPU telemetry forecast
errors improve coverage on a strictly later telemetry interval?

## Evidence boundary
The Alibaba MaaS trace contains hourly GPU-type aggregates derived from
five-minute instance-level observations. It does not contain inference request
arrivals, completion times, queue lengths, service times, or SLO outcomes.
This milestone evaluates SM-utilisation forecast calibration only. It makes no
request-level throughput, latency, SLO, energy, cost, or production GPU-saving
claim. Original Kaggle CSVs are not committed; the aligned hourly input must be
supplied separately.

## Chronological protocol
Default boundaries for the existing 168-hour sample:
- train: [0, 96)
- embargo: hour 96
- validation/calibration: [97, 120)
- embargo: hour 120
- test: [121, 168)

All GPU types share the same boundaries. For each GPU type and predeclared
forecast model (seasonal naive, univariate Ridge, application-aware Ridge):
1. Generate one-hour-ahead expanding-history forecasts.
2. Estimate a nonnegative multiplicative margin using only validation rows.
   It is the 90th percentile (higher empirical quantile) of
   (actual - prediction) / max(prediction, 1 SM percentage point).
3. Freeze the margin and apply it to later test predictions, capped at 100.
4. Report raw/adjusted MAE and RMSE, empirical coverage, underforecast rate,
   and mean overforecast amount.

## Leakage controls
Forecast target timestamps must exist in the temporal manifest; issue
timestamps must precede targets; embargo targets are rejected. Only validation
residuals estimate margins. Test actuals are used only for scoring. Models
and forecast columns are predeclared rather than selected on test outcomes.

The existing forecast runner's issue time is the previous hourly observation.
This is a modelled issuance schedule, not independently verified production
runner metadata. The 168-hour split is a within-sample chronological holdout,
not an independent workload or replication.

## Interpretation guardrails
A 90% validation residual quantile does not guarantee 90% test coverage.
Coverage can deteriorate under drift or small samples. A multiplicative hedge
can increase overprediction and MAE. SM utilisation is an observed proxy, not
request demand or a direct measure of feasible GPU removal.

## Reproduction
After preparing the aligned hourly CSV in Kaggle, run:

    python experiments/evaluate_telemetry_margin.py --aligned /kaggle/working/gpuflux_aligned_application_resource.csv --output-dir /kaggle/working

The script writes a temporal manifest, forecasts with provenance, calibration
margins, held-out test detail, and held-out test summary as separate CSVs.
