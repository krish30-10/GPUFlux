# Milestone 33 — Telemetry-to-policy integration audit

## Purpose
Connect chronological, validation-calibrated SM-utilisation forecasts to the
observed GPU resource state and produce conservative policy-review signals.
This is an integration and decision-audit layer, not a production scheduler.

## Inputs
- Hourly aligned Alibaba telemetry, including GPU type, allocated GPU count,
  mean GPU-memory utilisation, and mean SM utilisation.
- One-hour-ahead forecasts from the expanding-history runner.
- Margins calibrated only on the validation partition; all policy metrics are
  computed on the later test partition.

## Decision logic
1. A calibrated SM forecast at or above the configured pressure threshold
   (default 15%) emits `HOLD_ALLOCATION_AND_REVIEW_COMPUTE_CAPACITY`.
2. Otherwise emit `HOLD_CURRENT_ALLOCATION`.
3. Observed memory utilisation at or above 95% emits
   `HIGH_MEMORY_USE_BLOCKS_SCALE_DOWN`.
4. Below 95%, memory headroom is still not treated as proof that removal is
   safe. `safe_scale_down_identifiable` remains false for all rows.

The raw and margin-adjusted pressure flags are evaluated against observed
held-out SM pressure using confusion-matrix counts, precision, and recall.

## Evidence boundaries
The available aggregate trace has no request arrivals, queue lengths,
per-request completion times, or measured SLO outcomes. SM utilisation is a
compute-pressure signal, not a request-demand forecast. Mean GPU-memory
utilisation is not a causal response curve for GPU removal. Allocated GPU
count is reported as context only; this milestone issues no GPU-count change
and claims no throughput, latency, SLO, cost, energy, or physical memory saving.

This bridge is therefore a reproducible connection between forecasting and
policy review, not yet proof that forecast-driven allocation improves
multi-model LLM serving. The synthetic multi-model simulator remains a
separate hypothesis-testing environment until it can be calibrated with
request-level and model-residency evidence.

## Reproduction
```bash
python experiments/evaluate_telemetry_policy_bridge.py \
  --aligned /kaggle/working/gpuflux_aligned_application_resource.csv \
  --output-dir /kaggle/working
```

Outputs: temporal manifest, forecasts, validation margins, held-out advisory
rows, and held-out policy-signal summary.
