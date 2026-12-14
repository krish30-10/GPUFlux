# Milestone 25: Capacity-budgeted policy evaluation

Sweep the minimum active GPU floor from 1 to the physical maximum for
reactive, predictive, and memory-aware predictive policies. Use identical
synthetic demand, capacity, memory footprint and startup delays. The static
full-capacity baseline is also reported.

Compare *served demand versus serving GPU-steps*; never interpret higher
served fraction alone as scheduling superiority. The comparison routine
chooses the strongest reactive sweep point within the target capacity
budget and **explicitly flags non-exact matches**. A gap between discrete
floor settings is not a fair exact-budget comparison; it requires additional
controls or an interpolation/sensitivity study.

Perfect one-step forecasts are an optimistic diagnostic. This study is not
independent trace validation, does not model SLO latency, and does not
identify Alibaba application demand or model residency. Follow-up work
should vary startup delay, forecast error, burst shapes, and reactive
controller parameters, then add multi-model placement.
