"""Non-circular moving-block bootstrap and Holm multiple-testing correction."""
import numpy as np

def moving_block_bootstrap(differences, block_length, repetitions, rng=None, confidence=0.95):
    """Resample contiguous non-wrapping blocks; return mean, CI and bootstrap means."""
    x = np.asarray(differences, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("differences must be a finite non-empty 1-D array")
    if block_length < 1 or block_length > len(x) or repetitions < 1:
        raise ValueError("Invalid block_length or repetitions")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    rng = rng or np.random.default_rng()
    starts = np.arange(0, len(x)-block_length+1)
    n_blocks = int(np.ceil(len(x)/block_length))
    estimates = np.empty(repetitions)
    for b in range(repetitions):
        sampled = []
        for _ in range(n_blocks):
            start = int(rng.choice(starts))
            sampled.extend(x[start:start+block_length])
        estimates[b] = np.mean(sampled[:len(x)])
    alpha = (1-confidence)/2
    lower, upper = np.quantile(estimates, [alpha, 1-alpha])
    return float(x.mean()), float(lower), float(upper), estimates

def holm_adjust(p_values):
    """Holm step-down adjusted p-values in original input order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any((p < 0)|(p > 1)):
        raise ValueError("p_values must be a non-empty finite 1-D array in [0, 1]")
    order = np.argsort(p); adjusted = np.empty(len(p)); running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p)-rank)*p[index])
        adjusted[index] = min(running, 1.0)
    return adjusted
