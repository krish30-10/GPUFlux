"""Generate provenance-labelled expanding-history forecasts from aligned hourly data."""
import argparse
from pathlib import Path
import pandas as pd
from gpuflux.forecast_runner import generate_forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-target-hour", type=int, default=48)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    args = parser.parse_args()
    frame = pd.read_csv(args.aligned)
    forecasts = generate_forecasts(
        frame, first_target_hour=args.first_target_hour,
        ridge_alpha=args.ridge_alpha,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(args.output, index=False)
    print(forecasts.groupby("gpu_type").size().to_string())
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
