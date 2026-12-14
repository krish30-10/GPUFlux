"""Create an auditable temporal split manifest; does not fit or score models."""
import argparse
from pathlib import Path
import pandas as pd
from gpuflux.temporal_validation import TemporalSplit, build_split_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--train-end", type=int, required=True)
    parser.add_argument("--validation-end", type=int, required=True)
    parser.add_argument("--test-end", type=int, required=True)
    parser.add_argument("--gap-hours", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.aligned)
    split = TemporalSplit(args.train_end, args.validation_end,
                          args.test_end, args.gap_hours)
    manifest = build_split_manifest(frame, split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)
    print(manifest.groupby(["gpu_type", "partition"]).size().to_string())
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
