"""Reconstruct the GenTD26 57-second workload trace from local CSV inputs."""
import argparse
from gpuflux.gentd26.data import reconstruct_workload_trace

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--interval-seconds",type=int,default=57)
    a=p.parse_args()
    frame=reconstruct_workload_trace(a.data_dir,a.output_dir,a.interval_seconds)
    print(f"Reconstructed {len(frame)} bins and {len(frame.columns)} metrics")

if __name__=="__main__": main()
