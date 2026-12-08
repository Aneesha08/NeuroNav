"""Summarize independent paired seeds; windows are not independent replicates."""
import argparse, csv
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("directory",default="results",nargs="?")
    args=ap.parse_args()
    folder=Path(args.directory)
    with (folder/"windows.csv").open() as f: rows=list(csv.DictReader(f))
    output=[]
    for phase in ("initial","relocated"):
        for metric in ("reward_occupancy","penalty_occupancy","mean_reward","spikes_per_agent_step"):
            diffs=[]
            for seed in sorted({r["seed"] for r in rows}):
                means=[]
                for mode in ("learn","frozen"):
                    subset=[r for r in rows if r["seed"]==seed and r["phase"]==phase and r["mode"]==mode]
                    means.append(np.average([float(r[metric]) for r in subset],weights=[int(r["samples"]) for r in subset]))
                diffs.append(means[0]-means[1])
            rng=np.random.default_rng(42)
            boot=rng.choice(diffs,(10000,len(diffs)),replace=True).mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            output.append(dict(phase=phase,metric=metric,seeds=len(diffs),paired_difference=np.mean(diffs),bootstrap_low=lo,bootstrap_high=hi,positive_seeds=sum(x>0 for x in diffs)))
    with (folder/"paired_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    print("Saved paired_summary.csv; bootstrap intervals are exploratory, especially for small seed counts.")
if __name__=="__main__": main()
