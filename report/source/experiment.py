"""Paired-seed reward relocation experiment; no alternate motor controller."""
import argparse, csv, json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from config import Config
from ui.simulation import Simulation

def run(seed, agents, steps, window, mode):
    cfg = Config(seed=seed, n_agents=agents, region_drift=0)
    sim = Simulation(cfg)
    sim.set_learning(mode == "learn")
    rows = []
    for phase in ("initial", "relocated"):
        if phase == "relocated":
            sim.relocate_rewards()
        for start in range(0, steps, window):
            reward = spikes = 0.
            sim.reset_metrics()
            n = min(window, steps-start)
            for _ in range(n):
                sim.step_once()
                reward += sum(a.net.last_R for a in sim.agents)
                spikes += sum(a.net.hidden_spikes.sum()+a.net.output_spikes.sum() for a in sim.agents)
            r, q = sim.occupancy_fractions()
            rows.append(dict(seed=seed, mode=mode, phase=phase, step=start+n,
                             samples=n*agents, reward_occupancy=r, penalty_occupancy=q,
                             mean_reward=reward/(n*agents), spikes_per_agent_step=spikes/(n*agents)))
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key, default in [("agents",4),("steps",2000),("window",200),("seeds",10)]:
        ap.add_argument("--"+key,type=int,default=default)
    ap.add_argument("--out",default="results")
    a=ap.parse_args()
    if min(a.agents,a.steps,a.window,a.seeds)<1: ap.error("counts must be positive")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in range(a.seeds):
        for mode in ("learn","frozen"):
            rows.extend(run(seed,a.agents,a.steps,a.window,mode))
    with (out/"windows.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/"config.json").write_text(json.dumps(dict(arguments=vars(a),config=asdict(Config(n_agents=a.agents,region_drift=0))),indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for ax,key in zip(axes,("reward_occupancy","penalty_occupancy")):
        for mode in ("learn","frozen"):
            series=[[r[key] for r in rows if r["seed"]==seed and r["mode"]==mode] for seed in range(a.seeds)]
            x=[r["step"]+(a.steps if r["phase"]=="relocated" else 0) for r in rows if r["seed"]==0 and r["mode"]==mode]
            y=np.array(series)*100
            ax.plot(x,y.mean(0),label=mode)
            ax.fill_between(x,y.mean(0)-y.std(0),y.mean(0)+y.std(0),alpha=.15)
        ax.axvline(a.steps,linestyle="--",color="gray"); ax.set_ylabel(key.replace("_"," ")+" (%)"); ax.legend()
    axes[-1].set_xlabel("Simulation step"); fig.suptitle("Reward relocation | mean ± seed SD")
    fig.tight_layout(); fig.savefig(out/"adaptation.png",dpi=160); plt.close(fig)
if __name__=="__main__": main()
