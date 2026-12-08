import csv
from config import Config
from ui.simulation import Simulation
from ui.export import export_samples

def test_export_after_relocation_while_paused(tmp_path):
    sim=Simulation(Config(n_agents=2))
    sim.advance(5)
    r,q=sim.occupancy_fractions()
    samples=[(0,5,r,q,sim.mean_reward(),True)]
    sim.relocate_rewards()
    path=export_samples(samples,1,sim,tmp_path)
    with path.open() as f:
        rows=list(csv.DictReader(f))
    assert [r["phase"] for r in rows]==["0","1"]
    assert rows[-1]["step"]=="5"
    assert float(rows[-1]["reward_occupancy"])==0
