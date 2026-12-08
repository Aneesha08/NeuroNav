import numpy as np
from config import Config
from ui.simulation import Simulation
from experiment import run

def test_frozen_parameters():
    sim=Simulation(Config(n_agents=1))
    sim.set_learning(False)
    n=sim.agents[0].net
    w=n.syn_ih.W.copy(); v=n.w_v.copy(); b=n.b_v
    sim.advance(30)
    assert np.array_equal(w,n.syn_ih.W)
    assert np.array_equal(v,n.w_v) and b==n.b_v

def test_paired_experiment_reproducible():
    a=run(2,1,12,5,"learn")
    assert a==run(2,1,12,5,"learn")
    assert len(a)==6 and sum(r["samples"] for r in a)==24
    assert all(0<=r["reward_occupancy"]<=1 for r in a)
