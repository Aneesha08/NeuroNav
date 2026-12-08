import numpy as np
from config import Config
from ui.simulation import Simulation

def test_relocation_preserves_network_and_agents():
    sim = Simulation(Config())
    sim.advance(2)
    pos = sim.world.pos.copy()
    weights = [a.net.syn_ih.W.copy() for a in sim.agents]
    old = [(r.cx,r.cy) for r in sim.world.regions if r.sign > 0]
    sim.relocate_rewards()
    assert old != [(r.cx,r.cy) for r in sim.world.regions if r.sign > 0]
    assert np.array_equal(pos, sim.world.pos)
    assert all(np.array_equal(w,a.net.syn_ih.W) for w,a in zip(weights,sim.agents))
    assert sim.step_count == 2
    assert sim.occupancy_fractions() == (0.,0.)
    sim.advance(1)
    assert all(0 <= x <= 1 for x in sim.occupancy_fractions())
