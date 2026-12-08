"""Export live phase measurements, including the current state when paused."""
import csv
from pathlib import Path
from datetime import datetime

def export_samples(samples, phase, sim, directory="exports"):
    path = Path(directory) / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    r, q = sim.occupancy_fractions()
    current = (phase, sim.step_count, r, q, sim.mean_reward(), sim.learning_enabled)
    rows = list(samples)
    if not rows or rows[-1] != current:
        rows.append(current)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase","step","reward_occupancy","penalty_occupancy","mean_reward_ema","learning"])
        writer.writerows(rows)
    return path
