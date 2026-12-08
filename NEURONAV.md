# NeuroNav — original SNN edition

Based on the supplied Spiking Neural Network with Reward-Modulated Plasticity repository. Original README and neural implementation retained. Verify upstream author and reuse permissions before distribution.

Run `pip install -r requirements.txt`, then `python -m ui.app`.

New: navy/teal/coral palette, arena grid, phase occupancy dashboard, M to relocate positive regions without resetting weights or agents, E to export sampled phase metrics to exports/. R resets the environment and clears the export buffer. Occupancy is cumulative within each phase; samples are taken once per rendered frame with new simulation steps. Relocation uses the existing world RNG and refreshes sensory and potential caches.

All original neural and motor code is unchanged. No hybrid steering. 19 tests passed; GUI not runtime verified. No claim of improved learning performance.
