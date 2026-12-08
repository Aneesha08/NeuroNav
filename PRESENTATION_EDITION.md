# NeuroNav presentation edition
Original approved reward-driven SNN navigation concept retained. No changes to the neural or motor algorithm in this edition.
New dashboard, mouse buttons sharing keyboard handlers, phase-aware CSV export including paused state, paired seed analysis.
Run `python -m ui.app`; M relocates rewards, E exports, Space pauses.
Run `python -m pytest -q`. 22 headless tests passed in 15.92 s before addition of optional SDL smoke test; GUI smoke test requires pygame, unavailable in build environment. On Mac run `python -m pytest -q tests/test_gui_smoke.py`.
Run `python experiment.py --agents 4 --steps 20000 --window 500 --seeds 10 --out final_results` then `python analyze.py final_results`.
Included validation is earlier 3-seed, 2-agent, 2000-step-per-phase experiment, not new training. Reward occupancy after relocation 15.9% vs 0.7083%; mean reward -0.127542 vs -0.048992 (learning worse). Stable learning superiority not established. Do not claim otherwise. Bootstrap intervals with three seeds are exploratory. Credit upstream and verify reuse permissions.
