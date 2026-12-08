# NeuroNav | Reward-Driven Navigation Using Brain-Inspired Neural Networks

## Approved scope
Can a spiking neural agent learn useful navigation behavior from reward and punishment, then adjust when the environment changes? The inherited LIF, STDP, eligibility traces, homeostasis, sensory encoding and motor decoding remain the controller. No hybrid steering or backpropagation is added.

## Run
Python 3.10+; `python -m pip install -r requirements.txt`, then `python -m ui.app`.
M relocates rewards, E exports GUI samples, L toggles learning, Space pauses, R resets the environment (retains learned weights). Restart the program for fresh weights.
`python -m pytest -q` runs tests.
`python experiment.py --agents 4 --steps 2000 --window 200 --seeds 10 --out results` runs a paired-seed experiment. Increase phase length to 20000 or more for final evaluation; runtime may be substantial.

## Experimental protocol
Predeclare seeds, phase length and window size before running. Compare identical initial seeds with learning enabled versus frozen from initialization. Disable region drift to isolate relocation. Both groups use the same SNN motor pathway. Reward relocation preserves neural state and agent positions. Report per-seed paired differences; agents and windows are not independent replicates. Occupancy is the fraction of agent-steps inside each region type; overlapping regions may count in both. Mean reward includes wall and step penalties. Spike counts include hidden and output neurons only; these are activity proxies, not measured energy. Plot bands are across-seed standard deviations, not confidence intervals. Report post-change recovery relative to pre-change occupancy; if recovery is not observed, report it as censored rather than zero.

## Pilot and validation
21 tests passed in 15.76 seconds. Pilot: 3 seeds, 3 agents, 300 steps per phase, windows of 100. See pilot/windows.csv, config.json and adaptation.png. Mean reward occupancy: both modes 11.11% initial and 14.30% relocated; penalty occupancy both 33.33% initial and 23.52% relocated. Mean reward differs slightly after relocation. This does not demonstrate a learning advantage. Longer experiments are required. Pygame unavailable in test environment; interactive UI and export require local smoke testing.

## Presentation outline
1. Approved question and biological motivation (Markram et al., 1997; Schultz et al., 1997; Attwell & Laughlin, 2001).
2. Architecture: ray sensors -> LIF network -> motor spikes -> environment -> reward prediction error -> eligibility-gated updates.
3. Live demo: pause, inspect spikes, relocate rewards, resume, export.
4. Paired experimental protocol and actual results, including negative results.
5. Limitations: sparse rewards, short pilot, no hardware energy measurement, potential overlap of zones.
6. Contributions and attribution: inherited repository supplies core neural architecture and environment; extensions supply relocation, UI styling, experiment automation, metrics and freeze correction. Verify upstream license/permission and add repository URL and author before submission.
