# NeuroNav final submission

## Start here
Use Python 3.10+ from the repository root. Install `python -m pip install -r requirements.txt`. For headless execution, NumPy, Matplotlib and pytest are sufficient; the live interface also needs Pygame.

```sh
python -m pytest -q
python experiment.py --agents 2 --steps 100 --window 50 --seeds 2 --out verification_reproduced
python analyze.py verification_reproduced
python experiment.py --agents 4 --steps 20000 --window 500 --seeds 10 --out reproduced_results
python analyze.py reproduced_results
python -m ui.app
```

The last experiment can take substantial time. Do not overwrite `final_results/`, the supplied archival research dataset. `verification/` contains a newly executed short headless experiment, its configuration, plot, paired summary and logs. The archived statistics were recomputed from the original windows.csv; the two supplied archives contained identical window data. Pilot and validation results are preserved for provenance. The short run is not a scientific replication.

`report/main.tex` is the Overleaf entry point. Upload the standalone Overleaf ZIP and select pdfLaTeX, or compile from `report/`. The source appendix is embedded via listings. Submit the report PDF and the codebase separately as instructed by Jack.

## Before public upload or submission
Confirm the upstream repository URL, author and reuse permission; these are not established in the supplied materials. Confirm author names and reference metadata. No license is asserted for inherited code. The GUI could not be exercised because Pygame was unavailable. See verification logs for test status. The original full experiment was not rerun.
