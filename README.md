# SCOPE · Microscope Copilot

MIC Hackathon 3, challenge 3.12. See [SPEC.md](SPEC.md) for the objective and evaluation rules. This starter contains the environment and an exploratory SEM target detector. The solution entry point my_agent.py remains to be built.

## Run from the repository root

Use Linux with Git, Make, uv, Python 3.12 and the shared libraries for headless Chromium. The setup script fetches pinned upstream Git revisions and the AutoScript wheels, installs the Python environment and downloads the Chromium headless shell. On Ubuntu 24.04 with apt indexes available it can extract missing NSS libraries locally.

```sh
make setup
make test
source scripts/env.sh
.venv/bin/python -m mlm3.gui_agent --help
```

Open the official guide in data/vendor/MLM3_Challenges/gui_agent/README.md. Use .venv/bin/python directly for experiments. The benchmark has additional dependencies installed outside pyproject.toml. The scaffold's tests and example notebook exercise unrelated utilities.

After implementing my_agent.py, run the official tests sequentially because the twins bind fixed ports. Each run starts its own digital twins and saves result.json and stored images under runs/level<level>-<seed>. Set OUT to retain multiple runs with the same seed.

```sh
make eval LEVEL=1 SEED=2026
make eval LEVEL=2 SEED=2026
```

For short experiments after sourcing scripts/env.sh, pass --guis sem --placements 1 to the official command. The score for a subset includes zeros for missing instruments. For offline SEM proposals on an RGB screenshot, run `.venv/bin/python -m mic3.sem_target screenshot.png`. A proposal alone does not establish particle identity or a successful acquisition.
