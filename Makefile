LEVEL ?= 1
SEED ?= 2026
AGENT ?= my_agent.py
OUT ?= runs/level$(LEVEL)-$(SEED)
.PHONY: setup test eval

setup:
	bash scripts/setup.sh

test:
	.venv/bin/pytest -q

eval:
	@mkdir -p "$(OUT)"
	. scripts/env.sh && .venv/bin/python -m mlm3.gui_agent "$(AGENT)" --level $(LEVEL) --layout random --seed $(SEED) --out "$(OUT)"
