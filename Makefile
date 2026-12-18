LEVEL ?= 1
SEED ?= 2026
AGENT ?= my_agent.py
OUT ?= runs/level$(LEVEL)-$(SEED)
.PHONY: setup test eval

setup:
	bash scripts/setup.sh

test:
	.venv/bin/pytest -q

eval: preflight
	@mkdir -p "$(OUT)"
	. scripts/env.sh && .venv/bin/python -m mlm3.gui_agent "$(AGENT)" --level $(LEVEL) --layout random --seed $(SEED) --out "$(OUT)"

.PHONY: preflight validate-parser
preflight:
	. scripts/env.sh && .venv/bin/python scripts/preflight.py

validate-parser:
	. scripts/env.sh && .venv/bin/python scripts/validate_parser.py
