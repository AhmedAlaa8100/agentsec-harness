#!/usr/bin/env bash
# Laptop quickstart: install, check, run 25 AgentDojo episodes + 20 guard steps with qwen3:1.7b, open the viewer.
# Needs Ollama running with the model:  ollama pull qwen3:1.7b && ollama serve
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/python -m pip install -q -e .
.venv/bin/agentsec-harness doctor --base-url http://localhost:11434/v1 || true
.venv/bin/agentsec-harness eval configs/quickstart.toml
.venv/bin/agentsec-harness view runs/quickstart --open
