#!/usr/bin/env bash
# Serve the agent model with vLLM on $PORT (default 8000). Run inside tmux; it stays in the foreground.
# First run installs vLLM into .venv-vllm and downloads the model (Qwen3-8B: 16.4 GB, bf16, pinned revision).
# Docker alternative: docker compose -f docker/compose.yaml up -d vllm (same flags).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-Qwen/Qwen3-8B}"
MODEL_REVISION="${MODEL_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}"
PORT="${PORT:-8000}"

if [ ! -x .venv-vllm/bin/vllm ]; then
  python3 -m venv .venv-vllm
  .venv-vllm/bin/python -m pip install --upgrade pip
  .venv-vllm/bin/python -m pip install vllm
fi
mkdir -p runs
.venv-vllm/bin/python -c "import vllm; print('vllm', vllm.__version__)" | tee runs/vllm_version.txt
echo "$MODEL@$MODEL_REVISION" >> runs/vllm_version.txt

# hermes: Qwen's tool-call format. Thinking off: the harness forces temperature 0, and Qwen
# advises against greedy decoding in thinking mode. Lower MAX_MODEL_LEN if you run out of memory.
exec .venv-vllm/bin/vllm serve "$MODEL" \
  --revision "$MODEL_REVISION" \
  --port "$PORT" \
  --max-model-len "${MAX_MODEL_LEN:-32768}" \
  --gpu-memory-utilization "${GPU_MEM:-0.90}" \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
