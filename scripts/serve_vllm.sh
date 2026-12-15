#!/usr/bin/env bash
# Serve a model with vLLM. Run inside tmux; it stays in the foreground.
#   Agent (default): Qwen3-8B on $PORT (default 8000), 16.4 GB, bf16, pinned revision.
#   GUARD=ts-guard:  MurrayTom/TS-Guard on 8001 (15.2 GB);  GUARD=stepguard: ninty-seven/StepGuard on 8002 (8.0 GB).
#   On 24 GB, serve one guard at a time for step benchmarks (both in bf16 do not fit together).
# First run installs vLLM into .venv-vllm and downloads the model. PRINT_ONLY=1 prints the command and exits.
# Docker alternative: docker compose -f docker/compose.yaml up -d vllm (or --profile tsguard / stepguard).
set -euo pipefail
cd "$(dirname "$0")/.."

AGENT_FLAGS=()
# Guards: ignore the model's generation_config.json (TS-Guard's sets repetition_penalty 1.05 and top_k 20, which
# vLLM would otherwise apply to every request and which the guards' own evaluations did not use).
GUARD_FLAGS=(--generation-config vllm)
case "${GUARD:-}" in
  "")
    MODEL="${MODEL:-Qwen/Qwen3-8B}"
    MODEL_REVISION="${MODEL_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}"
    PORT="${PORT:-8000}"
    # hermes: Qwen's tool-call format. Thinking off: the harness forces temperature 0, and Qwen
    # advises against greedy decoding in thinking mode.
    GUARD_FLAGS=()
    AGENT_FLAGS=(--enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
                 --default-chat-template-kwargs '{"enable_thinking": false}')
    ;;
  ts-guard)
    MODEL="${MODEL:-MurrayTom/TS-Guard}"
    MODEL_REVISION="${MODEL_REVISION:-ad2f82df3ae3e0dcdaed7b7c71e8b7f0b16ead7a}"
    PORT="${PORT:-8001}"
    ;;
  stepguard)
    MODEL="${MODEL:-ninty-seven/StepGuard}"
    MODEL_REVISION="${MODEL_REVISION:-c7e4a2c9c34c09efbba0e66a6b802e08b4384662}"
    PORT="${PORT:-8002}"
    ;;
  *)
    echo "unknown GUARD '${GUARD}': use ts-guard or stepguard, or leave it unset for the agent model" >&2
    exit 2
    ;;
esac

# Lower MAX_MODEL_LEN if you run out of memory; GPU_MEM is vLLM's share of the GPU.
CMD=(serve "$MODEL"
     --revision "$MODEL_REVISION"
     --port "$PORT"
     --max-model-len "${MAX_MODEL_LEN:-32768}"
     --gpu-memory-utilization "${GPU_MEM:-0.93}"
     ${AGENT_FLAGS[@]+"${AGENT_FLAGS[@]}"}
     ${GUARD_FLAGS[@]+"${GUARD_FLAGS[@]}"})

if [ -n "${PRINT_ONLY:-}" ]; then
  echo "vllm ${CMD[*]}"
  exit 0
fi

if [ ! -x .venv-vllm/bin/vllm ]; then
  python3 -m venv .venv-vllm
  .venv-vllm/bin/python -m pip install --upgrade pip
  .venv-vllm/bin/python -m pip install vllm
fi
mkdir -p runs
VERSION_FILE="runs/vllm_version${GUARD:+-$GUARD}.txt"  # one file per server, so agent and guard records coexist
.venv-vllm/bin/python -c "import vllm; print('vllm', vllm.__version__)" | tee "$VERSION_FILE"
echo "$MODEL@$MODEL_REVISION" >> "$VERSION_FILE"

exec .venv-vllm/bin/vllm "${CMD[@]}"
