#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

MODEL_PATH="${BEACON_MODEL_PATH:-}"
EXAMPLE_ID="${BEACON_EXAMPLE_ID:-example1}"
TEMPERATURE="${BEACON_TEMPERATURE:-0.0}"
MAX_NEW_TOKENS="${BEACON_MAX_NEW_TOKENS:-81920
}"
MAX_TOOL_CALLS="${BEACON_MAX_TOOL_CALLS:-20}"
TOP_P="${BEACON_TOP_P:-0.8}"
TOP_K="${BEACON_TOP_K:-20}"
REPETITION_PENALTY="${BEACON_REPETITION_PENALTY:-1.0}"
PRESENCE_PENALTY="${BEACON_PRESENCE_PENALTY:-1.5}"
SEED="${BEACON_SEED:-0}"
MAX_MODEL_LEN="${BEACON_MAX_MODEL_LEN:-}"
TENSOR_PARALLEL_SIZE="${BEACON_TENSOR_PARALLEL_SIZE:-}"
GPU_MEMORY_UTILIZATION="${BEACON_GPU_MEMORY_UTILIZATION:-0.9}"
MAX_NUM_SEQS="${BEACON_VLLM_MAX_NUM_SEQS:-1}"
MAX_IMAGE_INPUTS="${BEACON_VLLM_MAX_IMAGE_INPUTS:-24}"
PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
    cat <<'EOF'
Usage:
  bash inference_example/run_inference_example.sh [options]

Required (unless BEACON_MODEL_PATH is already set):
  --model-path PATH              Local Beacon checkpoint directory

Example options:
  --example-id ID                Question JSON basename under inference_example/questions
                                 (default: example1)

Generation options:
  --temperature FLOAT            Sampling temperature (default: 0.1)
  --max-new-tokens INT           Maximum tokens generated per model turn (default: 40960)
  --max-tool-calls INT           Maximum Python-tool rounds (default: 20)
  --max-tool-rounds INT          Alias for --max-tool-calls
  --top-p FLOAT                  Nucleus sampling probability (default: 0.8)
  --top-k INT                    Top-k sampling value (default: 20)
  --repetition-penalty FLOAT     Repetition penalty (default: 1.0)
  --presence-penalty FLOAT       Presence penalty (default: 0.0)
  --seed INT                     vLLM random seed (default: 0)

vLLM options:
  --max-model-len INT            Override model context length
  --tensor-parallel-size INT     Number of visible GPUs used for tensor parallelism
  --gpu-memory-utilization FLOAT Fraction of GPU memory available to vLLM (default: 0.9)
  --max-num-seqs INT             Maximum concurrent sequences (default: 1)
  --max-image-inputs INT         Maximum images in one prompt (default: 24)
  --python PATH                  Python executable (default: $PYTHON_BIN or python)
  -h, --help                     Show this help message

Every option can also be supplied through its corresponding BEACON_* environment
variable. Command-line values take precedence.
EOF
}

die() {
    echo "Error: $*" >&2
    echo "Run with --help for usage." >&2
    exit 2
}

require_value() {
    [[ $# -ge 2 ]] || die "$1 requires a value"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-path)
            require_value "$@"
            MODEL_PATH="$2"
            shift 2
            ;;
        --example-id)
            require_value "$@"
            EXAMPLE_ID="$2"
            shift 2
            ;;
        --temperature)
            require_value "$@"
            TEMPERATURE="$2"
            shift 2
            ;;
        --max-new-tokens)
            require_value "$@"
            MAX_NEW_TOKENS="$2"
            shift 2
            ;;
        --max-tool-calls|--max-tool-rounds)
            require_value "$@"
            MAX_TOOL_CALLS="$2"
            shift 2
            ;;
        --top-p)
            require_value "$@"
            TOP_P="$2"
            shift 2
            ;;
        --top-k)
            require_value "$@"
            TOP_K="$2"
            shift 2
            ;;
        --repetition-penalty)
            require_value "$@"
            REPETITION_PENALTY="$2"
            shift 2
            ;;
        --presence-penalty)
            require_value "$@"
            PRESENCE_PENALTY="$2"
            shift 2
            ;;
        --seed)
            require_value "$@"
            SEED="$2"
            shift 2
            ;;
        --max-model-len)
            require_value "$@"
            MAX_MODEL_LEN="$2"
            shift 2
            ;;
        --tensor-parallel-size)
            require_value "$@"
            TENSOR_PARALLEL_SIZE="$2"
            shift 2
            ;;
        --gpu-memory-utilization)
            require_value "$@"
            GPU_MEMORY_UTILIZATION="$2"
            shift 2
            ;;
        --max-num-seqs)
            require_value "$@"
            MAX_NUM_SEQS="$2"
            shift 2
            ;;
        --max-image-inputs)
            require_value "$@"
            MAX_IMAGE_INPUTS="$2"
            shift 2
            ;;
        --python)
            require_value "$@"
            PYTHON_BIN="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option: $1"
            ;;
    esac
done

[[ -n "${MODEL_PATH}" ]] || die "--model-path or BEACON_MODEL_PATH is required"

export BEACON_MODEL_PATH="${MODEL_PATH}"
export BEACON_EXAMPLE_ID="${EXAMPLE_ID}"
export BEACON_TEMPERATURE="${TEMPERATURE}"
export BEACON_MAX_NEW_TOKENS="${MAX_NEW_TOKENS}"
export BEACON_MAX_TOOL_CALLS="${MAX_TOOL_CALLS}"
export BEACON_TOP_P="${TOP_P}"
export BEACON_TOP_K="${TOP_K}"
export BEACON_REPETITION_PENALTY="${REPETITION_PENALTY}"
export BEACON_PRESENCE_PENALTY="${PRESENCE_PENALTY}"
export BEACON_SEED="${SEED}"
export BEACON_GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION}"
export BEACON_VLLM_MAX_NUM_SEQS="${MAX_NUM_SEQS}"
export BEACON_VLLM_MAX_IMAGE_INPUTS="${MAX_IMAGE_INPUTS}"

if [[ -n "${MAX_MODEL_LEN}" ]]; then
    export BEACON_MAX_MODEL_LEN="${MAX_MODEL_LEN}"
else
    unset BEACON_MAX_MODEL_LEN || true
fi

if [[ -n "${TENSOR_PARALLEL_SIZE}" ]]; then
    export BEACON_TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE}"
else
    unset BEACON_TENSOR_PARALLEL_SIZE || true
fi

echo "Launching Beacon inference with:"
echo "  model_path=${BEACON_MODEL_PATH}"
echo "  example_id=${BEACON_EXAMPLE_ID}"
echo "  temperature=${BEACON_TEMPERATURE}, max_new_tokens=${BEACON_MAX_NEW_TOKENS}, max_tool_calls=${BEACON_MAX_TOOL_CALLS}"
echo "  top_p=${BEACON_TOP_P}, top_k=${BEACON_TOP_K}, seed=${BEACON_SEED}"
echo "  max_model_len=${BEACON_MAX_MODEL_LEN:-auto}, tensor_parallel_size=${BEACON_TENSOR_PARALLEL_SIZE:-all-visible}"
echo "  gpu_memory_utilization=${BEACON_GPU_MEMORY_UTILIZATION}"

cd "${REPO_ROOT}"
exec "${PYTHON_BIN}" -m inference_example.inference_example
