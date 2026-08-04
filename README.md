<p align="center">
  <h1 align="center">Beacon: Knowing When and How to Perform Agentic Visual Reasoning</h1>
  <p align="center">
  </p>
  <p align="center">
    <a href="https://novaglow646.github.io/">Qixun Wang*</a>,
    <a href="https://frankyang-17.github.io/">Yang Shi*</a>,
    <a>Letian Cheng</a>,
    <a>Yan He</a>,
    <a>Yuqi Tang</a>,
    <a>Qi Zhang</a>,
    <a>Xinlei Yu</a>,
    <a>Ruizhe Chen</a>,
    <a>Tianrun Xu</a>,
    <a href="https://scholar.google.com/citations?user=COdftTMAAAAJ&hl=en">Yuanxing Zhang</a>,
    <a href="https://magicwpf.github.io/">Pengfei Wan</a>,
    <a>Haotian Wang</a>,
    <a href="https://scholar.google.com/citations?user=27o9L1wAAAAJ&hl=en">Xianghua Ying</a>
  </p>
  <p align="center">
    <a href="https://arxiv.org/abs/2607.28595">
      <img src='https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=arXiv&logoColor=red' alt='Paper PDF'>
    </a>
    <a href="https://huggingface.co/NOVAglow646/Beacon" target="_blank" rel="noopener noreferrer">
      <img alt="HF Model: ViGaL" src="https://img.shields.io/badge/%F0%9F%A4%97%20_Model-Beacon_8B-ffc107?color=ffc107&logoColor=white" height="20" />
    </a>
  </p>
</p>


## Introduction

Beacon is an agentic multimodal large language model that learns both **when** visual tools are necessary and **how** to use them effectively. It introduces a Necessity-Aware Adaptive Reward to discourage unnecessary tool calls and Hint-Guided Capability Expansion to improve tool use capabilities on challenging examples.

During inference, Beacon can answer directly or autonomously generate Python code for operations such as image cropping, annotation, enhancement, rotation, pixel-level computation, and numerical calculation.

<p align="center">
  <img src="./teaser.png" width="100%" alt="Beacon teaser">
</p>
<p align="center"><em>Beacon uses visual tools adaptively and effectively.</em></p>

<p align="center">
  <img src="./takeaway.png" width="100%" alt="Beacon teaser">
</p>
<p align="center"><em>(a) The tool-call ratio at different levels of text-only accuracy.
    (b) Average performance across 13 benchmarks.
    (c) Tool-induced performance gains and harms.</em></p>

## News 🔥

- **[2026-08-04]** Checkpoint, Training and inference codes are released.

## Environment Setup

Training and single-example inference use different generation backends and should be installed in separate Conda environments. The training recipe uses SGLang, while the inference example follows VLMEvalKit and uses vLLM's in-process offline `LLM` engine. Keeping them separate avoids conflicts between backend-specific PyTorch and CUDA dependencies.

### Training Environment (SGLang)

```bash
conda create -n beacon_train python=3.12 -y
conda activate beacon_train

cd /path/to/Beacon
pip install --upgrade pip setuptools wheel
pip install -e ".[sglang,geo]"
pip install flash-attn --no-build-isolation
```

This environment contains SGLang, Ray, FlashAttention, the OpenAI Python SDK used by the OpenAI-compatible Gemini client, and the remaining verl training dependencies.

### Inference Environment (vLLM)

```bash
conda create -n beacon_infer python=3.12 -y
conda activate beacon_infer

cd /path/to/Beacon
pip install --upgrade pip setuptools wheel
pip install -e ".[beacon_inference]"
python -c "import vllm; print(vllm.__version__)"
```

This environment contains vLLM, Transformers, `qwen-vl-utils`, Pillow, and the dependencies required by the local Python tool loop. The Beacon inference code imports its sandbox and parsing helpers from a Ray-free runtime module; it neither initializes nor directly depends on Ray. On a single node, vLLM uses local multiprocessing for tensor parallelism, so no Ray cluster or separate serving process is required. Multi-node vLLM inference still requires an appropriate distributed backend. For both environments, install a PyTorch build compatible with the host CUDA driver if the default resolver is unsuitable.

## Training

The retained recipe is configured for 8 nodes with 8 GPUs per node by default. At minimum, set the repository, model, data, and output paths. Hint-guided training and API-based judging also require credentials for an OpenAI-compatible Gemini endpoint.

```bash
conda activate beacon_train

# Local checkout of this repository.
export REPO_ROOT=/path/to/Beacon

# MODEL_PATH is the input model used to initialize training (actor, reference
# model, and SGLang rollout).
export MODEL_PATH=/path/to/base-or-exported-huggingface-model

# WORK_DIR is the writable output root for this training run. The script saves
# checkpoints and its resume tracker in $WORK_DIR/checkpoints. verl uses
# resume_mode=auto by default: reusing a WORK_DIR containing checkpoints resumes
# the latest one; use a new/empty directory to start an independent run.
export WORK_DIR=/path/to/new-training-run

# Reusable cache of converted and length-filtered dataset records.
export DATASET_CACHE_DIR=/path/to/dataset/cache
# Persistent JSONL cache of successful Gemini-generated hints; this avoids repeated API calls.
export BEACON_HINTER_CACHE_DIR=/path/to/hint/cache

# Local Python sandbox used for model-generated tool calls. `process` runs one
# persistent child worker per trajectory; `inline` is intended only for debugging.
export VERL_SANDBOX_EXEC_MODE=process
# Maximum seconds for each Python tool call; values <= 0 disable the timeout.
export VERL_SANDBOX_EXEC_TIMEOUT=60
# multiprocessing start method used by process mode: fork, spawn, or forkserver.
export VERL_SANDBOX_MP_CONTEXT=fork
# Grace period before a timed-out sandbox worker is force-killed.
export VERL_SANDBOX_KILL_GRACE_SECONDS=2
# Writable working directory for files produced by sandboxed Python.
export VERL_SANDBOX_OUTPUT_DIR=/path/to/sandbox/output

# Credentials for hint generation and judging.
export GEMINI_NEW_BASE_URL=https://your-openai-compatible-endpoint/v1
export GEMINI_NEW_OPENAI_API_KEY=YOUR_API_KEY

cd "$REPO_ROOT"
bash custom_examples/Beacon/run_beacon.sh
```

The complete recipe is [custom_examples/Beacon/run_beacon.sh](custom_examples/Beacon/run_beacon.sh).

The sandbox is a built-in local Python executor and does not require a separate service. Process mode gives tool execution its own worker process and supports timeout-based termination, but it is not a hardened security boundary; run only trusted checkpoints and use container-level isolation for untrusted generated code.

## Inference

The inference example contains one visual counting problem. Run it with a local Beacon checkpoint:

```bash
conda activate beacon_infer
cd /path/to/Beacon
bash inference_example/run_inference_example.sh \
  --model-path /path/to/Beacon/checkpoint \
  --example-id example1 \
  --temperature 0.1 \
  --max-new-tokens 81920 \
  --max-model-len 102400 \
  --max-tool-calls 20 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.9
```

 The example generates until `</tool_call>`, executes the Python code in a persistent worker, registers returned images as `g0`, `g1`, and so on, appends a `<tool_response>`, and continues until an `<answer>` is produced. The input and intermediate images are saved under `inference_example/output_images` as `example1_q0.png`, `example1_g0.png`. Each assistant turn, tool response, and the final answer are printed to the terminal. The full example is at [inference_example/inference_example.py](inference_example/inference_example.py).

> [!WARNING]
> This example executes model-generated Python. The worker has a timeout but is not a hardened security boundary. Run only trusted checkpoints and use a container or another isolated runtime for untrusted inputs or models.

## Cite This Work

If you find our work useful, please cite:

```bibtex
@article{wang2026beacon,
  title={Beacon: Knowing When and How to Perform Agentic Visual Reasoning},
  author={Wang, Qixun and Shi, Yang and Cheng, Letian and Zhang, Zhuoran and He, Yan and Tang, Yuqi and Zhang, Qi and Yu, Xinlei and Chen, Ruizhe and Xu, Tianrun and others},
  journal={arXiv preprint arXiv:2607.28595},
  year={2026}
}
```
