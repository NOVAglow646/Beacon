# Local checkout of this repository; replace the placeholder or set REPO_ROOT.
export REPO_ROOT="${REPO_ROOT:-/path/to/verl-SAGE}"
cd "$REPO_ROOT"
# Conda environment containing the verl and Beacon dependencies.
conda activate "${CONDA_ENV:-beacon_train}"
unset PYTORCH_CUDA_ALLOC_CONF
unset ATTN_IMPLEMENTATION
export NCCL_DEBUG=INFO
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576
export TORCH_NCCL_DESYNC_DEBUG=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-500}"
export HYDRA_FULL_ERROR=1
# Weights & Biases credential; set this in the environment before online runs.
export WANDB_API_KEY="${WANDB_API_KEY:-YOUR_WANDB_API_KEY}"
export WANDB_MODE=online
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-300}"
if [ $# -gt 0 ]; then
  export GEMINI_CALL_MODE="$1"
fi
export GEMINI_CALL_MODE="${GEMINI_CALL_MODE:-gemini_new}"
# OpenAI-compatible Gemini endpoint and credentials supplied by your provider.
export GEMINI_NEW_BASE_URL="${GEMINI_NEW_BASE_URL:-https://YOUR_GEMINI_GATEWAY/v1}"
export GEMINI_NEW_OPENAI_API_KEY="${GEMINI_NEW_OPENAI_API_KEY:-YOUR_OPENAI_COMPATIBLE_API_KEY}"
# Optional provider-specific gateway headers.
export GEMINI_NEW_X_API_KEY="${GEMINI_NEW_X_API_KEY:-YOUR_GATEWAY_API_KEY}"
export GEMINI_NEW_X_KS_USER_KEY="${GEMINI_NEW_X_KS_USER_KEY:-YOUR_GATEWAY_USER_KEY}"
export GEMINI_NEW_X_KS_BIZ_SCENE="${GEMINI_NEW_X_KS_BIZ_SCENE:-YOUR_GATEWAY_BIZ_SCENE}"
# Judge API credential; GEMINI_API_KEY is accepted as a shared fallback.
export GEMINI_JUDGE_API_KEY="${GEMINI_JUDGE_API_KEY:-${GEMINI_API_KEY:-YOUR_GEMINI_API_KEY}}"
export NUM_GPUS="${NUM_GPUS:-8}"
export NNODES="${NNODES:-8}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"  # e.g. "0,1"
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-1}"
export SP_SIZE="${SP_SIZE:-1}"
export VERSION="${VERSION:-beacon-datav2_all_nnodes${NNODES}}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
export BUFFER_ADDITIONAL_ROLLOUT_TRAIN_BATCH_SIZE="${BUFFER_ADDITIONAL_ROLLOUT_TRAIN_BATCH_SIZE:-64}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-128}" # to reduce staleness, TRAIN_BATCH_SIZE == PPO_MINI_BATCH_SIZE
export PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-2}"
export LOGPROB_MICRO_BATCH_SIZE_PER_GPU="${LOGPROB_MICRO_BATCH_SIZE_PER_GPU:-2}"
export MAX_LEN="${MAX_LEN:-30720}"
export TOKEN_BUDGET_MARGIN_PER_GPU="${TOKEN_BUDGET_MARGIN_PER_GPU:-10240}"
export MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-$MAX_LEN}"
export LOGPROB_TOKEN_BUDGET_PER_GPU="${LOGPROB_TOKEN_BUDGET_PER_GPU:-$MAX_LEN}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-20480}"
export MAX_RESPONSE_LENGTH="$((MAX_LEN - MAX_PROMPT_LENGTH))"
export MAX_MODEL_LEN="${MAX_LEN}"
export ACTOR_TOKEN_BUDGET_PER_GPU="${ACTOR_TOKEN_BUDGET_PER_GPU:-$((MAX_TOKEN_LEN_PER_GPU + TOKEN_BUDGET_MARGIN_PER_GPU))}"
export REF_LOGPROB_TOKEN_BUDGET_PER_GPU="${REF_LOGPROB_TOKEN_BUDGET_PER_GPU:-$((LOGPROB_TOKEN_BUDGET_PER_GPU + TOKEN_BUDGET_MARGIN_PER_GPU))}"
export ROLLOUT_LOGPROB_TOKEN_BUDGET_PER_GPU="${ROLLOUT_LOGPROB_TOKEN_BUDGET_PER_GPU:-$((LOGPROB_TOKEN_BUDGET_PER_GPU + TOKEN_BUDGET_MARGIN_PER_GPU))}"
export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-$((MAX_TOKEN_LEN_PER_GPU + TOKEN_BUDGET_MARGIN_PER_GPU))}"
export ROLLOUT_TP="${ROLLOUT_TP:-1}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.65}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export VAL_ROLLOUT_N="${VAL_ROLLOUT_N:-1}"
export VAL_MAX_RESPONSE_LENGTH="${VAL_MAX_RESPONSE_LENGTH:-20480}"
export VAL_MAX_TOOL_CALLS="${VAL_MAX_TOOL_CALLS:-15}"
export ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-False}"
export ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-False}"
export ACTOR_ACTIVATION_OFFLOAD="${ACTOR_ACTIVATION_OFFLOAD:-False}"
export ENABLE_GRADIENT_CHECKPOINTING="${ENABLE_GRADIENT_CHECKPOINTING:-True}"
export ACTOR_FREEZE_VISION_TOWER="${ACTOR_FREEZE_VISION_TOWER:-True}"
export AGENT_LOOP_NUM_WORKERS="${AGENT_LOOP_NUM_WORKERS:-64}"
export MAX_TOOL_CALLS="${MAX_TOOL_CALLS:-12}"
export LR="${LR:-1e-6}"
export LOSS_MODE="${LOSS_MODE:-vanilla}"
export LOSS_AGG_MODE="${LOSS_AGG_MODE:-token-mean}"
export RUN_ALGO_TAG="${RUN_ALGO_TAG:-beacon}"
export BEACON_FORMAT_WEIGHT="${BEACON_FORMAT_WEIGHT:-0.1}"
export BEACON_ADAPTIVE_WEIGHT="${BEACON_ADAPTIVE_WEIGHT:-0.9}"
export FILTER_MODE="${FILTER_MODE:-acc}"
export CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.2}"
export CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.2}"
export MAX_PIXELS="${MAX_PIXELS:-20971520}" # 2048 * 1024
export TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-256}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
export TEST_FREQ="${TEST_FREQ:-5}"
export SAVE_FREQ="${SAVE_FREQ:-5}"
export MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-20}"
export MAX_CRITIC_CKPT_TO_KEEP="${MAX_CRITIC_CKPT_TO_KEEP:-1}"
export BEACON_MAX_NUM_GEN_BATCHES="${BEACON_MAX_NUM_GEN_BATCHES:-30}"
export BEACON_DEBUG="${BEACON_DEBUG:-1}"
export DATA_SOURCE="${DATA_SOURCE:-Vero_stem}"
export QWEN_AGENT_CACHE_FILTERED="${QWEN_AGENT_CACHE_FILTERED:-1}"
# Stores converted and length-filtered QwenAgentDataset records. Reusing this
# directory avoids repeating dataset preprocessing; it is safe to delete and rebuild.
export DATASET_CACHE_DIR="${DATASET_CACHE_DIR:-/path/to/qwen-agent-cache}"
export ATTN_IMPLEMENTATION=flash_attention_2
export VERL_DEBUG_VISION_INFO="${VERL_DEBUG_VISION_INFO:-0}"
export VERL_DEBUG_VISION_INFO_MAX_LOGS="${VERL_DEBUG_VISION_INFO_MAX_LOGS:-24}"
export VERL_DEBUG_VISION_DATASET="${VERL_DEBUG_VISION_DATASET:-0}"
export VERL_DEBUG_VISION_DATASET_MAX_LOGS="${VERL_DEBUG_VISION_DATASET_MAX_LOGS:-24}"
export VERL_DEBUG_AGENT_LOOP_STAGE="${VERL_DEBUG_AGENT_LOOP_STAGE:-0}"
export VERL_DEBUG_AGENT_LOOP_STAGE_MAX_LOGS="${VERL_DEBUG_AGENT_LOOP_STAGE_MAX_LOGS:-512}"
export VERL_DEBUG_TOOL_PREVIEW_MAX_CHARS="${VERL_DEBUG_TOOL_PREVIEW_MAX_CHARS:-20000}"
# Local executor for model-generated Python. `process` keeps notebook state in
# a child process per trajectory; timeout is applied to each individual tool call.
export VERL_SANDBOX_EXEC_TIMEOUT="${VERL_SANDBOX_EXEC_TIMEOUT:-60}"
export VERL_SANDBOX_EXEC_MODE="${VERL_SANDBOX_EXEC_MODE:-process}"
export VERL_SANDBOX_MP_CONTEXT="${VERL_SANDBOX_MP_CONTEXT:-fork}"
# Seconds to wait after terminating a timed-out worker before force-killing it.
export VERL_SANDBOX_KILL_GRACE_SECONDS="${VERL_SANDBOX_KILL_GRACE_SECONDS:-2}"
# Writable working directory for files created by sandboxed Python.
export VERL_SANDBOX_OUTPUT_DIR="${VERL_SANDBOX_OUTPUT_DIR:-sandbox_outputs}"
export VERL_AGENT_GENERATE_TIMEOUT="${VERL_AGENT_GENERATE_TIMEOUT:-1200}" # max time for a single assistant generation turn, including vllm receiving, prefill, decode, return TokenOutput. It doesn't include tool execution time.
export VERL_AGENT_ABORT_TIMEOUT="${VERL_AGENT_ABORT_TIMEOUT:-30}"
export VERL_AGENT_TRAJECTORY_TIMEOUT="${VERL_AGENT_TRAJECTORY_TIMEOUT:-1200}"
export VERL_AGENT_TRAJECTORY_LOG_INTERVAL="${VERL_AGENT_TRAJECTORY_LOG_INTERVAL:-0}"
export VERL_AGENT_LOOP_MAX_CONCURRENT_TRAJECTORIES="${VERL_AGENT_LOOP_MAX_CONCURRENT_TRAJECTORIES:-16}"
export VERL_DEBUG_POSITION_IDS="${VERL_DEBUG_POSITION_IDS:-0}"
export VERL_DEBUG_POSITION_IDS_MAX_LOGS="${VERL_DEBUG_POSITION_IDS_MAX_LOGS:-128}"
export GEMINI_JUDGE_ENABLE="${GEMINI_JUDGE_ENABLE:-1}"
export GEMINI_JUDGE_LOG_RESULT="${GEMINI_JUDGE_LOG_RESULT:-0}"
export GEMINI_JUDGE_MODEL="${GEMINI_JUDGE_MODEL:-pa/gemini-3.1-pro-preview}"
if [ "$GEMINI_CALL_MODE" = "gemini_new" ] || [ "$GEMINI_CALL_MODE" = "new" ] || [ "$GEMINI_CALL_MODE" = "kigress" ]; then
  export GEMINI_JUDGE_BASE_URL="${GEMINI_JUDGE_BASE_URL:-$GEMINI_NEW_BASE_URL}"
else
  export GEMINI_JUDGE_BASE_URL="${GEMINI_JUDGE_BASE_URL:-https://api.novita.ai/openai}"
fi
export GEMINI_JUDGE_MAX_TOKENS="${GEMINI_JUDGE_MAX_TOKENS:-512}"
export BEACON_HINTER_MODEL="${BEACON_HINTER_MODEL:-pa/gemini-3.1-pro-preview}"
export BEACON_HINTER_MAX_ATTEMPTS="${BEACON_HINTER_MAX_ATTEMPTS:-3}"
export BEACON_HINTER_MAX_WORKERS="${BEACON_HINTER_MAX_WORKERS:-32}"
export SINGLE_HINT_TIMEOUT="${SINGLE_HINT_TIMEOUT:-240}"
export BEACON_HINTER_EXTRACT_MODE="${BEACON_HINTER_EXTRACT_MODE:-tool_sequence_with_intent}"
export BEACON_HINTER_EXTRACT_SUBGOALS="${BEACON_HINTER_EXTRACT_SUBGOALS:-1}"
export BEACON_HINTER_MAX_TOOL_CALLS="${BEACON_HINTER_MAX_TOOL_CALLS:-15}"
export BEACON_HINTER_THINKING_LEVEL="${BEACON_HINTER_THINKING_LEVEL:-high}"
export BEACON_HINTER_BASE_URL="${BEACON_HINTER_BASE_URL:-$GEMINI_JUDGE_BASE_URL}"
export HINT_MODE="${HINT_MODE:-structured}"
export ACC_REWARD_VERSION="${ACC_REWARD_VERSION:-acc_reward_v2}"
export HINT_CACHE="${HINT_CACHE:-1}"
export BEACON_HINTER_CACHE_ENABLE="${BEACON_HINTER_CACHE_ENABLE:-$HINT_CACHE}"
export BEACON_HINTER_PROMPT_VERSION="${BEACON_HINTER_PROMPT_VERSION:-structured_hint_v2}"
# Stores successful Gemini-generated hints in JSONL form. Keep this directory
# persistent (and shared across nodes when possible) to avoid repeated API calls.
export BEACON_HINTER_CACHE_DIR="${BEACON_HINTER_CACHE_DIR:-/path/to/hint-cache}"
mkdir -p "$BEACON_HINTER_CACHE_DIR"
export BEACON_HINTER_CACHE_PATH="${BEACON_HINTER_CACHE_PATH:-$BEACON_HINTER_CACHE_DIR/${DATA_SOURCE}_${HINT_MODE}_${BEACON_HINTER_EXTRACT_MODE}_${ACC_REWARD_VERSION}.jsonl}"
export VERL_DEBUG_LOG_PROB="${VERL_DEBUG_LOG_PROB:-1}"
export VERL_DEBUG_LOG_PROB_RANKS="${VERL_DEBUG_LOG_PROB_RANKS:-all}"
export VERL_DEBUG_LOG_PROB_MAX_MICRO_BATCH_LOGS="${VERL_DEBUG_LOG_PROB_MAX_MICRO_BATCH_LOGS:-8}"
export VERL_DEBUG_TRAIN_SANITY="${VERL_DEBUG_TRAIN_SANITY:-1}"
export VERL_DEBUG_TRAIN_UPDATE="${VERL_DEBUG_TRAIN_UPDATE:-1}"
export VERL_DEBUG_TRAIN_UPDATE_RANKS="${VERL_DEBUG_TRAIN_UPDATE_RANKS:-0}"
export VERL_DEBUG_TRAIN_UPDATE_MAX_PARAMS="${VERL_DEBUG_TRAIN_UPDATE_MAX_PARAMS:-8}"
if [ -z "${WANDB_API_KEY:-}" ] && [ -z "${WANDB_MODE:-}" ]; then
  export WANDB_MODE=offline
fi
# Input weights used to initialize the actor, reference model, and SGLang rollout.
# Point this at a Hugging Face-format base model or an exported training model,
# for example /path/to/Qwen3-VL-8B-Instruct or
# /path/to/checkpoints/global_step_80/huggingface. This is an input path; new
# checkpoints are written under WORK_DIR instead.
export MODEL_PATH="${MODEL_PATH:-/path/to/base-or-exported-huggingface-model}"
if [ -d "$MODEL_PATH/huggingface" ]; then
  export TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_PATH/huggingface}"
  export HF_CONFIG_PATH="${HF_CONFIG_PATH:-$MODEL_PATH/huggingface}"
else
  export TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_PATH}"
  export HF_CONFIG_PATH="${HF_CONFIG_PATH:-$TOKENIZER_PATH}"
fi
export DATASET_NAME="${DATASET_NAME:-$DATA_SOURCE}"
DATASET_NAMES_YAML='["MUIRBENCH","HRScene","MMMU","Geometry3K","AgentVista","CVBench","OlympiadBench","GameQA-5K","Vero_chart_ocr","Vero_counting_grounding","Vero_knowledge_recognition","Vero_spatial_action","Vero_stem"]'
ACTOR_PARAM_OFFLOAD_TAG="${ACTOR_PARAM_OFFLOAD:0:1}"
ACTOR_OPTIMIZER_OFFLOAD_TAG="${ACTOR_OPTIMIZER_OFFLOAD:0:1}"
ACTOR_ACTIVATION_OFFLOAD_TAG="${ACTOR_ACTIVATION_OFFLOAD:0:1}"
ENABLE_GRADIENT_CHECKPOINTING_TAG="${ENABLE_GRADIENT_CHECKPOINTING:0:1}"
ACTOR_FREEZE_VISION_TOWER_TAG="${ACTOR_FREEZE_VISION_TOWER:0:1}"
HINT_SUBGOALS_TAG="${BEACON_HINTER_EXTRACT_SUBGOALS:0:1}"
RUN_NAME="${RUN_NAME:-${RUN_ALGO_TAG}-c${CLIP_RATIO_LOW}_${CLIP_RATIO_HIGH}-lr${LR}-tb${TRAIN_BATCH_SIZE}-rn${ROLLOUT_N}-tp${ROLLOUT_TP}-ml${MAX_MODEL_LEN}-rtok${ROLLOUT_LOGPROB_TOKEN_BUDGET_PER_GPU}-fw${BEACON_FORMAT_WEIGHT}-adw${BEACON_ADAPTIVE_WEIGHT}-fm${FILTER_MODE}-hm${HINT_MODE}-g${BEACON_MAX_NUM_GEN_BATCHES}-${ACC_REWARD_VERSION}}"
# Writable output root for this training run. Checkpoints and the resume tracker
# are stored in $WORK_DIR/checkpoints. Because verl defaults to resume_mode=auto,
# reusing a WORK_DIR that already contains checkpoints resumes its latest step;
# choose a new/empty directory when starting a separate run.
export WORK_DIR="${WORK_DIR:-/path/to/training-output/$VERSION/$RUN_NAME}"
export RUNTIME_TRACE_SAVE="${RUNTIME_TRACE_SAVE:-0}"
export RUNTIME_TRACE_ROOT="${RUNTIME_TRACE_ROOT:-runtime_results/$RUN_NAME}"
export RUNTIME_TRACE_SAMPLES_PER_STEP="${RUNTIME_TRACE_SAMPLES_PER_STEP:-3}"

TRAIN_FILES_YAML="${TRAIN_FILES_YAML:-$DATASET_NAMES_YAML}"
VAL_FILES_YAML="${VAL_FILES_YAML:-$DATASET_NAMES_YAML}"

mkdir -p "$WORK_DIR/checkpoints"

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=beacon \
  +algorithm.beacon_format_weight="$BEACON_FORMAT_WEIGHT" \
  +algorithm.beacon_adaptive_weight="$BEACON_ADAPTIVE_WEIGHT" \
  +algorithm.hint_mode="$HINT_MODE" \
  +algorithm.filter_mode="$FILTER_MODE" \
  actor_rollout_ref.actor.policy_loss.loss_mode="$LOSS_MODE" \
  +algorithm.filter_groups.enable=True \
  +algorithm.filter_groups.metric=acc \
  +algorithm.filter_groups.max_num_gen_batches="$BEACON_MAX_NUM_GEN_BATCHES" \
  reward.custom_reward_function.path="$PWD/custom_examples/Beacon/reward.py" \
  reward.custom_reward_function.name=compute_score \
  data.train_files="$TRAIN_FILES_YAML" \
  data.val_files="$VAL_FILES_YAML" \
  data.train_max_samples="$TRAIN_MAX_SAMPLES" \
  data.val_max_samples="$VAL_MAX_SAMPLES" \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.buffer_additional_rollout_train_batch_size="$BUFFER_ADDITIONAL_ROLLOUT_TRAIN_BATCH_SIZE" \
  data.max_prompt_length="$MAX_PROMPT_LENGTH" \
  data.max_response_length="$MAX_RESPONSE_LENGTH" \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  data.return_raw_chat=True \
  data.return_multi_modal_inputs=False \
  data.seed=42 \
  +data.qwen_agent_cache_filtered="$QWEN_AGENT_CACHE_FILTERED" \
  +data.qwen_agent_cache_dir="$DATASET_CACHE_DIR" \
  data.image_key=images \
  data.custom_cls.path="$PWD/verl/utils/dataset/qwen_agent_dataset.py" \
  data.custom_cls.name=QwenAgentDataset \
  data.raw_dataset_processor_name=null \
  data.raw_dataset_data_source=null \
  data.raw_dataset_agent_name=vlmeval_code_sandbox \
  data.raw_dataset_max_pixels="$MAX_PIXELS" \
  data.trust_remote_code=True \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.hf_config_path="$HF_CONFIG_PATH" \
  actor_rollout_ref.model.tokenizer_path="$TOKENIZER_PATH" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing="$ENABLE_GRADIENT_CHECKPOINTING" \
  +actor_rollout_ref.model.override_config.attn_implementation="$ATTN_IMPLEMENTATION" \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size="$SP_SIZE" \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.optim.lr="$LR" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$PPO_MICRO_BATCH_SIZE_PER_GPU" \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$ACTOR_TOKEN_BUDGET_PER_GPU" \
  actor_rollout_ref.actor.clip_ratio_low="$CLIP_RATIO_LOW" \
  actor_rollout_ref.actor.clip_ratio_high="$CLIP_RATIO_HIGH" \
  actor_rollout_ref.actor.loss_agg_mode="$LOSS_AGG_MODE" \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.calculate_entropy=False \
  actor_rollout_ref.actor.fsdp_config.param_offload="$ACTOR_PARAM_OFFLOAD" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$ACTOR_OPTIMIZER_OFFLOAD" \
  actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.actor.freeze_vision_tower="$ACTOR_FREEZE_VISION_TOWER" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$LOGPROB_MICRO_BATCH_SIZE_PER_GPU" \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$ROLLOUT_LOGPROB_TOKEN_BUDGET_PER_GPU" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP" \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEMORY_UTILIZATION" \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
  actor_rollout_ref.rollout.max_num_batched_tokens="$ROLLOUT_MAX_NUM_BATCHED_TOKENS" \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.val_kwargs.n="$VAL_ROLLOUT_N" \
  +actor_rollout_ref.rollout.val_response_length="$VAL_MAX_RESPONSE_LENGTH" \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.max_tool_calls="$MAX_TOOL_CALLS" \
  +actor_rollout_ref.rollout.multi_turn.val_max_tool_calls="$VAL_MAX_TOOL_CALLS" \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
  actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=ignore_strippable \
  actor_rollout_ref.rollout.multi_turn.use_inference_chat_template=False \
  actor_rollout_ref.rollout.agent.default_agent_loop=vlmeval_code_sandbox \
  actor_rollout_ref.rollout.agent.num_workers="$AGENT_LOOP_NUM_WORKERS" \
  actor_rollout_ref.ref.strategy=fsdp2 \
  actor_rollout_ref.ref.ulysses_sequence_parallel_size="$SP_SIZE" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$LOGPROB_MICRO_BATCH_SIZE_PER_GPU" \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$REF_LOGPROB_TOKEN_BUDGET_PER_GPU" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.model.enable_activation_offload="$ACTOR_ACTIVATION_OFFLOAD" \
  algorithm.use_kl_in_reward=False \
  trainer.critic_warmup=0 \
  trainer.logger='["console","wandb"]' \
  trainer.project_name='vlmeval_code_sandbox_vero' \
  trainer.experiment_name="$VERSION-$RUN_NAME" \
  trainer.default_local_dir="$WORK_DIR/checkpoints" \
  +trainer.log_train_rollout_samples=10 \
  +trainer.log_val_rollout_samples=10 \
  +trainer.log_train_rollout_max_chars=6000 \
  +trainer.runtime_trace_enable="$RUNTIME_TRACE_SAVE" \
  +trainer.runtime_trace_dir="$RUNTIME_TRACE_ROOT" \
  +trainer.runtime_trace_samples_per_step="$RUNTIME_TRACE_SAMPLES_PER_STEP" \
  trainer.n_gpus_per_node=$NUM_GPUS \
  trainer.nnodes=$NNODES \
  +ray_kwargs.ray_init.address="$RAY_ADDRESS" \
  +ray_kwargs.ray_init.runtime_env.env_vars.WANDB_INIT_TIMEOUT="'$WANDB_INIT_TIMEOUT'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.WANDB_MODE="$WANDB_MODE" \
  +ray_kwargs.ray_init.runtime_env.env_vars.RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="'$RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.CUDA_VISIBLE_DEVICES="'$CUDA_VISIBLE_DEVICES'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="'$TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_SANDBOX_EXEC_TIMEOUT="'$VERL_SANDBOX_EXEC_TIMEOUT'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_SANDBOX_EXEC_MODE="$VERL_SANDBOX_EXEC_MODE" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_SANDBOX_MP_CONTEXT="$VERL_SANDBOX_MP_CONTEXT" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_SANDBOX_KILL_GRACE_SECONDS="'$VERL_SANDBOX_KILL_GRACE_SECONDS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_SANDBOX_OUTPUT_DIR="'$VERL_SANDBOX_OUTPUT_DIR'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_AGENT_GENERATE_TIMEOUT="'$VERL_AGENT_GENERATE_TIMEOUT'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_AGENT_ABORT_TIMEOUT="'$VERL_AGENT_ABORT_TIMEOUT'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_AGENT_TRAJECTORY_TIMEOUT="'$VERL_AGENT_TRAJECTORY_TIMEOUT'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_AGENT_TRAJECTORY_LOG_INTERVAL="'$VERL_AGENT_TRAJECTORY_LOG_INTERVAL'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_AGENT_LOOP_MAX_CONCURRENT_TRAJECTORIES="'$VERL_AGENT_LOOP_MAX_CONCURRENT_TRAJECTORIES'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEBUG_POSITION_IDS="'$VERL_DEBUG_POSITION_IDS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEBUG_POSITION_IDS_MAX_LOGS="'$VERL_DEBUG_POSITION_IDS_MAX_LOGS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_JUDGE_ENABLE="'$GEMINI_JUDGE_ENABLE'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_CALL_MODE="'$GEMINI_CALL_MODE'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_NEW_BASE_URL="'$GEMINI_NEW_BASE_URL'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_NEW_OPENAI_API_KEY="'$GEMINI_NEW_OPENAI_API_KEY'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_NEW_X_API_KEY="'$GEMINI_NEW_X_API_KEY'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_NEW_X_KS_USER_KEY="'$GEMINI_NEW_X_KS_USER_KEY'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_NEW_X_KS_BIZ_SCENE="'$GEMINI_NEW_X_KS_BIZ_SCENE'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_JUDGE_LOG_RESULT="'$GEMINI_JUDGE_LOG_RESULT'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_JUDGE_MODEL="'$GEMINI_JUDGE_MODEL'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_JUDGE_BASE_URL="'$GEMINI_JUDGE_BASE_URL'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_JUDGE_MAX_TOKENS="'$GEMINI_JUDGE_MAX_TOKENS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.GEMINI_JUDGE_API_KEY="'$GEMINI_JUDGE_API_KEY'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.ACC_REWARD_VERSION="'$ACC_REWARD_VERSION'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_MODEL="'$BEACON_HINTER_MODEL'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_MAX_ATTEMPTS="'$BEACON_HINTER_MAX_ATTEMPTS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_MAX_WORKERS="'$BEACON_HINTER_MAX_WORKERS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.SINGLE_HINT_TIMEOUT="'$SINGLE_HINT_TIMEOUT'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_EXTRACT_MODE="'$BEACON_HINTER_EXTRACT_MODE'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_EXTRACT_SUBGOALS="'$BEACON_HINTER_EXTRACT_SUBGOALS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_MAX_TOOL_CALLS="'$BEACON_HINTER_MAX_TOOL_CALLS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_THINKING_LEVEL="'$BEACON_HINTER_THINKING_LEVEL'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_BASE_URL="'$BEACON_HINTER_BASE_URL'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_CACHE_ENABLE="'$BEACON_HINTER_CACHE_ENABLE'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_CACHE_PATH="'$BEACON_HINTER_CACHE_PATH'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_HINTER_PROMPT_VERSION="'$BEACON_HINTER_PROMPT_VERSION'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.BEACON_DEBUG="'$BEACON_DEBUG'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEBUG_LOG_PROB="'$VERL_DEBUG_LOG_PROB'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEBUG_LOG_PROB_RANKS="'$VERL_DEBUG_LOG_PROB_RANKS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEBUG_LOG_PROB_MAX_MICRO_BATCH_LOGS="'$VERL_DEBUG_LOG_PROB_MAX_MICRO_BATCH_LOGS'" \
  trainer.val_before_train="$VAL_BEFORE_TRAIN" \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.max_actor_ckpt_to_keep="$MAX_ACTOR_CKPT_TO_KEEP" \
  trainer.max_critic_ckpt_to_keep="$MAX_CRITIC_CKPT_TO_KEEP" \
  trainer.test_freq="$TEST_FREQ" \
  trainer.total_epochs=2
