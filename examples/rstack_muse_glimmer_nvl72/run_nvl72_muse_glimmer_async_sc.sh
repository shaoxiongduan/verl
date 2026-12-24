#!/usr/bin/env bash
# ==============================================================================
# NVL72 (GB200 ARM64) Disaggregated separate_async + Score Centering RL Script
# for Muse-Glimmer-1.5-30B (Dense VLM, 52L 3xSWA+1xNoPE) + rstack v12.5
#
# Supports:
#   - 2-node (8xGB200) 4T + 4R smoke / validation:
#       TRAINER_NNODES=1 TRAINER_NGPUS=4 ROLLOUT_NNODES=1 ROLLOUT_NGPUS=4
#       SP=2 TP=1 (4x TP=1 standalone vLLM)
#   - 4-node (16xGB200) 8T + 8R production:
#       TRAINER_NNODES=2 TRAINER_NGPUS=4 ROLLOUT_NNODES=2 ROLLOUT_NGPUS=4
#       SP=2 TP=1 (8x TP=1 standalone vLLM)
#
# Engine: verl (FSDP2 + FA4 flash_attn.cute + use_remove_padding=True +
#         use_fused_kernels=True [triton, folds output_multiplier &
#         final_logit_softcapping] + separate_async + score_centering) +
#         standalone vLLM 0.35 (bf16 KV cache, TP=1, topk_log_probs=64)
# Algorithm: GRPO + DAPO filter_groups + L_p25/L + OPO + token-mean + bypass_mode
# ==============================================================================
set -euo pipefail

BASE="/home/hal-shared/yuxuan-afd/shared/code/hal-shao"
RUNS="/home/hal-shared/yuxuan-afd/shared/runs/hal-shao"
VENV="$BASE/envs/qwen4-rl"
PY="$VENV/bin/python"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_SRC="${VERL_SRC:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
R="${R:-$BASE/rstack_v12_5_muse}"
ROBOUNIVERSE_SRC="${ROBOUNIVERSE_SRC:-$BASE/robouniverse-mujoco-v12_5_rebased}"
MODEL="${MODEL:-/home/hal-shared/yuxuan-afd/shared/models/Muse-Glimmer-1.5-30B}"

TAG="${TAG:-async_sc_muse15_nvl72}"
OUT="${OUT:-$RUNS/$TAG}"
DATA_DIR="${DATA_DIR:-$RUNS/datasets/v12_5_clean_fixed_p25_opo_tokm}"
TRAIN_FILES="${TRAIN_FILES:-$DATA_DIR/train.parquet}"
VAL_FILES="${VAL_FILES:-$DATA_DIR/val.parquet}"
RSTACK_RUNS="${RSTACK_RUNS:-/var/tmp/hal-shao-rstack-runs/$TAG}"
HF_MODULES_CACHE="${HF_MODULES_CACHE:-/var/tmp/hal-shao-hf-modules}"

# Disaggregated topology: Trainer pool (trainer_label) vs Rollout pool (rollout_label)
TRAINER_NNODES="${TRAINER_NNODES:-1}"
TRAINER_NGPUS="${TRAINER_NGPUS:-4}"
ROLLOUT_NNODES="${ROLLOUT_NNODES:-1}"
ROLLOUT_NGPUS="${ROLLOUT_NGPUS:-4}"
TRAINER_NODE_LABEL="${TRAINER_NODE_LABEL:-trainer}"
ROLLOUT_NODE_LABEL="${ROLLOUT_NODE_LABEL:-rollout}"

TP="${TP:-1}"
SP="${SP:-4}"
FREEZE_VISION="${FREEZE_VISION:-True}"
USE_LIGER="${USE_LIGER:-True}"
LIGER_KERNEL_IMPL_ROPE="${LIGER_KERNEL_IMPL_ROPE:-nvidia-triton}"
REASONING_EFFORT="${REASONING_EFFORT:-xhigh}"
CURRENT_DATE="${CURRENT_DATE:-2026-12-20}"
OMP_NUM_THREADS_VAL="${OMP_NUM_THREADS_VAL:-1}"

# Async & off-policy control
PARAM_SYNC_STEP="${PARAM_SYNC_STEP:-1}"
MAX_OFF_POLICY_THRESHOLD="${MAX_OFF_POLICY_THRESHOLD:-4}"
MAX_OFF_POLICY_STRATEGY="${MAX_OFF_POLICY_STRATEGY:-drop}"
WATERMARK_BATCHES="${WATERMARK_BATCHES:-1.0}"
MAX_OUTSTANDING_BATCHES="${MAX_OUTSTANDING_BATCHES:-1.6}"
TOPK_LOG_PROBS="${TOPK_LOG_PROBS:-64}"
FILTER_GROUPS="${FILTER_GROUPS:-True}"
FILTER_GROUPS_METRIC="${FILTER_GROUPS_METRIC:-raw_reward}"
SAVE_CONTENTS="${SAVE_CONTENTS:-[model,optimizer,extra]}"
LOAD_CONTENTS="${LOAD_CONTENTS:-[model,optimizer,extra]}"
TQ_PIXEL_VALUES_DTYPE="${TQ_PIXEL_VALUES_DTYPE:-bfloat16}"
SKIP_PARQUET_PATH_CHECK="${SKIP_PARQUET_PATH_CHECK:-0}"
CHECK_PARQUET_ONLY="${CHECK_PARQUET_ONLY:-0}"

# FSDP2 precision & memory knobs
PARAM_OFFLOAD="${PARAM_OFFLOAD:-False}"
OPTIM_OFFLOAD="${OPTIM_OFFLOAD:-False}"
ASYNC_ACT_OFFLOAD="${ASYNC_ACT_OFFLOAD:-False}"
FSDP_MODEL_DTYPE="${FSDP_MODEL_DTYPE:-fp32}"
RESHARD_AFTER_FORWARD="${RESHARD_AFTER_FORWARD:-True}"
FSDP_FORWARD_PREFETCH="${FSDP_FORWARD_PREFETCH:-False}"
VERL_WORKLOAD_LINEAR_COEF="${VERL_WORKLOAD_LINEAR_COEF:-24576}"
PAD_TO_LEN="${PAD_TO_LEN:-False}"
ATTN_IMPL="${ATTN_IMPL:-flash_attention_4}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
DFLASH_MODEL="${DFLASH_MODEL:-/home/hal-shared/yuxuan-afd/shared/models/Muse-Glimmer-1.5-30B-assistant}"
DFLASH_K="${DFLASH_K:-8}"
BUCKET_MB="${BUCKET_MB:-1024}"
TQ_STORAGE_UNITS="${TQ_STORAGE_UNITS:-8}"

# RL hyperparameters (v12.5 L_p25/L + OPO + token-mean + score_centering)
LR="${LR:-1e-6}"
LR_SCHEDULER="${LR_SCHEDULER:-constant}"
LR_MIN="${LR_MIN:-0.0}"
LR_WARMUP="${LR_WARMUP:-0}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
NORM_ADV_STD="${NORM_ADV_STD:-True}"
ADV_NORM_MODE="${ADV_NORM_MODE:-group}"
LOSS_AGG_MODE="${LOSS_AGG_MODE:-token-mean}"
LOSS_SCALE_FACTOR="${LOSS_SCALE_FACTOR:-}"
LOSS_TYPE="${LOSS_TYPE:-reinforce}"
CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.2}"
CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.2}"
USE_KL_LOSS="${USE_KL_LOSS:-False}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.003}"
KL_LOSS_TYPE="${KL_LOSS_TYPE:-low_var_kl}"
ROLLOUT_IS="${ROLLOUT_IS:-token}"
ROLLOUT_IS_THRESHOLD="${ROLLOUT_IS_THRESHOLD:-2.0}"
DATA_SHUFFLE="${DATA_SHUFFLE:-False}"
VAL_N="${VAL_N:-2}"
VAL_TOP_P="${VAL_TOP_P:-1.0}"
RSTACK_RECORD_MODE="${RSTACK_RECORD_MODE:-sample}"
RSTACK_MAX_CALLS="${RSTACK_MAX_CALLS:-}"

# Length control & OPO knobs
EXCLUDE_CUT_PASSES="${EXCLUDE_CUT_PASSES:-True}"
CUT_PASS_REWARD_THRESHOLD="${CUT_PASS_REWARD_THRESHOLD:-0.5}"
ENABLE_GROUP_REL_SHAPING="${ENABLE_GROUP_REL_SHAPING:-False}"
SR_GATE_THRESHOLD="${SR_GATE_THRESHOLD:-0.625}"
GROUP_REL_MAX_PENALTY="${GROUP_REL_MAX_PENALTY:-0.0}"
GROUP_REL_PERCENTILE="${GROUP_REL_PERCENTILE:-50.0}"
GROUP_REL_SPREAD_FLOOR="${GROUP_REL_SPREAD_FLOOR:-8000}"
MIN_PASS_REWARD="${MIN_PASS_REWARD:-0.0}"
TOGGLE_PERIOD_STEPS="${TOGGLE_PERIOD_STEPS:-0}"
LENGTH_WEIGHTED_BASELINE="${LENGTH_WEIGHTED_BASELINE:-True}"
CLIP_PASS_ADVANTAGE_ZERO="${CLIP_PASS_ADVANTAGE_ZERO:-True}"
REBALANCE_POS_NEG_TOKEN_MASS="${REBALANCE_POS_NEG_TOKEN_MASS:-True}"
PASS_LEN_POWER_BETA="${PASS_LEN_POWER_BETA:-0.0}"
PASS_LEN_ANCHOR_PERCENTILE="${PASS_LEN_ANCHOR_PERCENTILE:-25.0}"
TURN_SPIKE_MAX_PENALTY="${TURN_SPIKE_MAX_PENALTY:-0.0}"
TURN_SPIKE_THRESHOLD="${TURN_SPIKE_THRESHOLD:-2000.0}"
TURN_SPIKE_SCALE="${TURN_SPIKE_SCALE:-6000.0}"
ADV_TPT_BETA="${ADV_TPT_BETA:-0.0}"
ADV_MEAN_EXCESS_THRESH="${ADV_MEAN_EXCESS_THRESH:-1500.0}"
ADV_MEAN_EXCESS_SCALE="${ADV_MEAN_EXCESS_SCALE:-0.0}"
ADV_EP_LEN_ALPHA="${ADV_EP_LEN_ALPHA:-0.0}"
ADV_EP_LEN_PERCENTILE="${ADV_EP_LEN_PERCENTILE:-15.0}"
ADV_TURN_THRESH="${ADV_TURN_THRESH:-1200.0}"
ADV_TURN_SCALE="${ADV_TURN_SCALE:-0.0}"
ADV_MAX_TURNS_CAP="${ADV_MAX_TURNS_CAP:-32.0}"
ADV_MAX_TURNS_SCALE="${ADV_MAX_TURNS_SCALE:-0.0}"
DAPO_OVERLONG_MAX_LEN="${DAPO_OVERLONG_MAX_LEN:-124928}"
DAPO_OVERLONG_BUFFER_LEN="${DAPO_OVERLONG_BUFFER_LEN:-30000}"
DAPO_OVERLONG_PENALTY_FACTOR="${DAPO_OVERLONG_PENALTY_FACTOR:-0.0}"
MIMO_LEN_MAX_PENALTY="${MIMO_LEN_MAX_PENALTY:-0.0}"
MIMO_LEN_MIN_PASSES="${MIMO_LEN_MIN_PASSES:-3}"
MIMO_LEN_ANCHOR_PERCENTILE="${MIMO_LEN_ANCHOR_PERCENTILE:-25.0}"
MIMO_LEN_SLACK="${MIMO_LEN_SLACK:-0.20}"
MIMO_LEN_SCALE="${MIMO_LEN_SCALE:-1.00}"
RESUME_MODE="${RESUME_MODE:-disable}"
RESUME_FROM_PATH="${RESUME_FROM_PATH:-}"

# Optional curriculum sampler & heterogeneous dataset loader
CUSTOM_SAMPLER_PATH="${CUSTOM_SAMPLER_PATH:-}"
CUSTOM_SAMPLER_NAME="${CUSTOM_SAMPLER_NAME:-}"
SAMPLER_DIFFICULTY_PROFILE="${SAMPLER_DIFFICULTY_PROFILE:-}"
SAMPLER_CURRICULUM_CONFIG="${SAMPLER_CURRICULUM_CONFIG:-}"
SAMPLER_SOURCE_PARQUETS="${SAMPLER_SOURCE_PARQUETS:-}"
CUSTOM_DATASET_PATH="${CUSTOM_DATASET_PATH:-}"
CUSTOM_DATASET_NAME="${CUSTOM_DATASET_NAME:-}"
DRY_RUN_HYDRA="${DRY_RUN_HYDRA:-0}"

# Batching & sequence lengths
BATCH="${BATCH:-32}"
MINI_BATCH="${MINI_BATCH:-$((BATCH / PARAM_SYNC_STEP))}"
N="${N:-8}"
STEPS="${STEPS:-300}"
SAVE_FREQ="${SAVE_FREQ:-10}"
MAX_CKPTS="${MAX_CKPTS:-4}"
TEST_FREQ="${TEST_FREQ:-10}"
VAL_BEFORE="${VAL_BEFORE:-False}"
PROMPT_LEN="${PROMPT_LEN:-6144}"
RESP_LEN="${RESP_LEN:-124928}"
MAX_MODEL_LEN=$((PROMPT_LEN + RESP_LEN))
TOK_PER_GPU="${TOK_PER_GPU:-$(((MAX_MODEL_LEN + SP - 1) / SP))}"
UTIL="${UTIL:-0.85}"
MAX_BATCHED_TOKS="${MAX_BATCHED_TOKS:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
WORKERS="${WORKERS:-16}"

export RAY_ADDRESS="${RAY_ADDRESS:-}"
if [ "$DRY_RUN_HYDRA" != "1" ] && [ "$CHECK_PARQUET_ONLY" != "1" ] && [ -z "$RAY_ADDRESS" ]; then
  echo "RAY_ADDRESS must be set" >&2
  exit 1
fi
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export CUDA_HOME=/home/hal-shared/AFD/cuda-13.0
export CUDA_PATH=/home/hal-shared/AFD/cuda-13.0
export CUDACXX=/home/hal-shared/AFD/cuda-13.0/bin/nvcc
export PATH="$VENV/bin:/home/hal-shared/AFD/cuda-13.0/bin:/usr/bin:/bin"
export LIBRARY_PATH="/var/tmp/hal-shao-driver-lib:/home/hal-shared/AFD/cuda-13.0/lib64"
export TRITON_CACHE_DIR="/var/tmp/hal-shao-triton"
export FLASHINFER_WORKSPACE_BASE="/var/tmp/hal-shao-flashinfer"
export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR="${VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR:-$BASE/cache/vllm_fi_autotune}"
export VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS="${VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS:-flashinfer::trtllm_bf16_moe}"
mkdir -p "$VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"
export HF_HOME="/home/hal-shared/yuxuan-afd/shared/models/hf"
export HF_HUB_OFFLINE=1
export HF_MODULES_CACHE="$HF_MODULES_CACHE"
MUSE_PATCH_DIR="$BASE/scripts/muse_glimmer_vllm_patch"
export PYTHONPATH="$MUSE_PATCH_DIR:$VERL_SRC:$R:$ROBOUNIVERSE_SRC:$HF_MODULES_CACHE"
export RSTACK_RUNS="$RSTACK_RUNS"
export RSTACK_RECORD_MODE="$RSTACK_RECORD_MODE"
RSTACK_FLEET_MAX_USES="${RSTACK_FLEET_MAX_USES:-4}"
export RSTACK_FLEET_MAX_USES="$RSTACK_FLEET_MAX_USES"
RSTACK_RAISE_ON_STOPPED="${RSTACK_RAISE_ON_STOPPED:-0}"
export RSTACK_RAISE_ON_STOPPED="$RSTACK_RAISE_ON_STOPPED"
export VERL_FILE_LOGGER_PATH="$OUT/metrics.jsonl"
export TENSORBOARD_DIR="$OUT/tensorboard"
export TOKENIZERS_PARALLELISM=false
if [[ "$TAG" == *smoke* ]]; then
  export WANDB_MODE="disabled"
fi
if [ -z "${WANDB_API_KEY:-}" ] && [ -f "$RUNS/.wandb_key" ]; then
  export WANDB_API_KEY="$(cat "$RUNS/.wandb_key")"
fi
HAS_WANDB_AUTH=0
if [ -n "${WANDB_API_KEY:-}" ]; then
  HAS_WANDB_AUTH=1
elif [ -f "${HOME:-}/.netrc" ] && grep -q "machine api.wandb.ai" "${HOME:-}/.netrc" 2>/dev/null; then
  HAS_WANDB_AUTH=1
fi
if [ "$HAS_WANDB_AUTH" = "1" ] && [ "${WANDB_MODE:-}" != "disabled" ]; then
  export WANDB_MODE="${WANDB_MODE:-online}"
  LOGGER="${LOGGER:-[\"console\",\"file\",\"tensorboard\",\"wandb\"]}"
else
  export WANDB_MODE="disabled"
  LOGGER="${LOGGER:-[\"console\",\"file\",\"tensorboard\"]}"
fi
export OMP_NUM_THREADS="$OMP_NUM_THREADS_VAL"
export LIGER_KERNEL_IMPL_ROPE="$LIGER_KERNEL_IMPL_ROPE"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HYDRA_FULL_ERROR=1
export NCCL_MNNVL_ENABLE="${NCCL_MNNVL_ENABLE:-1}"
export NCCL_CUMEM_ENABLE=1
export NCCL_LAUNCH_ORDER_IMPLICIT=1
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RAY_AUTH_MODE=disabled
export RAY_USE_UVLOOP=0
export PYTHONUNBUFFERED=1

TQ_PIXEL_VALUES_ARGS=()
if [ -n "${TQ_PIXEL_VALUES_DTYPE:-}" ]; then
  TQ_PIXEL_VALUES_ARGS=(
    "actor_rollout_ref.rollout.agent.tq_pixel_values_dtype=$TQ_PIXEL_VALUES_DTYPE"
    "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TQ_PIXEL_VALUES_DTYPE=$TQ_PIXEL_VALUES_DTYPE"
  )
fi

if [ "$DRY_RUN_HYDRA" != "1" ]; then
  mkdir -p "$OUT/ckpt" "$OUT/tensorboard" "$RSTACK_RUNS" "$HF_MODULES_CACHE" "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"
fi
cd "$R"

KV_ROLLOUT_ARGS=()
if [ -n "${KV_CACHE_DTYPE:-}" ] && [ "$KV_CACHE_DTYPE" != "auto" ]; then
  KV_ROLLOUT_ARGS=(
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=$KV_CACHE_DTYPE"
  )
fi

DFLASH_ROLLOUT_ARGS=()
if [ "${DFLASH_K:-0}" -gt 0 ] && [ -n "${DFLASH_MODEL:-}" ] && [ -d "$DFLASH_MODEL" ]; then
  DFLASH_ROLLOUT_ARGS=(
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.method=dflash"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.model=$DFLASH_MODEL"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.num_speculative_tokens=$DFLASH_K"
  )
fi

LOSS_SCALE_ARGS=()
if [ -n "${LOSS_SCALE_FACTOR:-}" ]; then
  LOSS_SCALE_ARGS=(
    "actor_rollout_ref.actor.loss_scale_factor=$LOSS_SCALE_FACTOR"
  )
fi

ADV_NORM_ARGS=()
if [ -n "${ADV_NORM_MODE:-}" ]; then
  ADV_NORM_ARGS=(
    "algorithm.adv_norm_mode=$ADV_NORM_MODE"
  )
fi

MIN_LR_RATIO_ARGS=()
if [ -n "${MIN_LR_RATIO:-}" ]; then
  MIN_LR_RATIO_ARGS=(
    "actor_rollout_ref.actor.optim.min_lr_ratio=$MIN_LR_RATIO"
  )
elif [ -n "${LR_MIN:-}" ]; then
  MIN_LR_RATIO="$("$PY" -c "lr=float('$LR'); lr_min=float('$LR_MIN'); r=(lr_min / lr) if (lr > 0.0 and lr_min > 0.0) else 0.0; assert 0.0 <= r <= 1.0, f'LR_MIN ({lr_min}) must be in [0, LR={lr}]'; print(f'{r:.10g}')")"
  MIN_LR_RATIO_ARGS=(
    "actor_rollout_ref.actor.optim.min_lr_ratio=$MIN_LR_RATIO"
  )
fi

CUSTOM_SAMPLER_ARGS=()
if [ -n "${CUSTOM_SAMPLER_PATH:-}" ] && [ -n "${CUSTOM_SAMPLER_NAME:-}" ]; then
  CUSTOM_SAMPLER_ARGS+=(
    "trainer.v1.sampler.custom_sampler.path=$CUSTOM_SAMPLER_PATH"
    "trainer.v1.sampler.custom_sampler.name=$CUSTOM_SAMPLER_NAME"
  )
  if [ -n "${SAMPLER_DIFFICULTY_PROFILE:-}" ]; then
    CUSTOM_SAMPLER_ARGS+=("+trainer.v1.sampler.sampler_kwargs.difficulty_profile=$SAMPLER_DIFFICULTY_PROFILE")
  fi
  if [ -n "${SAMPLER_CURRICULUM_CONFIG:-}" ]; then
    CUSTOM_SAMPLER_ARGS+=("+trainer.v1.sampler.sampler_kwargs.curriculum_config=$SAMPLER_CURRICULUM_CONFIG")
  fi
  if [ -n "${SAMPLER_SOURCE_PARQUETS:-}" ]; then
    CUSTOM_SAMPLER_ARGS+=("+trainer.v1.sampler.sampler_kwargs.source_parquets=$SAMPLER_SOURCE_PARQUETS")
  fi
fi

CUSTOM_DATASET_ARGS=()
if [ -n "${CUSTOM_DATASET_PATH:-}" ] && [ -n "${CUSTOM_DATASET_NAME:-}" ]; then
  CUSTOM_DATASET_ARGS=(
    "data.custom_cls.path=$CUSTOM_DATASET_PATH"
    "data.custom_cls.name=$CUSTOM_DATASET_NAME"
  )
fi

REF_KL_ARGS=()
if [ "$USE_KL_LOSS" = "True" ] || [ "$USE_KL_LOSS" = "true" ]; then
  REF_KL_ARGS=(
    "actor_rollout_ref.actor.use_kl_loss=True"
    "actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF"
    "actor_rollout_ref.actor.kl_loss_type=$KL_LOSS_TYPE"
    "actor_rollout_ref.ref.strategy=fsdp2"
    "actor_rollout_ref.ref.fsdp_config.strategy=fsdp2"
    "actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16"
    "actor_rollout_ref.ref.fsdp_config.use_torch_compile=False"
    "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True"
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$TOK_PER_GPU"
    "actor_rollout_ref.ref.fsdp_config.param_offload=True"
    "actor_rollout_ref.ref.fsdp_config.ulysses_sequence_parallel_size=$SP"
  )
else
  REF_KL_ARGS=(
    "actor_rollout_ref.actor.use_kl_loss=False"
  )
fi

HYDRA_ARGS=(
  model_engine=dp
  algorithm.adv_estimator=grpo
  algorithm.norm_adv_by_std_in_grpo="$NORM_ADV_STD"
  "${ADV_NORM_ARGS[@]}"
  algorithm.use_kl_in_reward=False
  algorithm.length_control.exclude_cut_passes="$EXCLUDE_CUT_PASSES"
  algorithm.length_control.cut_pass_reward_threshold="$CUT_PASS_REWARD_THRESHOLD"
  algorithm.length_control.enable_group_rel_shaping="$ENABLE_GROUP_REL_SHAPING"
  algorithm.length_control.sr_gate_threshold="$SR_GATE_THRESHOLD"
  algorithm.length_control.group_rel_max_penalty="$GROUP_REL_MAX_PENALTY"
  algorithm.length_control.group_rel_percentile="$GROUP_REL_PERCENTILE"
  algorithm.length_control.group_rel_spread_floor="$GROUP_REL_SPREAD_FLOOR"
  algorithm.length_control.min_pass_reward="$MIN_PASS_REWARD"
  algorithm.length_control.toggle_period_steps="$TOGGLE_PERIOD_STEPS"
  algorithm.length_control.length_weighted_baseline="$LENGTH_WEIGHTED_BASELINE"
  algorithm.length_control.clip_pass_advantage_zero="$CLIP_PASS_ADVANTAGE_ZERO"
  algorithm.length_control.rebalance_pos_neg_token_mass="$REBALANCE_POS_NEG_TOKEN_MASS"
  algorithm.length_control.pass_len_power_beta="$PASS_LEN_POWER_BETA"
  algorithm.length_control.pass_len_anchor_percentile="$PASS_LEN_ANCHOR_PERCENTILE"
  algorithm.length_control.turn_spike_max_penalty="$TURN_SPIKE_MAX_PENALTY"
  algorithm.length_control.turn_spike_threshold="$TURN_SPIKE_THRESHOLD"
  algorithm.length_control.turn_spike_scale="$TURN_SPIKE_SCALE"
  algorithm.length_control.adv_tpt_beta="$ADV_TPT_BETA"
  algorithm.length_control.adv_mean_excess_thresh="$ADV_MEAN_EXCESS_THRESH"
  algorithm.length_control.adv_mean_excess_scale="$ADV_MEAN_EXCESS_SCALE"
  algorithm.length_control.adv_ep_len_alpha="$ADV_EP_LEN_ALPHA"
  algorithm.length_control.adv_ep_len_percentile="$ADV_EP_LEN_PERCENTILE"
  algorithm.length_control.adv_turn_thresh="$ADV_TURN_THRESH"
  algorithm.length_control.adv_turn_scale="$ADV_TURN_SCALE"
  algorithm.length_control.adv_max_turns_cap="$ADV_MAX_TURNS_CAP"
  algorithm.length_control.adv_max_turns_scale="$ADV_MAX_TURNS_SCALE"
  algorithm.length_control.dapo_overlong_max_len="$DAPO_OVERLONG_MAX_LEN"
  algorithm.length_control.dapo_overlong_buffer_len="$DAPO_OVERLONG_BUFFER_LEN"
  algorithm.length_control.dapo_overlong_penalty_factor="$DAPO_OVERLONG_PENALTY_FACTOR"
  algorithm.length_control.mimo_len_max_penalty="$MIMO_LEN_MAX_PENALTY"
  algorithm.length_control.mimo_len_min_passes="$MIMO_LEN_MIN_PASSES"
  algorithm.length_control.mimo_len_anchor_percentile="$MIMO_LEN_ANCHOR_PERCENTILE"
  algorithm.length_control.mimo_len_slack="$MIMO_LEN_SLACK"
  algorithm.length_control.mimo_len_scale="$MIMO_LEN_SCALE"
  algorithm.filter_groups.enable="$FILTER_GROUPS"
  algorithm.filter_groups.metric="$FILTER_GROUPS_METRIC"
  algorithm.filter_groups.max_num_gen_batches=0
  algorithm.rollout_correction.bypass_mode=True
  algorithm.rollout_correction.loss_type="$LOSS_TYPE"
  algorithm.rollout_correction.rollout_is="$ROLLOUT_IS"
  algorithm.rollout_correction.rollout_is_threshold="$ROLLOUT_IS_THRESHOLD"
  algorithm.rollout_correction.score_centering=True
  data.train_files="$TRAIN_FILES"
  data.val_files="$VAL_FILES"
  "${CUSTOM_DATASET_ARGS[@]}"
  data.shuffle="$DATA_SHUFFLE"
  data.train_batch_size="$BATCH"
  data.max_prompt_length="$PROMPT_LEN"
  data.max_response_length="$RESP_LEN"
  data.return_raw_chat=True
  data.filter_overlong_prompts=False
  +data.apply_chat_template_kwargs.reasoning_effort="$REASONING_EFFORT"
  +data.apply_chat_template_kwargs.current_date="$CURRENT_DATE"
  actor_rollout_ref.hybrid_engine=False
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.trust_remote_code=True
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.model.enable_activation_offload="$ASYNC_ACT_OFFLOAD"
  actor_rollout_ref.model.use_liger="$USE_LIGER"
  actor_rollout_ref.model.use_fused_kernels=True
  actor_rollout_ref.model.fused_kernel_options.impl_backend=triton
  +actor_rollout_ref.model.override_config.attn_implementation="$ATTN_IMPL"
  actor_rollout_ref.actor.strategy=fsdp2
  actor_rollout_ref.actor.fsdp_config.strategy=fsdp2
  actor_rollout_ref.actor.fsdp_config.model_dtype="$FSDP_MODEL_DTYPE"
  actor_rollout_ref.actor.fsdp_config.dtype=bfloat16
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward="$RESHARD_AFTER_FORWARD"
  actor_rollout_ref.actor.fsdp_config.forward_prefetch="$FSDP_FORWARD_PREFETCH"
  actor_rollout_ref.actor.fsdp_config.param_offload="$PARAM_OFFLOAD"
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OPTIM_OFFLOAD"
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size="$SP"
  actor_rollout_ref.actor.fsdp_config.freeze_vision_encoder="$FREEZE_VISION"
  actor_rollout_ref.actor.fsdp_config.pad_to_length="$PAD_TO_LEN"
  actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
  actor_rollout_ref.actor.optim.lr="$LR"
  actor_rollout_ref.actor.optim.lr_scheduler_type="$LR_SCHEDULER"
  "${MIN_LR_RATIO_ARGS[@]}"
  actor_rollout_ref.actor.optim.lr_warmup_steps="$LR_WARMUP"
  actor_rollout_ref.actor.optim.weight_decay="$WEIGHT_DECAY"
  actor_rollout_ref.actor.optim.clip_grad=1.0
  actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode
  actor_rollout_ref.actor.clip_ratio_low="$CLIP_RATIO_LOW"
  actor_rollout_ref.actor.clip_ratio_high="$CLIP_RATIO_HIGH"
  +actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=True
  +actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type="$LOSS_TYPE"
  +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is="$ROLLOUT_IS"
  +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold="$ROLLOUT_IS_THRESHOLD"
  +actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=True
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.loss_agg_mode="$LOSS_AGG_MODE"
  "${LOSS_SCALE_ARGS[@]}"
  actor_rollout_ref.actor.ppo_mini_batch_size="$MINI_BATCH"
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$TOK_PER_GPU"
  "actor_rollout_ref.actor.checkpoint.save_contents=$SAVE_CONTENTS"
  "actor_rollout_ref.actor.checkpoint.load_contents=$LOAD_CONTENTS"
  "${REF_KL_ARGS[@]}"
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.mode=async
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES"
  actor_rollout_ref.rollout.n_gpus_per_node="$ROLLOUT_NGPUS"
  +actor_rollout_ref.rollout.custom.node_label="$ROLLOUT_NODE_LABEL"
  actor_rollout_ref.rollout.n="$N"
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P:-1.0}"
  actor_rollout_ref.rollout.top_k="${ROLLOUT_TOP_K:--1}"
  actor_rollout_ref.rollout.val_kwargs.do_sample=True
  actor_rollout_ref.rollout.val_kwargs.temperature=1.0
  actor_rollout_ref.rollout.val_kwargs.top_p="$VAL_TOP_P"
  actor_rollout_ref.rollout.val_kwargs.top_k=-1
  actor_rollout_ref.rollout.val_kwargs.n="$VAL_N"
  actor_rollout_ref.rollout.gpu_memory_utilization="$UTIL"
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP"
  actor_rollout_ref.rollout.load_format=safetensors
  +actor_rollout_ref.rollout.enable_sleep_mode=False
  actor_rollout_ref.rollout.free_cache_engine=False
  actor_rollout_ref.rollout.enable_prefix_caching=True
  actor_rollout_ref.rollout.calculate_log_probs=True
  actor_rollout_ref.rollout.topk_log_probs="$TOPK_LOG_PROBS"
  actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_BATCHED_TOKS"
  actor_rollout_ref.rollout.disable_log_stats=False
  actor_rollout_ref.rollout.max_num_seqs="$MAX_NUM_SEQS"
  +actor_rollout_ref.rollout.limit_images=400
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_device_do_normalize=False
  +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True
  actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="$BUCKET_MB"
  +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.rebuild_group=True
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$TOK_PER_GPU"
  "${KV_ROLLOUT_ARGS[@]}"
  "${DFLASH_ROLLOUT_ARGS[@]}"
  actor_rollout_ref.rollout.agent.default_agent_loop=rstack
  actor_rollout_ref.rollout.agent.num_workers="$WORKERS"
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$R/examples/verl/agent_loops.yaml"
  "${TQ_PIXEL_VALUES_ARGS[@]}"
  transfer_queue.backend.SimpleStorage.num_data_storage_units="$TQ_STORAGE_UNITS"
  "+ray_kwargs.ray_init.runtime_env.env_vars.CC=/usr/bin/gcc"
  "+ray_kwargs.ray_init.runtime_env.env_vars.CXX=/usr/bin/g++"
  "+ray_kwargs.ray_init.runtime_env.env_vars.CUDA_HOME=/home/hal-shared/AFD/cuda-13.0"
  "+ray_kwargs.ray_init.runtime_env.env_vars.PATH=$VENV/bin:/home/hal-shared/AFD/cuda-13.0/bin:/usr/bin:/bin"
  "+ray_kwargs.ray_init.runtime_env.env_vars.LIBRARY_PATH=/var/tmp/hal-shao-driver-lib:/home/hal-shared/AFD/cuda-13.0/lib64"
  "+ray_kwargs.ray_init.runtime_env.env_vars.TRITON_CACHE_DIR=/var/tmp/hal-shao-triton"
  "+ray_kwargs.ray_init.runtime_env.env_vars.FLASHINFER_WORKSPACE_BASE=/var/tmp/hal-shao-flashinfer"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=$VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=$VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS"
  "+ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS='$OMP_NUM_THREADS_VAL'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.LIGER_KERNEL_IMPL_ROPE=$LIGER_KERNEL_IMPL_ROPE"
  "+ray_kwargs.ray_init.runtime_env.env_vars.HF_HOME=/home/hal-shared/yuxuan-afd/shared/models/hf"
  "+ray_kwargs.ray_init.runtime_env.env_vars.HF_HUB_OFFLINE='1'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RAY_AUTH_MODE=disabled"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RAY_USE_UVLOOP='0'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.HF_MODULES_CACHE=$HF_MODULES_CACHE"
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$MUSE_PATCH_DIR:$VERL_SRC:$R:$ROBOUNIVERSE_SRC:$HF_MODULES_CACHE"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RSTACK_RUNS=$RSTACK_RUNS"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RSTACK_RECORD_MODE=$RSTACK_RECORD_MODE"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RSTACK_FLEET_MAX_USES='$RSTACK_FLEET_MAX_USES'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RSTACK_RAISE_ON_STOPPED='$RSTACK_RAISE_ON_STOPPED'"
  ${RSTACK_MAX_CALLS:+"+ray_kwargs.ray_init.runtime_env.env_vars.RSTACK_MAX_CALLS='$RSTACK_MAX_CALLS'"}
  "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_MNNVL_ENABLE='$NCCL_MNNVL_ENABLE'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_CUMEM_ENABLE='1'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_LAUNCH_ORDER_IMPLICIT='1'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ALLREDUCE_USE_FLASHINFER='0'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.TOKENIZERS_PARALLELISM='false'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH=$OUT/metrics.jsonl"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_WORKLOAD_LINEAR_COEF='$VERL_WORKLOAD_LINEAR_COEF'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_MODE=$WANDB_MODE"
  # Security: NEVER pass WANDB_API_KEY in Hydra runtime_env.env_vars (verl prints Hydra config to driver.log).
  # wandb reads WANDB_API_KEY from the raylet/driver process env (set via _prep_node_env / shell export) or ~/.netrc.
  trainer.v1.trainer_mode=separate_async
  trainer.v1.separate_async.parameter_sync_step="$PARAM_SYNC_STEP"
  trainer.v1.separate_async.watermark_batches="$WATERMARK_BATCHES"
  trainer.v1.separate_async.max_outstanding_batches="$MAX_OUTSTANDING_BATCHES"
  trainer.v1.separate_async.hybrid_rollout.enable_switch=False
  trainer.v1.sampler.max_off_policy_threshold="$MAX_OFF_POLICY_THRESHOLD"
  trainer.v1.sampler.max_off_policy_strategy="$MAX_OFF_POLICY_STRATEGY"
  "${CUSTOM_SAMPLER_ARGS[@]}"
  +trainer.node_label="$TRAINER_NODE_LABEL"
  trainer.logger="$LOGGER"
  trainer.project_name=rstack-rl-muse15-nvl72
  trainer.experiment_name="$TAG"
  trainer.n_gpus_per_node="$TRAINER_NGPUS"
  trainer.nnodes="$TRAINER_NNODES"
  trainer.total_epochs=10
  trainer.total_training_steps="$STEPS"
  trainer.test_freq="$TEST_FREQ"
  trainer.save_freq="$SAVE_FREQ"
  trainer.max_actor_ckpt_to_keep="$MAX_CKPTS"
  trainer.val_before_train="$VAL_BEFORE"
  trainer.default_local_dir="$OUT/ckpt"
  trainer.resume_mode="$RESUME_MODE"
  ${RESUME_FROM_PATH:+"trainer.resume_from_path=$RESUME_FROM_PATH"}
  "$@"
)

if [ "$DRY_RUN_HYDRA" = "1" ]; then
  printf '%s\n' "${HYDRA_ARGS[@]}"
  exit 0
fi

R_GIT_SHA="$(git -C "$R" rev-parse --short HEAD 2>/dev/null || echo unknown)"
RU_GIT_SHA="$(git -C "$ROBOUNIVERSE_SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "[startup-check] MODEL=$MODEL | R=$R (git=$R_GIT_SHA) | ROBOUNIVERSE_SRC=$ROBOUNIVERSE_SRC (git=$RU_GIT_SHA)"

if [ "$CHECK_PARQUET_ONLY" = "1" ]; then
  exit 0
fi

if [ -f "$OUT/logs/driver.log" ]; then
  chmod 640 "$OUT/logs/driver.log" 2>/dev/null || true
fi

exec "$PY" -m verl.trainer.main_ppo "${HYDRA_ARGS[@]}"
