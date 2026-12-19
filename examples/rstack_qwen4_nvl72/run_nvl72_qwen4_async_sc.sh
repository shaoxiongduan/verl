#!/usr/bin/env bash
# ==============================================================================
# NVL72 (GB200 ARM64) Disaggregated separate_async + Score Centering RL Script
# for Qwen4-35B-A3B + rstack v5.2 Shell (LIBERO-90)
#
# Supports:
#   - 1-node (4xGB200) 2T + 2R validation:
#       TRAINER_NNODES=1 TRAINER_NGPUS=2 ROLLOUT_NNODES=1 ROLLOUT_NGPUS=2
#       EP=2 SP=2 PLE_SIZE=2 TP=1 (2x TP=1 standalone vLLM)
#   - 2-node (8xGB200) 4T + 4R production / sync head-to-head:
#       TRAINER_NNODES=1 TRAINER_NGPUS=4 ROLLOUT_NNODES=1 ROLLOUT_NGPUS=4
#       EP=4 SP=2 PLE_SIZE=4 TP=1 (4x TP=1 standalone vLLM)
#   - 4-node (16xGB200) 8T + 8R:
#       TRAINER_NNODES=2 TRAINER_NGPUS=4 ROLLOUT_NNODES=2 ROLLOUT_NGPUS=4
#       EP=8 SP=2 PLE_SIZE=8 TP=1 (8x TP=1 standalone vLLM)
#
# Engine: verl (nvl72-bringup + separate_async + score_centering) +
#         VeOmni (FA4, flash_qla, VEOMNI_COMPILE_HYPER_CONN=1, Full GC, SwapAdamW) +
#         standalone vLLM 0.35 (nvfp4 KV, fp8 QSA, MTP K=2, topk_log_probs=32)
# Algorithm: GRPO + DAPO filter_groups + bypass_mode + reinforce + score_centering
# ==============================================================================
set -euo pipefail

BASE="/home/hal-shared/yuxuan-afd/shared/code/hal-shao"
RUNS="/home/hal-shared/yuxuan-afd/shared/runs/hal-shao"
VENV="$BASE/envs/qwen4-rl"
PY="$VENV/bin/python"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_SRC="${VERL_SRC:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
VEOMNI_SRC="$BASE/VeOmni"
R="${R:-$BASE/rstack_v6_dev}"
ROBOUNIVERSE_SRC="${ROBOUNIVERSE_SRC:-$BASE/robouniverse-mujoco}"
MODEL="${MODEL:-/home/hal-shared/yuxuan-afd/shared/models/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8}"

TAG="${TAG:-async_sc_qwen4_nvl72}"
OUT="${OUT:-$RUNS/$TAG}"
DATA_DIR="${DATA_DIR:-$RUNS/datasets/libero90_v3_balanced_24}"
TRAIN_FILES="${TRAIN_FILES:-$DATA_DIR/train.parquet}"
VAL_FILES="${VAL_FILES:-$DATA_DIR/val.parquet}"
RSTACK_RUNS="${RSTACK_RUNS:-/var/tmp/hal-shao-rstack-runs/$TAG}"
HF_MODULES_CACHE="${HF_MODULES_CACHE:-/var/tmp/hal-shao-hf-modules}"

# Disaggregated topology: Trainer pool (trainer_label) vs Rollout pool (rollout_label)
TRAINER_NNODES="${TRAINER_NNODES:-1}"
TRAINER_NGPUS="${TRAINER_NGPUS:-2}"
ROLLOUT_NNODES="${ROLLOUT_NNODES:-1}"
ROLLOUT_NGPUS="${ROLLOUT_NGPUS:-2}"
TRAINER_NODE_LABEL="${TRAINER_NODE_LABEL:-trainer}"
ROLLOUT_NODE_LABEL="${ROLLOUT_NODE_LABEL:-rollout}"

TP="${TP:-1}"
EP="${EP:-2}"
SP="${SP:-2}"
PLE_SIZE="${PLE_SIZE:-2}"
FREEZE_PLE="${FREEZE_PLE:-True}"
FROZEN_PLE_DTYPE="${FROZEN_PLE_DTYPE:-bfloat16}"
FREEZE_VISION="${FREEZE_VISION:-False}"

# Async & off-policy control (PEAR defaults)
PARAM_SYNC_STEP="${PARAM_SYNC_STEP:-1}"
MAX_OFF_POLICY_THRESHOLD="${MAX_OFF_POLICY_THRESHOLD:-5}"
MAX_OFF_POLICY_STRATEGY="${MAX_OFF_POLICY_STRATEGY:-drop}"
WATERMARK_BATCHES="${WATERMARK_BATCHES:-2}"
MAX_OUTSTANDING_BATCHES="${MAX_OUTSTANDING_BATCHES:-4}"
TOPK_LOG_PROBS="${TOPK_LOG_PROBS:-32}"
FILTER_GROUPS="${FILTER_GROUPS:-True}"
FILTER_GROUPS_METRIC="${FILTER_GROUPS_METRIC:-raw_reward}"
SAVE_CONTENTS="${SAVE_CONTENTS:-[model,optimizer,extra]}"
LOAD_CONTENTS="${LOAD_CONTENTS:-[model,optimizer,extra]}"
TQ_PIXEL_VALUES_DTYPE="${TQ_PIXEL_VALUES_DTYPE:-}"
VEOMNI_RECOMPUTE_LAYERS="${VEOMNI_RECOMPUTE_LAYERS:-}"
SKIP_PARQUET_PATH_CHECK="${SKIP_PARQUET_PATH_CHECK:-0}"
CHECK_PARQUET_ONLY="${CHECK_PARQUET_ONLY:-0}"

# Offload & precision knobs
# - Dedicated trainer GPUs: param_offload=False, optimizer_offload=True (SwapAdamW),
#   enable_async_activation_offload=False (NEVER True on NVL72!), Full GC (no VEOMNI_RECOMPUTE_LAYERS!).
FSDP_OFFLOAD="${FSDP_OFFLOAD:-False}"
PARAM_OFFLOAD="${PARAM_OFFLOAD:-False}"
OPTIM_OFFLOAD="${OPTIM_OFFLOAD:-False}"
OPTIM_STATE_OFFLOAD="${OPTIM_STATE_OFFLOAD:-cpu}"
SWAP_MEM_FRAC="${SWAP_MEM_FRAC:-0.35}"
ASYNC_ACT_OFFLOAD="${ASYNC_ACT_OFFLOAD:-False}"
ENABLE_FULL_SHARD="${ENABLE_FULL_SHARD:-True}"
MIXED_PRECISION="${MIXED_PRECISION:-True}"
# Default LOW_PREC_RS=True on 2T (saves ~35.5 GiB grad VRAM on 2 GPUs), False on >=4T (matches sync).
TRAINER_TOTAL_GPUS=$((TRAINER_NNODES * TRAINER_NGPUS))
if [ -z "${LOW_PREC_RS:-}" ]; then
  if [ "$TRAINER_TOTAL_GPUS" -le 2 ]; then
    LOW_PREC_RS="True"
  else
    LOW_PREC_RS="False"
  fi
fi
PAD_TO_LEN="${PAD_TO_LEN:-False}"
MOE_IMPL="${MOE_IMPL:-fused_triton}"
GDN_IMPL="${GDN_IMPL:-flash_qla}"
ATTN_IMPL="${ATTN_IMPL:-flash_attention_4}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-nvfp4}"
KV_ROUND="${KV_ROUND:-triton}"
MTP_K="${MTP_K:-2}"
BUCKET_MB="${BUCKET_MB:-1024}"
TQ_STORAGE_UNITS="${TQ_STORAGE_UNITS:-8}"

# RL hyperparameters (PEAR-aligned separate_async + score_centering)
LR="${LR:-1e-6}"
LR_SCHEDULER="${LR_SCHEDULER:-constant}"
LR_MIN="${LR_MIN:-0.0}"
LR_WARMUP="${LR_WARMUP:-0}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
NORM_ADV_STD="${NORM_ADV_STD:-True}"
ADV_NORM_MODE="${ADV_NORM_MODE:-}"
LOSS_AGG_MODE="${LOSS_AGG_MODE:-token-mean}"
LOSS_SCALE_FACTOR="${LOSS_SCALE_FACTOR:-}"
LOSS_TYPE="${LOSS_TYPE:-reinforce}"
CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.2}"
CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.2}"
USE_KL_LOSS="${USE_KL_LOSS:-False}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.003}"
KL_LOSS_TYPE="${KL_LOSS_TYPE:-low_var_kl}"
ROLLOUT_IS="${ROLLOUT_IS:-null}"
ROLLOUT_IS_THRESHOLD="${ROLLOUT_IS_THRESHOLD:-2.0}"
DATA_SHUFFLE="${DATA_SHUFFLE:-False}"
VAL_N="${VAL_N:-1}"
VAL_TOP_P="${VAL_TOP_P:-1.0}"
RSTACK_RECORD_MODE="${RSTACK_RECORD_MODE:-full}"

# v10 Length Control (surgical cut-pass exclusion + Kimi K2.5 SR-gated group-relative shaping)
EXCLUDE_CUT_PASSES="${EXCLUDE_CUT_PASSES:-False}"
CUT_PASS_REWARD_THRESHOLD="${CUT_PASS_REWARD_THRESHOLD:-0.5}"
ENABLE_GROUP_REL_SHAPING="${ENABLE_GROUP_REL_SHAPING:-False}"
SR_GATE_THRESHOLD="${SR_GATE_THRESHOLD:-0.50}"
GROUP_REL_MAX_PENALTY="${GROUP_REL_MAX_PENALTY:-0.25}"
GROUP_REL_PERCENTILE="${GROUP_REL_PERCENTILE:-50.0}"
GROUP_REL_SPREAD_FLOOR="${GROUP_REL_SPREAD_FLOOR:-8000}"
MIN_PASS_REWARD="${MIN_PASS_REWARD:-0.60}"
TOGGLE_PERIOD_STEPS="${TOGGLE_PERIOD_STEPS:-0}"
LENGTH_WEIGHTED_BASELINE="${LENGTH_WEIGHTED_BASELINE:-False}"
CLIP_PASS_ADVANTAGE_ZERO="${CLIP_PASS_ADVANTAGE_ZERO:-False}"
REBALANCE_POS_NEG_TOKEN_MASS="${REBALANCE_POS_NEG_TOKEN_MASS:-False}"
PASS_LEN_POWER_BETA="${PASS_LEN_POWER_BETA:-0.0}"
PASS_LEN_ANCHOR_PERCENTILE="${PASS_LEN_ANCHOR_PERCENTILE:-25.0}"
RESUME_MODE="${RESUME_MODE:-disable}"
RESUME_FROM_PATH="${RESUME_FROM_PATH:-}"

# Optional v10 Custom Curriculum Sampler & Heterogeneous Dataset Loader
CUSTOM_SAMPLER_PATH="${CUSTOM_SAMPLER_PATH:-}"
CUSTOM_SAMPLER_NAME="${CUSTOM_SAMPLER_NAME:-}"
SAMPLER_DIFFICULTY_PROFILE="${SAMPLER_DIFFICULTY_PROFILE:-}"
SAMPLER_CURRICULUM_CONFIG="${SAMPLER_CURRICULUM_CONFIG:-}"
SAMPLER_SOURCE_PARQUETS="${SAMPLER_SOURCE_PARQUETS:-}"
CUSTOM_DATASET_PATH="${CUSTOM_DATASET_PATH:-}"
CUSTOM_DATASET_NAME="${CUSTOM_DATASET_NAME:-}"
DRY_RUN_HYDRA="${DRY_RUN_HYDRA:-0}"

# Batching & sequence lengths
BATCH="${BATCH:-4}"
MINI_BATCH="${MINI_BATCH:-$((BATCH / PARAM_SYNC_STEP))}"
N="${N:-8}"
STEPS="${STEPS:-10}"
SAVE_FREQ="${SAVE_FREQ:-10}"
MAX_CKPTS="${MAX_CKPTS:-2}"
TEST_FREQ="${TEST_FREQ:--1}"
VAL_BEFORE="${VAL_BEFORE:-False}"
PROMPT_LEN="${PROMPT_LEN:-10240}"
RESP_LEN="${RESP_LEN:-124928}"
MAX_MODEL_LEN=$((PROMPT_LEN + RESP_LEN))
TOK_PER_GPU="${TOK_PER_GPU:-$(((MAX_MODEL_LEN + SP - 1) / SP))}"
UTIL="${UTIL:-0.80}"
MAX_BATCHED_TOKS="${MAX_BATCHED_TOKS:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
WORKERS="${WORKERS:-4}"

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
export PYTHONPATH="$VERL_SRC:$VEOMNI_SRC:$R:$ROBOUNIVERSE_SRC:$HF_MODULES_CACHE"
export RSTACK_RUNS="$RSTACK_RUNS"
export RSTACK_RECORD_MODE="$RSTACK_RECORD_MODE"
RSTACK_FLEET_MAX_USES="${RSTACK_FLEET_MAX_USES:-0}"
export RSTACK_FLEET_MAX_USES="$RSTACK_FLEET_MAX_USES"
export VERL_FILE_LOGGER_PATH="$OUT/metrics.jsonl"
export TENSORBOARD_DIR="$OUT/tensorboard"
export TOKENIZERS_PARALLELISM=false
if [ -z "${WANDB_API_KEY:-}" ] && [ -f "$RUNS/.wandb_key" ]; then
  export WANDB_API_KEY="$(cat "$RUNS/.wandb_key")"
fi
if [ -n "${WANDB_API_KEY:-}" ]; then
  export WANDB_MODE="${WANDB_MODE:-online}"
  LOGGER="${LOGGER:-[\"console\",\"file\",\"tensorboard\",\"wandb\"]}"
else
  export WANDB_MODE="${WANDB_MODE:-disabled}"
  LOGGER="${LOGGER:-[\"console\",\"file\",\"tensorboard\"]}"
fi
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HYDRA_FULL_ERROR=1
export NCCL_MNNVL_ENABLE="${NCCL_MNNVL_ENABLE:-1}"
export NCCL_CUMEM_ENABLE=1
export NCCL_LAUNCH_ORDER_IMPLICIT=1
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VEOMNI_COMPILE_HYPER_CONN="${VEOMNI_COMPILE_HYPER_CONN:-1}"
export RAY_AUTH_MODE=disabled
export RAY_USE_UVLOOP=0
export PYTHONUNBUFFERED=1

# Keep VEOMNI_RECOMPUTE_LAYERS unset by default (Full GC); forward to Ray workers when explicitly set.
VEOMNI_RECOMPUTE_ARGS=()
if [ -n "${VEOMNI_RECOMPUTE_LAYERS:-}" ]; then
  export VEOMNI_RECOMPUTE_LAYERS
  VEOMNI_RECOMPUTE_ARGS=(
    "+ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_RECOMPUTE_LAYERS=$VEOMNI_RECOMPUTE_LAYERS"
  )
fi

TQ_PIXEL_VALUES_ARGS=()
if [ -n "${TQ_PIXEL_VALUES_DTYPE:-}" ]; then
  TQ_PIXEL_VALUES_ARGS=(
    "actor_rollout_ref.rollout.agent.tq_pixel_values_dtype=$TQ_PIXEL_VALUES_DTYPE"
    "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TQ_PIXEL_VALUES_DTYPE=$TQ_PIXEL_VALUES_DTYPE"
  )
fi

mkdir -p "$OUT/ckpt" "$OUT/tensorboard" "$RSTACK_RUNS" "$HF_MODULES_CACHE" "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"
cd "$R"

OPTIM_ARGS=()
if [ "$OPTIM_STATE_OFFLOAD" = "cpu" ]; then
  OPTIM_ARGS=(
    "+actor_rollout_ref.actor.optim.override_optimizer_config.state_offload=cpu"
    "+actor_rollout_ref.actor.optim.override_optimizer_config.state_offload_device_memory_fraction=$SWAP_MEM_FRAC"
  )
fi

KV_ROLLOUT_ARGS=()
if [ "$KV_CACHE_DTYPE" = "nvfp4" ]; then
  KV_ROLLOUT_ARGS=(
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=nvfp4"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.attention_config.indexer_kv_dtype=fp8"
  )
fi

MTP_ROLLOUT_ARGS=()
if [ "${MTP_K:-0}" -gt 0 ]; then
  MTP_ROLLOUT_ARGS=(
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.sleep_preserve_parameter_names=[*ngram_embedding*,draft.*]"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.method=mtp"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.num_speculative_tokens=$MTP_K"
  )
else
  MTP_ROLLOUT_ARGS=(
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.sleep_preserve_parameter_names=[*ngram_embedding*]"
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
    "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True"
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$TOK_PER_GPU"
    "actor_rollout_ref.ref.veomni.param_offload=True"
    "actor_rollout_ref.ref.veomni.enable_full_shard=$ENABLE_FULL_SHARD"
    "actor_rollout_ref.ref.veomni.ep_sharded_stream_load=True"
    "actor_rollout_ref.ref.veomni.ulysses_parallel_size=$SP"
    "actor_rollout_ref.ref.veomni.expert_parallel_size=$EP"
    "actor_rollout_ref.ref.veomni.ple_parallel_size=$PLE_SIZE"
    "actor_rollout_ref.ref.veomni.freeze_ple_embeddings=$FREEZE_PLE"
    "actor_rollout_ref.ref.veomni.frozen_ple_dtype=$FROZEN_PLE_DTYPE"
    "actor_rollout_ref.ref.veomni.attn_implementation=$ATTN_IMPL"
    "actor_rollout_ref.ref.veomni.moe_implementation=$MOE_IMPL"
    "actor_rollout_ref.ref.veomni.mixed_precision=$MIXED_PRECISION"
    "actor_rollout_ref.ref.veomni.cross_entropy_loss_implementation=liger_kernel"
    "actor_rollout_ref.ref.veomni.rms_norm_implementation=liger_kernel"
    "actor_rollout_ref.ref.veomni.rms_norm_gated_implementation=fla"
    "actor_rollout_ref.ref.veomni.causal_conv1d_implementation=fla"
    "actor_rollout_ref.ref.veomni.chunk_gated_delta_rule_implementation=$GDN_IMPL"
    "actor_rollout_ref.ref.veomni.rotary_pos_emb_implementation=liger_kernel"
    "actor_rollout_ref.ref.veomni.rotary_pos_emb_vision_implementation=liger_kernel"
    "actor_rollout_ref.ref.veomni.qsa_attention_implementation=tilelang"
    "actor_rollout_ref.ref.veomni.qsa_indexer_implementation=eager"
    "actor_rollout_ref.ref.veomni.kv_round_implementation=$KV_ROUND"
    "actor_rollout_ref.ref.veomni.gated_mlp_implementation=liger_kernel"
    "actor_rollout_ref.ref.veomni.load_balancing_loss_implementation=triton"
    "actor_rollout_ref.ref.veomni.batch_invariant=False"
  )
else
  REF_KL_ARGS=(
    "actor_rollout_ref.actor.use_kl_loss=False"
  )
fi

HYDRA_ARGS=(
  model_engine=veomni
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
  +data.apply_chat_template_kwargs.preserve_thinking=True
  actor_rollout_ref.hybrid_engine=False
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.trust_remote_code=True
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.model.use_fused_kernels=True
  actor_rollout_ref.model.fused_kernel_options.impl_backend=triton
  actor_rollout_ref.actor.veomni.enable_fsdp_offload="$FSDP_OFFLOAD"
  actor_rollout_ref.actor.veomni.param_offload="$PARAM_OFFLOAD"
  actor_rollout_ref.actor.veomni.optimizer_offload="$OPTIM_OFFLOAD"
  actor_rollout_ref.actor.veomni.enable_async_activation_offload="$ASYNC_ACT_OFFLOAD"
  actor_rollout_ref.actor.veomni.enable_full_shard="$ENABLE_FULL_SHARD"
  actor_rollout_ref.actor.veomni.ep_sharded_stream_load=True
  actor_rollout_ref.actor.veomni.ulysses_parallel_size="$SP"
  actor_rollout_ref.actor.veomni.expert_parallel_size="$EP"
  actor_rollout_ref.actor.veomni.ple_parallel_size="$PLE_SIZE"
  actor_rollout_ref.actor.veomni.freeze_ple_embeddings="$FREEZE_PLE"
  actor_rollout_ref.actor.veomni.frozen_ple_dtype="$FROZEN_PLE_DTYPE"
  actor_rollout_ref.actor.veomni.freeze_vision_encoder="$FREEZE_VISION"
  actor_rollout_ref.actor.veomni.attn_implementation="$ATTN_IMPL"
  actor_rollout_ref.actor.veomni.moe_implementation="$MOE_IMPL"
  actor_rollout_ref.actor.veomni.mixed_precision="$MIXED_PRECISION"
  actor_rollout_ref.actor.veomni.low_precision_reduce_scatter_comm="$LOW_PREC_RS"
  actor_rollout_ref.actor.pad_to_length="$PAD_TO_LEN"
  actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation=liger_kernel
  actor_rollout_ref.actor.veomni.rms_norm_implementation=liger_kernel
  actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=fla
  actor_rollout_ref.actor.veomni.causal_conv1d_implementation=fla
  actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation="$GDN_IMPL"
  actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation=liger_kernel
  actor_rollout_ref.actor.veomni.rotary_pos_emb_vision_implementation=liger_kernel
  actor_rollout_ref.actor.veomni.qsa_attention_implementation=tilelang
  actor_rollout_ref.actor.veomni.qsa_indexer_implementation=eager
  actor_rollout_ref.actor.veomni.kv_round_implementation="$KV_ROUND"
  actor_rollout_ref.actor.veomni.gated_mlp_implementation=liger_kernel
  actor_rollout_ref.actor.veomni.load_balancing_loss_implementation=triton
  actor_rollout_ref.actor.veomni.batch_invariant=False
  actor_rollout_ref.actor.optim.lr="$LR"
  actor_rollout_ref.actor.optim.lr_scheduler_type="$LR_SCHEDULER"
  actor_rollout_ref.actor.optim.lr_min="$LR_MIN"
  actor_rollout_ref.actor.optim.lr_warmup_steps="$LR_WARMUP"
  actor_rollout_ref.actor.optim.weight_decay="$WEIGHT_DECAY"
  actor_rollout_ref.actor.optim.clip_grad=1.0
  "${OPTIM_ARGS[@]}"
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
  actor_rollout_ref.rollout.top_p=1.0
  actor_rollout_ref.rollout.top_k=-1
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
  "${MTP_ROLLOUT_ARGS[@]}"
  "${KV_ROLLOUT_ARGS[@]}"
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
  "+ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS='4'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.HF_HOME=/home/hal-shared/yuxuan-afd/shared/models/hf"
  "+ray_kwargs.ray_init.runtime_env.env_vars.HF_HUB_OFFLINE='1'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RAY_AUTH_MODE=disabled"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RAY_USE_UVLOOP='0'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.HF_MODULES_CACHE=$HF_MODULES_CACHE"
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$VERL_SRC:$VEOMNI_SRC:$R:$ROBOUNIVERSE_SRC:$HF_MODULES_CACHE"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RSTACK_RUNS=$RSTACK_RUNS"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RSTACK_RECORD_MODE=$RSTACK_RECORD_MODE"
  "+ray_kwargs.ray_init.runtime_env.env_vars.RSTACK_FLEET_MAX_USES='$RSTACK_FLEET_MAX_USES'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_MNNVL_ENABLE='$NCCL_MNNVL_ENABLE'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_CUMEM_ENABLE='1'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_LAUNCH_ORDER_IMPLICIT='1'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ALLREDUCE_USE_FLASHINFER='0'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.TOKENIZERS_PARALLELISM='false'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VEOMNI_COMPILE_HYPER_CONN='$VEOMNI_COMPILE_HYPER_CONN'"
  "${VEOMNI_RECOMPUTE_ARGS[@]}"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH=$OUT/metrics.jsonl"
  "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_MODE=$WANDB_MODE"
  ${WANDB_API_KEY:+"+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_API_KEY=$WANDB_API_KEY"}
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
  trainer.project_name=rstack-rl-qwen4-nvl72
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
echo "[startup-check] R=$R (git=$R_GIT_SHA) | ROBOUNIVERSE_SRC=$ROBOUNIVERSE_SRC (git=$RU_GIT_SHA)"

if [ "$SKIP_PARQUET_PATH_CHECK" != "1" ]; then
  "$PY" - "$R" "$ROBOUNIVERSE_SRC" "$TRAIN_FILES" "$VAL_FILES" <<'PYEOF'
import json
import os
import sys

import pyarrow.parquet as pq

r_root = os.path.realpath(sys.argv[1])
ru_root = os.path.realpath(sys.argv[2])
raw_specs = [sys.argv[3], sys.argv[4]]


def parse_file_list(spec: str) -> list[str]:
    s = spec.strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    return [item.strip().strip("'\"") for item in s.split(",") if item.strip().strip("'\"")]


def is_under(path_str: str, root: str) -> bool:
    rp = os.path.realpath(path_str)
    return rp == root or rp.startswith(root + os.sep)


def unwrap_mapping(val):
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return val if isinstance(val, dict) else {}


def inspect_parquet(path: str) -> list[str]:
    if not os.path.exists(path):
        return [f"Missing parquet file: {path}"]
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    payload_cols = [c for c in ("extra_info", "env_kwargs", "rstack") if c in names]
    if not payload_cols:
        return []
    read_cols = (["data_source"] if "data_source" in names else []) + payload_cols
    tbl = pq.read_table(path, columns=read_cols)
    ds_list = tbl["data_source"].to_pylist() if "data_source" in names else [None] * len(tbl)
    payload_lists = {c: tbl[c].to_pylist() for c in payload_cols}

    errors: list[str] = []
    seen_mismatches: set[tuple[str, str, str]] = set()
    seen_groups: set[str] = set()
    for idx in range(len(tbl)):
        ds = str(ds_list[idx] or "")
        for col in payload_cols:
            info = unwrap_mapping(payload_lists[col][idx])
            if not info:
                continue
            ep = unwrap_mapping(info.get("episode"))
            group = ds or str(ep.get("task") or "").split("/", 1)[0].split("__", 1)[0] or "default"
            env = unwrap_mapping(info.get("env"))
            env_args = unwrap_mapping(env.get("args"))
            cwd = env_args.get("cwd") or info.get("cwd")
            sb = unwrap_mapping(info.get("sandbox"))
            prompt_path = sb.get("prompt")

            if isinstance(cwd, str) and cwd.strip():
                if not (is_under(cwd, r_root) or is_under(cwd, ru_root)):
                    key = ("env.args.cwd", group, cwd)
                    if key not in seen_mismatches:
                        seen_mismatches.add(key)
                        errors.append(
                            f"{path} (row={idx}, group={group}): env.args.cwd={cwd!r} "
                            f"does not match R={r_root!r} or ROBOUNIVERSE_SRC={ru_root!r}"
                        )
            if isinstance(prompt_path, str) and prompt_path.strip() and os.path.isabs(prompt_path):
                if not (is_under(prompt_path, r_root) or is_under(prompt_path, ru_root)):
                    key = ("sandbox.prompt", group, prompt_path)
                    if key not in seen_mismatches:
                        seen_mismatches.add(key)
                        errors.append(
                            f"{path} (row={idx}, group={group}): sandbox.prompt={prompt_path!r} "
                            f"does not match R={r_root!r} or ROBOUNIVERSE_SRC={ru_root!r}"
                        )
            seen_groups.add(group)
    if not errors:
        print(f"[startup-check] Verified {path} ({len(tbl)} rows, {len(seen_groups)} groups) OK")
    return errors


all_errors: list[str] = []
for spec in raw_specs:
    for path in parse_file_list(spec):
        all_errors.extend(inspect_parquet(path))

if all_errors:
    print("[startup-check] FATAL: Parquet checkout path mismatch detected!", file=sys.stderr)
    for err in all_errors:
        print(f"  - {err}", file=sys.stderr)
    print(
        "[startup-check] Rebuild parquets for the target R/ROBOUNIVERSE_SRC checkouts, "
        "or set SKIP_PARQUET_PATH_CHECK=1 to bypass.",
        file=sys.stderr,
    )
    sys.exit(1)
PYEOF
fi

if [ "$CHECK_PARQUET_ONLY" = "1" ]; then
  exit 0
fi

exec "$PY" -m verl.trainer.main_ppo "${HYDRA_ARGS[@]}"
