#!/usr/bin/env bash
# ==============================================================================
# 24-GPU (6-node: 8T + 16R) Muse-Glimmer-1.5-30B v12.8 RL Launch Script
#
# Explicit, self-documenting configuration (NO unsafe implicit fallbacks):
#   - Dataset: clean790 (v12_6_muse15_clean790, 790 zero-crasher tasks)
#   - Sampler: RStackSimpleSampler + family5 soft-weighting (alpha=0.5, cap=2.0)
#   - Engine:  FSDP2 + FA4 + Liger (nvidia-triton RoPE) + SP=2 + use_remove_padding
#              + fused Triton LM-head + vLLM 0.35 (TP=1, BF16 KV, DFlash-2 k=8,
#                topk=32, OMP=1, max_num_seqs=64, ij pos-emb fix, FP32 RoPE inv_freq)
#   - Algo:    Pure Dr.GRPO + token-mean + reinforce + bypass_mode + score_centering
#              + rollout_is=token(2.0) + DAPO filter_groups(raw_reward)
#              + exclude_cut_passes=True + ZERO OPO / ZERO length shaping / ZERO KL
#   - Safety:  RSTACK_RAISE_ON_STOPPED=hard + upstream sync hygiene (#9195/#9196/#9197)
#              + WANDB_API_KEY scrubbed from Hydra CLI args & driver.log
# ==============================================================================
set -euo pipefail

PY="/home/hal-shared/yuxuan-afd/.conda/miniforge3/envs/minisgl-cuda130-fi0611/bin/python"
BASE="/home/hal-shared/yuxuan-afd/shared/code/hal-shao"
RUNS="/home/hal-shared/yuxuan-afd/shared/runs/hal-shao"

DATA="${MUSE15_DATA_DIR:-$RUNS/datasets/v12_6_muse15_clean790}"
ROBOUNIVERSE_SRC="${MUSE15_ROBOUNIVERSE_SRC:-$BASE/robouniverse-mujoco-v12_5_606}"
MODEL="${MUSE15_MODEL:-/home/hal-shared/yuxuan-afd/shared/models/Muse-Glimmer-1.5-30B}"

TRAINER_NODES="${MUSE15_TRAINER_NODES:-10.244.10.71,10.244.11.64}"
ROLLOUT_NODES="${MUSE15_ROLLOUT_NODES:-10.244.6.162,10.244.5.199,10.244.23.245,10.244.22.80}"
TAG="${MUSE15_TAG:-async_sc_muse15_v12_8_790t_24g_8t16r_s0_tokm_drgrpo_noopo_nokl_cut0_fam5_lr6e7_w3_stoponstop_ijfix}"
PORT="${MUSE15_PORT:-6520}"

CUSTOM_DATASET_PATH="${MUSE15_CUSTOM_DATASET_PATH:-$BASE/scripts/rstack_simple_sampler.py}"
CUSTOM_DATASET_NAME="${MUSE15_CUSTOM_DATASET_NAME:-HeterogeneousParquetRLHFDataset}"
CUSTOM_SAMPLER_PATH="${MUSE15_CUSTOM_SAMPLER_PATH:-$BASE/scripts/rstack_simple_sampler.py}"
CUSTOM_SAMPLER_NAME="${MUSE15_CUSTOM_SAMPLER_NAME:-RStackSimpleSampler}"
SAMPLER_CURRICULUM_CONFIG="${MUSE15_SAMPLER_CURRICULUM_CONFIG:-$DATA/simple_sampler_config.v12_8_family5.json}"

LR="${MUSE15_LR:-6.0e-7}"
LR_WARMUP="${MUSE15_LR_WARMUP:-3}"
LR_MIN="${MUSE15_LR_MIN:-0.0}"
USE_KL_LOSS="${MUSE15_USE_KL_LOSS:-False}"
KL_LOSS_COEF="${MUSE15_KL_LOSS_COEF:-0.003}"
RAISE_ON_STOPPED="${MUSE15_RAISE_ON_STOPPED:-hard}"

EXTRA_ARGS=()
if [ "${DRY_RUN_HYDRA:-0}" = "1" ]; then
  EXTRA_ARGS+=(--dry-run-hydra)
fi

exec "$PY" -u "$BASE/scripts/launch_async_sc_nvl72.py" \
  --trainer-nodes "$TRAINER_NODES" \
  --rollout-nodes "$ROLLOUT_NODES" \
  --tag "$TAG" \
  --port "$PORT" \
  --verl-src "$BASE/verl_v12_muse" \
  --rstack-src "$BASE/rstack_v12_5_muse" \
  --robouniverse-src "$ROBOUNIVERSE_SRC" \
  --run-script "$BASE/verl_v12_muse/examples/rstack_muse_glimmer_nvl72/run_nvl72_muse_glimmer_async_sc.sh" \
  --model "$MODEL" \
  --data-dir "$DATA" \
  --data-shuffle False \
  --trainer-ngpus 4 \
  --rollout-ngpus 4 \
  --tp 1 --ep 1 --sp 2 --ple 1 \
  --use-liger True --liger-rope-impl nvidia-triton \
  --dflash-k 8 --omp-num-threads 1 --max-num-seqs 64 \
  --batch 32 --mini-batch 32 --param-sync-step 1 \
  --n 8 --workers 32 --tq-storage-units 8 \
  --max-off-policy-threshold 4 --max-off-policy-strategy drop \
  --watermark-batches 0.75 --max-outstanding-batches 1.25 \
  --lr "$LR" --lr-scheduler constant --lr-min "$LR_MIN" --lr-warmup "$LR_WARMUP" --weight-decay 0.01 \
  --loss-agg-mode token-mean --loss-type reinforce \
  --adv-norm-mode none --norm-adv-std False \
  --use-kl-loss "$USE_KL_LOSS" --kl-loss-coef "$KL_LOSS_COEF" --kl-loss-type low_var_kl \
  --freeze-vision True \
  --rollout-is token --rollout-is-threshold 2.0 --topk-log-probs 32 \
  --kv-cache-dtype auto --util 0.85 \
  --prompt-len 6144 --resp-len 124928 \
  --filter-groups True --filter-groups-metric raw_reward \
  --exclude-cut-passes True --cut-pass-reward-threshold 0.5 \
  --enable-group-rel-shaping False --sr-gate-threshold 0.625 \
  --group-rel-max-penalty 0.0 --group-rel-percentile 50.0 \
  --group-rel-spread-floor 8000 --min-pass-reward 0.0 \
  --toggle-period-steps 0 \
  --length-weighted-baseline False \
  --clip-pass-advantage-zero False \
  --rebalance-pos-neg-token-mass False \
  --pass-len-power-beta 0.0 \
  --pass-len-anchor-percentile 25.0 \
  --turn-spike-max-penalty 0.0 \
  --turn-spike-threshold 2000.0 \
  --turn-spike-scale 6000.0 \
  --adv-tpt-beta 0.0 \
  --adv-mean-excess-thresh 1500.0 \
  --adv-mean-excess-scale 0.0 \
  --adv-ep-len-alpha 0.0 \
  --adv-ep-len-percentile 15.0 \
  --adv-turn-thresh 1200.0 \
  --adv-turn-scale 0.0 \
  --adv-max-turns-cap 32.0 \
  --adv-max-turns-scale 0.0 \
  --dapo-overlong-max-len 124928 \
  --dapo-overlong-buffer-len 30000 \
  --dapo-overlong-penalty-factor 0.0 \
  --mimo-len-max-penalty 0.0 \
  --mimo-len-min-passes 3 \
  --mimo-len-anchor-percentile 25.0 \
  --mimo-len-slack 0.20 \
  --mimo-len-scale 1.00 \
  --resume-mode disable \
  --custom-dataset-path "$CUSTOM_DATASET_PATH" \
  --custom-dataset-name "$CUSTOM_DATASET_NAME" \
  --custom-sampler-path "$CUSTOM_SAMPLER_PATH" \
  --custom-sampler-name "$CUSTOM_SAMPLER_NAME" \
  --sampler-difficulty-profile "" \
  --sampler-curriculum-config "$SAMPLER_CURRICULUM_CONFIG" \
  --param-offload False --optim-offload False --async-act-offload False \
  --tq-pixel-values-dtype bfloat16 \
  --save-contents "[model,optimizer,extra]" \
  --load-contents "[model,optimizer,extra]" \
  --record-mode full --fleet-max-uses 4 \
  --raise-on-stopped "$RAISE_ON_STOPPED" \
  --steps 100 --save-freq 10 --max-ckpts 6 --test-freq 10 \
  --val-before True --val-n 4 --val-top-p 1.0 \
  "${EXTRA_ARGS[@]}" \
  "$@"
