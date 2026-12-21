#!/usr/bin/env bash
# 24-GPU (6-node: 8T + 16R) Muse-Glimmer-1.5-30B v12.5 RL Launch Script
# Engine: FSDP2 + FA4 + Liger (nvidia-triton RoPE) + SP=2 + use_remove_padding + fused Triton LM-head
#         + vLLM 0.35 (TP=1, BF16 KV, DFlash-2 k=8, topk=32, Gemma4-style dedup_image_tokens, OMP=1)
# Algorithm: GRPO + DAPO filter_groups + L_p25/L + OPO + token-mean + score_centering
set -euo pipefail

PY="/home/hal-shared/yuxuan-afd/.conda/miniforge3/envs/minisgl-cuda130-fi0611/bin/python"
BASE="/home/hal-shared/yuxuan-afd/shared/code/hal-shao"
RUNS="/home/hal-shared/yuxuan-afd/shared/runs/hal-shao"
DATA="${MUSE15_DATA_DIR:-$RUNS/datasets/v12_5_muse15_606tasks}"
ROBOUNIVERSE_SRC="${MUSE15_ROBOUNIVERSE_SRC:-$BASE/robouniverse-mujoco-v12_5_606}"

TRAINER_NODES="${MUSE15_TRAINER_NODES:-10.244.10.71,10.244.11.64}"
ROLLOUT_NODES="${MUSE15_ROLLOUT_NODES:-10.244.6.162,10.244.5.199,10.244.23.245,10.244.22.80}"
TAG="${MUSE15_TAG:-async_sc_muse15_v12_5_606t_24g_8t16r_opt_p25_opo_tokm_b32_mb32_s1_lr1e6}"
PORT="${MUSE15_PORT:-6496}"

CUSTOM_DATASET_PATH="${MUSE15_CUSTOM_DATASET_PATH:-$BASE/scripts/rstack_curriculum_sampler_v12.py}"
CUSTOM_DATASET_NAME="${MUSE15_CUSTOM_DATASET_NAME:-HeterogeneousParquetRLHFDataset}"
CUSTOM_SAMPLER_PATH="${MUSE15_CUSTOM_SAMPLER_PATH:-$BASE/scripts/rstack_curriculum_sampler_v12.py}"
CUSTOM_SAMPLER_NAME="${MUSE15_CUSTOM_SAMPLER_NAME:-CurriculumStreamingDataloaderAsync}"
SAMPLER_DIFFICULTY_PROFILE="${MUSE15_SAMPLER_DIFFICULTY_PROFILE-$DATA/v12_difficulty_profile.json}"
SAMPLER_CURRICULUM_CONFIG="${MUSE15_SAMPLER_CURRICULUM_CONFIG-$DATA/v12_sample_mixer_curriculum_config.json}"

EXCLUDE_CUT_PASSES="${MUSE15_EXCLUDE_CUT_PASSES:-False}"
DAPO_OVERLONG_PENALTY_FACTOR="${MUSE15_DAPO_OVERLONG_PENALTY_FACTOR:-0.5}"
MIMO_LEN_MAX_PENALTY="${MUSE15_MIMO_LEN_MAX_PENALTY:-0.0}"
MIMO_LEN_MIN_PASSES="${MUSE15_MIMO_LEN_MIN_PASSES:-3}"
MIMO_LEN_ANCHOR_PERCENTILE="${MUSE15_MIMO_LEN_ANCHOR_PERCENTILE:-25.0}"
MIMO_LEN_SLACK="${MUSE15_MIMO_LEN_SLACK:-0.20}"
MIMO_LEN_SCALE="${MUSE15_MIMO_LEN_SCALE:-1.00}"
LR_MIN="${MUSE15_LR_MIN:-0.0}"

exec "$PY" -u "$BASE/scripts/launch_async_sc_nvl72.py" \
  --trainer-nodes "$TRAINER_NODES" \
  --rollout-nodes "$ROLLOUT_NODES" \
  --tag "$TAG" \
  --port "$PORT" \
  --verl-src "$BASE/verl_v12_muse" \
  --rstack-src "$BASE/rstack_v12_5_muse" \
  --robouniverse-src "$ROBOUNIVERSE_SRC" \
  --run-script "$BASE/verl_v12_muse/examples/rstack_muse_glimmer_nvl72/run_nvl72_muse_glimmer_async_sc.sh" \
  --data-dir "$DATA" \
  --trainer-ngpus 4 \
  --rollout-ngpus 4 \
  --tp 1 --ep 1 --sp 2 --ple 1 \
  --use-liger True --liger-rope-impl nvidia-triton \
  --dflash-k 8 --omp-num-threads 1 --max-num-seqs 64 \
  --batch 32 --mini-batch 32 --param-sync-step 1 \
  --n 8 --workers 32 --tq-storage-units 8 \
  --max-off-policy-threshold 4 --max-off-policy-strategy drop \
  --watermark-batches 0.75 --max-outstanding-batches 1.75 \
  --lr 1.0e-6 --lr-scheduler constant --lr-min "$LR_MIN" --lr-warmup 0 --weight-decay 0.01 \
  --loss-agg-mode prompt-level --loss-type reinforce \
  --adv-norm-mode none --norm-adv-std False \
  --use-kl-loss False --freeze-vision True \
  --rollout-is token --rollout-is-threshold 2.0 --topk-log-probs 32 \
  --kv-cache-dtype auto --util 0.85 \
  --prompt-len 6144 --resp-len 124928 \
  --filter-groups True --filter-groups-metric raw_reward \
  --exclude-cut-passes "$EXCLUDE_CUT_PASSES" --cut-pass-reward-threshold 0.5 \
  --enable-group-rel-shaping False --sr-gate-threshold 0.625 \
  --group-rel-max-penalty 0.0 --group-rel-percentile 50.0 \
  --group-rel-spread-floor 8000 --min-pass-reward 0.70 \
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
  --adv-ep-len-percentile 25.0 \
  --adv-turn-thresh 1400.0 \
  --adv-turn-scale 0.0 \
  --adv-max-turns-cap 32.0 \
  --adv-max-turns-scale 0.0 \
  --dapo-overlong-max-len 124928 \
  --dapo-overlong-buffer-len 45000 \
  --dapo-overlong-penalty-factor "$DAPO_OVERLONG_PENALTY_FACTOR" \
  --mimo-len-max-penalty "$MIMO_LEN_MAX_PENALTY" \
  --mimo-len-min-passes "$MIMO_LEN_MIN_PASSES" \
  --mimo-len-anchor-percentile "$MIMO_LEN_ANCHOR_PERCENTILE" \
  --mimo-len-slack "$MIMO_LEN_SLACK" \
  --mimo-len-scale "$MIMO_LEN_SCALE" \
  --resume-mode disable \
  --custom-dataset-path "$CUSTOM_DATASET_PATH" \
  --custom-dataset-name "$CUSTOM_DATASET_NAME" \
  --custom-sampler-path "$CUSTOM_SAMPLER_PATH" \
  --custom-sampler-name "$CUSTOM_SAMPLER_NAME" \
  --sampler-difficulty-profile "$SAMPLER_DIFFICULTY_PROFILE" \
  --sampler-curriculum-config "$SAMPLER_CURRICULUM_CONFIG" \
  --param-offload False --optim-offload False --async-act-offload False \
  --tq-pixel-values-dtype bfloat16 \
  --save-contents "[model,optimizer,extra]" \
  --load-contents "[model,optimizer,extra]" \
  --record-mode sample --fleet-max-uses 4 \
  --steps 300 --save-freq 10 --max-ckpts 6 --test-freq 10 \
  --val-n 2 --val-top-p 1.0 \
  "$@"
