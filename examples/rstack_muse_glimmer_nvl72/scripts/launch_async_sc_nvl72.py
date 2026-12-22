"""Safe 1-node (2T+2R) & multi-node (4T+4R / 8T+8R) separate_async + score_centering
Qwen4-35B-A3B RL launcher on NVL72.

Starts an isolated private Ray cluster across our ticketed nodes using `--block` inside
dedicated `start_new_session=True` process groups — NEVER calls `ray stop`, so the
cluster's shared Raylet on every node is completely untouched.

Modes:
  1. Shared single-node (4xGB200 = 2T + 2R):
       --trainer-nodes 10.244.4.4 --rollout-nodes 10.244.4.4 \
       --trainer-ngpus 2 --rollout-ngpus 2 --ep 2 --ple 2 --sp 2 --tp 1
     Starts private Ray head on 10.244.4.4 with resources `{"trainer": 2, "rollout": 2}`.

  2. Disjoint 2-node (8xGB200 = 4T + 4R):
       --trainer-nodes 10.244.4.4 --rollout-nodes <q3-ip> \
       --trainer-ngpus 4 --rollout-ngpus 4 --ep 4 --ple 4 --sp 2 --tp 1
     Starts private Ray head on trainer node with `{"trainer": 4}` and worker on rollout
     node with `{"rollout": 4}`.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
import ray

ADDR = "ray://10.244.22.157:10001"
BASE = "/home/hal-shared/yuxuan-afd/shared/code/hal-shao"
RUNS = "/home/hal-shared/yuxuan-afd/shared/runs/hal-shao"


def _prep_node_env(omp_threads: int = 1, liger_rope_impl: str = "nvidia-triton"):
    os.umask(0o002)
    venv = f"{BASE}/envs/qwen4-rl"
    env = {}
    for k in ("HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "TMPDIR"):
        if k in os.environ:
            env[k] = os.environ[k]
    env.update({
        "CC": "/usr/bin/gcc",
        "CXX": "/usr/bin/g++",
        "CUDA_HOME": "/home/hal-shared/AFD/cuda-13.0",
        "CUDA_PATH": "/home/hal-shared/AFD/cuda-13.0",
        "CUDACXX": "/home/hal-shared/AFD/cuda-13.0/bin/nvcc",
        "PATH": f"{venv}/bin:/home/hal-shared/AFD/cuda-13.0/bin:/usr/bin:/bin",
        "LIBRARY_PATH": "/var/tmp/hal-shao-driver-lib:/home/hal-shared/AFD/cuda-13.0/lib64",
        "TRITON_CACHE_DIR": "/var/tmp/hal-shao-triton",
        "FLASHINFER_WORKSPACE_BASE": "/var/tmp/hal-shao-flashinfer",
        "HF_HOME": "/home/hal-shared/yuxuan-afd/shared/models/hf",
        "RAY_AUTH_MODE": "disabled",
        "RAY_USE_UVLOOP": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": f"{BASE}/cache/vllm_fi_autotune",
        "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": "flashinfer::trtllm_bf16_moe",
        "OMP_NUM_THREADS": str(omp_threads),
        "LIGER_KERNEL_IMPL_ROPE": str(liger_rope_impl),
        "NCCL_MNNVL_ENABLE": "1",
        "NCCL_CUMEM_ENABLE": "1",
        "NCCL_LAUNCH_ORDER_IMPLICIT": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    # Propagate WANDB_API_KEY via raylet process env (NOT Hydra CLI args) so TaskRunnerV1
    # can log online without leaking the secret into Hydra config or driver.log.
    wandb_key = os.environ.get("WANDB_API_KEY", "").strip()
    if not wandb_key:
        wandb_key_file = Path(f"{RUNS}/.wandb_key")
        if wandb_key_file.is_file():
            wandb_key = wandb_key_file.read_text().strip()
    if wandb_key:
        env["WANDB_API_KEY"] = wandb_key
    Path("/var/tmp/hal-shao-driver-lib").mkdir(parents=True, exist_ok=True)
    Path("/var/tmp/hal-shao-triton").mkdir(parents=True, exist_ok=True)
    Path("/var/tmp/hal-shao-flashinfer").mkdir(parents=True, exist_ok=True)
    hf_mod = Path("/var/tmp/hal-shao-hf-modules/transformers_modules")
    hf_mod.mkdir(parents=True, exist_ok=True)
    (hf_mod / "__init__.py").touch(exist_ok=True)
    Path(f"{BASE}/cache/vllm_fi_autotune").mkdir(parents=True, exist_ok=True)
    # Symlink libcuda.so for Triton JIT
    link = Path("/var/tmp/hal-shao-driver-lib/libcuda.so")
    if not link.exists():
        import ctypes
        ctypes.CDLL("libcuda.so.1")
        driver = next(
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "/libcuda.so" in line and line.split()[-1].startswith("/")
        )
        link.symlink_to(driver)
    # Seed FlashInfer JIT cache if empty
    fi_dst = Path("/var/tmp/hal-shao-flashinfer")
    fi_src = Path(f"{BASE}/cache/flashinfer")
    if fi_src.is_dir() and not any(fi_dst.iterdir()):
        subprocess.run(["cp", "-rn", f"{fi_src}/.", str(fi_dst)], check=False)
    return env


def _build_train_env(
    base_env: dict,
    cfg: dict,
    *,
    ray_address: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Build the environment dictionary passed to `run_nvl72_qwen4_async_sc.sh`.

    Shared by both live `run_head_node` and `--dry-run-hydra` so dry-run output
    mirrors live training flags identically.
    """
    tag = cfg["tag"]
    out_dir = f"{RUNS}/{tag}"
    train_env = {
        **base_env,
        "TAG": tag,
        "OUT": out_dir,
        "DATA_DIR": cfg["data_dir"],
        "VERL_SRC": str(cfg["verl_src"]),
        "R": str(cfg["rstack_src"]),
        "RSTACK_RUNS": f"/var/tmp/hal-shao-rstack-runs/{tag}",
        "HF_MODULES_CACHE": "/var/tmp/hal-shao-hf-modules",
        "TRAINER_NNODES": str(cfg["trainer_nnodes"]),
        "TRAINER_NGPUS": str(cfg["trainer_ngpus"]),
        "ROLLOUT_NNODES": str(cfg["rollout_nnodes"]),
        "ROLLOUT_NGPUS": str(cfg["rollout_ngpus"]),
        "TP": str(cfg["tp"]),
        "EP": str(cfg["ep"]),
        "SP": str(cfg["sp"]),
        "PLE_SIZE": str(cfg["ple"]),
        "BATCH": str(cfg["batch"]),
        "MINI_BATCH": str(cfg["mini_batch"] if cfg.get("mini_batch") else (cfg["batch"] // cfg["param_sync_step"])),
        "LR": str(cfg["lr"]),
        "LR_SCHEDULER": str(cfg["lr_scheduler"]),
        "LR_MIN": str(cfg["lr_min"]),
        "LR_WARMUP": str(cfg["lr_warmup"]),
        "WEIGHT_DECAY": str(cfg["weight_decay"]),
        "NORM_ADV_STD": str(cfg["norm_adv_std"]),
        "ADV_NORM_MODE": str(cfg.get("adv_norm_mode") or ""),
        "LOSS_AGG_MODE": str(cfg["loss_agg_mode"]),
        "LOSS_TYPE": str(cfg["loss_type"]),
        "CLIP_RATIO_LOW": str(cfg["clip_ratio_low"]),
        "CLIP_RATIO_HIGH": str(cfg["clip_ratio_high"]),
        "USE_KL_LOSS": str(cfg["use_kl_loss"]),
        "KL_LOSS_COEF": str(cfg["kl_loss_coef"]),
        "KL_LOSS_TYPE": str(cfg["kl_loss_type"]),
        "FREEZE_VISION": str(cfg["freeze_vision"]),
        "KV_CACHE_DTYPE": str(cfg["kv_cache_dtype"]),
        "ROLLOUT_IS": str(cfg["rollout_is"]),
        "ROLLOUT_IS_THRESHOLD": str(cfg["rollout_is_threshold"]),
        "DATA_SHUFFLE": str(cfg["data_shuffle"]),
        "VAL_N": str(cfg["val_n"]),
        "VAL_TOP_P": str(cfg["val_top_p"]),
        "RSTACK_RECORD_MODE": str(cfg["record_mode"]),
        "N": str(cfg["n"]),
        "STEPS": str(cfg["steps"]),
        "SAVE_FREQ": str(cfg["save_freq"]),
        "MAX_CKPTS": str(cfg["max_ckpts"]),
        "TEST_FREQ": str(cfg["test_freq"]),
        "VAL_BEFORE": str(cfg.get("val_before", "False")),
        "PROMPT_LEN": str(cfg["prompt_len"]),
        "RESP_LEN": str(cfg["resp_len"]),
        "UTIL": str(cfg["util"]),
        "WORKERS": str(cfg["workers"]),
        "FILTER_GROUPS": str(cfg["filter_groups"]),
        "FILTER_GROUPS_METRIC": str(cfg["filter_groups_metric"]),
        "EXCLUDE_CUT_PASSES": str(cfg["exclude_cut_passes"]),
        "CUT_PASS_REWARD_THRESHOLD": str(cfg["cut_pass_reward_threshold"]),
        "ENABLE_GROUP_REL_SHAPING": str(cfg["enable_group_rel_shaping"]),
        "SR_GATE_THRESHOLD": str(cfg["sr_gate_threshold"]),
        "GROUP_REL_MAX_PENALTY": str(cfg["group_rel_max_penalty"]),
        "GROUP_REL_PERCENTILE": str(cfg["group_rel_percentile"]),
        "GROUP_REL_SPREAD_FLOOR": str(cfg["group_rel_spread_floor"]),
        "MIN_PASS_REWARD": str(cfg["min_pass_reward"]),
        "TOGGLE_PERIOD_STEPS": str(cfg["toggle_period_steps"]),
        "LENGTH_WEIGHTED_BASELINE": str(cfg.get("length_weighted_baseline", "False")),
        "CLIP_PASS_ADVANTAGE_ZERO": str(cfg.get("clip_pass_advantage_zero", "False")),
        "REBALANCE_POS_NEG_TOKEN_MASS": str(cfg.get("rebalance_pos_neg_token_mass", "False")),
        "PASS_LEN_POWER_BETA": str(cfg.get("pass_len_power_beta", "0.0")),
        "PASS_LEN_ANCHOR_PERCENTILE": str(cfg.get("pass_len_anchor_percentile", "25.0")),
        "TURN_SPIKE_MAX_PENALTY": str(cfg.get("turn_spike_max_penalty", "0.0")),
        "TURN_SPIKE_THRESHOLD": str(cfg.get("turn_spike_threshold", "2000.0")),
        "TURN_SPIKE_SCALE": str(cfg.get("turn_spike_scale", "6000.0")),
        "ADV_TPT_BETA": str(cfg.get("adv_tpt_beta", "0.0")),
        "ADV_MEAN_EXCESS_THRESH": str(cfg.get("adv_mean_excess_thresh", "1500.0")),
        "ADV_MEAN_EXCESS_SCALE": str(cfg.get("adv_mean_excess_scale", "0.0")),
        "ADV_EP_LEN_ALPHA": str(cfg.get("adv_ep_len_alpha", "0.0")),
        "ADV_EP_LEN_PERCENTILE": str(cfg.get("adv_ep_len_percentile", "15.0")),
        "ADV_TURN_THRESH": str(cfg.get("adv_turn_thresh", "1200.0")),
        "ADV_TURN_SCALE": str(cfg.get("adv_turn_scale", "0.0")),
        "ADV_MAX_TURNS_CAP": str(cfg.get("adv_max_turns_cap", "32.0")),
        "ADV_MAX_TURNS_SCALE": str(cfg.get("adv_max_turns_scale", "0.0")),
        "DAPO_OVERLONG_MAX_LEN": str(cfg.get("dapo_overlong_max_len", "124928")),
        "DAPO_OVERLONG_BUFFER_LEN": str(cfg.get("dapo_overlong_buffer_len", "30000")),
        "DAPO_OVERLONG_PENALTY_FACTOR": str(cfg.get("dapo_overlong_penalty_factor", "0.0")),
        "MIMO_LEN_MAX_PENALTY": str(cfg.get("mimo_len_max_penalty", "0.0")),
        "MIMO_LEN_MIN_PASSES": str(cfg.get("mimo_len_min_passes", "3")),
        "MIMO_LEN_ANCHOR_PERCENTILE": str(cfg.get("mimo_len_anchor_percentile", "25.0")),
        "MIMO_LEN_SLACK": str(cfg.get("mimo_len_slack", "0.20")),
        "MIMO_LEN_SCALE": str(cfg.get("mimo_len_scale", "1.00")),
        **({"MODEL": str(cfg["model"])} if cfg.get("model") else {}),
        "RESUME_MODE": str(cfg.get("resume_mode", "disable")),
        "RESUME_FROM_PATH": str(cfg.get("resume_from_path") or ""),
        "CUSTOM_SAMPLER_PATH": str(cfg.get("custom_sampler_path") or ""),
        "CUSTOM_SAMPLER_NAME": str(cfg.get("custom_sampler_name") or ""),
        "SAMPLER_DIFFICULTY_PROFILE": str(cfg.get("sampler_difficulty_profile") or ""),
        "SAMPLER_CURRICULUM_CONFIG": str(cfg.get("sampler_curriculum_config") or ""),
        "SAMPLER_SOURCE_PARQUETS": str(cfg.get("sampler_source_parquets") or ""),
        "CUSTOM_DATASET_PATH": str(cfg.get("custom_dataset_path") or ""),
        "CUSTOM_DATASET_NAME": str(cfg.get("custom_dataset_name") or ""),
        "PARAM_OFFLOAD": str(cfg["param_offload"]),
        "OPTIM_OFFLOAD": str(cfg["optim_offload"]),
        "OPTIM_STATE_OFFLOAD": str(cfg["optim_state_offload"]),
        "SWAP_MEM_FRAC": str(cfg["swap_mem_frac"]),
        "ASYNC_ACT_OFFLOAD": str(cfg["async_act_offload"]),
        "PARAM_SYNC_STEP": str(cfg["param_sync_step"]),
        "MAX_OFF_POLICY_THRESHOLD": str(cfg["max_off_policy_threshold"]),
        "MAX_OFF_POLICY_STRATEGY": str(cfg["max_off_policy_strategy"]),
        "WATERMARK_BATCHES": str(cfg["watermark_batches"]),
        "MAX_OUTSTANDING_BATCHES": str(cfg["max_outstanding_batches"]),
        "TOPK_LOG_PROBS": str(cfg["topk_log_probs"]),
        "BUCKET_MB": str(cfg["bucket_mb"]),
        "TQ_STORAGE_UNITS": str(cfg["tq_storage_units"]),
        "RSTACK_FLEET_MAX_USES": str(cfg["fleet_max_uses"]),
        "RSTACK_RAISE_ON_STOPPED": str(cfg.get("raise_on_stopped", "0")),
        "USE_LIGER": str(cfg.get("use_liger", "True")),
        "LIGER_KERNEL_IMPL_ROPE": str(cfg.get("liger_rope_impl", "nvidia-triton")),
        "DFLASH_K": str(cfg.get("dflash_k", 8)),
        "OMP_NUM_THREADS_VAL": str(cfg.get("omp_num_threads", 1)),
        "OMP_NUM_THREADS": str(cfg.get("omp_num_threads", 1)),
        "MAX_NUM_SEQS": str(cfg.get("max_num_seqs", 64)),
        "VEOMNI_COMPILE_HYPER_CONN": str(cfg.get("veomni_compile_hyper_conn", "1")),
        "SAVE_CONTENTS": str(cfg.get("save_contents", "[model,optimizer,extra]")),
        "LOAD_CONTENTS": str(cfg.get("load_contents", "[model,optimizer,extra]")),
    }
    if dry_run:
        train_env["DRY_RUN_HYDRA"] = "1"
    if ray_address:
        train_env["RAY_ADDRESS"] = ray_address
    if cfg.get("robouniverse_src"):
        train_env["ROBOUNIVERSE_SRC"] = str(cfg["robouniverse_src"])
    if cfg.get("low_prec_rs") is not None:
        train_env["LOW_PREC_RS"] = str(cfg["low_prec_rs"])
    if cfg.get("loss_scale_factor"):
        train_env["LOSS_SCALE_FACTOR"] = str(cfg["loss_scale_factor"])
    if cfg.get("veomni_recompute_layers"):
        train_env["VEOMNI_RECOMPUTE_LAYERS"] = str(cfg["veomni_recompute_layers"])
    if cfg.get("tq_pixel_values_dtype"):
        train_env["TQ_PIXEL_VALUES_DTYPE"] = str(cfg["tq_pixel_values_dtype"])
    return train_env


def _kill_pg(proc):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


@ray.remote(num_cpus=96, num_gpus=4)
def run_worker_node(head_ip: str, worker_ip: str, port: int, resources: dict, stop_file: str, tag: str):
    env = _prep_node_env()
    ray_bin = f"{BASE}/envs/qwen4-rl/bin/ray"
    tmp_dir = f"/tmp/rs_aw_{port}"
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    log_path = f"{RUNS}/{tag}/logs/ray_worker_{worker_ip}.log"
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    # Wait for private head GCS port to accept connections
    deadline = time.time() + 180
    while time.time() < deadline:
        if os.path.exists(stop_file):
            return "stopped_before_join"
        s = socket.socket()
        s.settimeout(2)
        if s.connect_ex((head_ip, port)) == 0:
            s.close()
            break
        s.close()
        time.sleep(2)

    cmd = [
        ray_bin, "start",
        f"--address={head_ip}:{port}",
        f"--node-ip-address={worker_ip}",
        "--num-cpus=96",
        "--num-gpus=4",
        f"--resources={json.dumps(resources)}",
        f"--object-store-memory={32 * 1024**3}",
        f"--temp-dir={tmp_dir}",
        "--disable-usage-stats",
        "--block",
    ]
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                if os.path.exists(stop_file):
                    break
                time.sleep(3)
        finally:
            _kill_pg(proc)
            subprocess.run(["rm", "-rf", tmp_dir], check=False)
    return "worker_exited_cleanly"


@ray.remote(num_cpus=96, num_gpus=4)
def run_head_node(
    head_ip: str,
    port: int,
    head_resources: dict,
    total_gpus: int,
    stop_file: str,
    cfg: dict,
):
    env = _prep_node_env()
    tag = cfg["tag"]
    out_dir = f"{RUNS}/{tag}"
    Path(f"{out_dir}/logs").mkdir(parents=True, exist_ok=True)
    ray_bin = f"{BASE}/envs/qwen4-rl/bin/ray"
    py_bin = f"{BASE}/envs/qwen4-rl/bin/python"
    tmp_dir = f"/tmp/rs_ah_{port}"
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    head_log = f"{out_dir}/logs/ray_head_{head_ip}.log"
    driver_log = f"{out_dir}/logs/driver.log"

    head_cmd = [
        ray_bin, "start", "--head",
        f"--node-ip-address={head_ip}",
        f"--port={port}",
        "--num-cpus=96",
        "--num-gpus=4",
        f"--resources={json.dumps(head_resources)}",
        f"--object-store-memory={32 * 1024**3}",
        f"--temp-dir={tmp_dir}",
        "--disable-usage-stats",
        "--include-dashboard=false",
        "--block",
    ]
    head_proc = None
    train_proc = None
    try:
        with open(head_log, "w") as hlf:
            head_proc = subprocess.Popen(head_cmd, env=env, stdout=hlf, stderr=subprocess.STDOUT, start_new_session=True)
            time.sleep(6)
            wait_env = {**env, "RAY_ADDRESS": f"{head_ip}:{port}"}
            wait_py = (
                "import ray, time; ray.init(address='auto'); "
                f"t0=time.time()\n"
                f"while time.time()-t0 < 180:\n"
                f"  res = ray.cluster_resources()\n"
                f"  g = res.get('GPU', 0)\n"
                f"  tr = res.get('trainer', 0)\n"
                f"  ro = res.get('rollout', 0)\n"
                f"  print(f'Private Ray GPUs: {{g}}/{total_gpus}, trainer={{tr}}, rollout={{ro}}', flush=True)\n"
                f"  if g >= {total_gpus} and tr >= {cfg['trainer_nnodes']*cfg['trainer_ngpus']} and ro >= {cfg['rollout_nnodes']*cfg['rollout_ngpus']}: break\n"
                f"  time.sleep(3)\n"
                f"res = ray.cluster_resources()\n"
                f"assert res.get('GPU', 0) >= {total_gpus} and res.get('trainer', 0) >= {cfg['trainer_nnodes']*cfg['trainer_ngpus']} and res.get('rollout', 0) >= {cfg['rollout_nnodes']*cfg['rollout_ngpus']}, "
                f"f'Private Ray missing resources: {{res}}'\n"
                "ray.shutdown()"
            )
            with open(driver_log, "w") as dlf:
                os.chmod(driver_log, 0o600)
                subprocess.run([py_bin, "-c", wait_py], env=wait_env, stdout=dlf, stderr=subprocess.STDOUT, check=True)
                train_env = _build_train_env(env, cfg, ray_address=f"{head_ip}:{port}", dry_run=False)
                run_sh = str(cfg["run_script"])
                train_proc = subprocess.Popen(
                    ["bash", run_sh],
                    env=train_env, stdout=dlf, stderr=subprocess.STDOUT, start_new_session=True,
                )
                rc = train_proc.wait()
        with open(driver_log) as f:
            tail = f.read()[-12000:]
        return rc, tail
    finally:
        Path(stop_file).write_text("done\n")
        _kill_pg(train_proc)
        _kill_pg(head_proc)
        subprocess.run(["rm", "-rf", tmp_dir], check=False)


def main():
    this_file = Path(__file__).resolve()
    default_verl_src = f"{BASE}/verl_v11_dev" if this_file.parent.name == "scripts" else str(this_file.parents[2])
    default_run_script = (
        f"{BASE}/verl_v11_dev/examples/rstack_qwen4_nvl72/run_nvl72_qwen4_async_sc.sh"
        if this_file.parent.name == "scripts"
        else str(this_file.with_name("run_nvl72_qwen4_async_sc.sh"))
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--trainer-nodes", required=True, help="Comma-separated trainer node IPs (first is private Ray head)")
    ap.add_argument("--rollout-nodes", required=True, help="Comma-separated rollout node IPs (may equal trainer-nodes for 1-node 2T+2R)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--curriculum", default="v3_balanced_24")
    ap.add_argument("--data-dir", default="", help="Explicit dataset directory override (takes precedence over --curriculum)")
    ap.add_argument("--verl-src", default=default_verl_src)
    ap.add_argument("--rstack-src", default=f"{BASE}/rstack_v6_dev")
    ap.add_argument("--robouniverse-src", default="", help="Optional ROBOUNIVERSE_SRC checkout override")
    ap.add_argument("--run-script", default=default_run_script)
    ap.add_argument("--port", type=int, default=6440)
    ap.add_argument("--trainer-ngpus", type=int, default=2)
    ap.add_argument("--rollout-ngpus", type=int, default=2)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--ep", type=int, default=2)
    ap.add_argument("--sp", type=int, default=2)
    ap.add_argument("--ple", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--mini-batch", type=int, default=0, help="Override ppo_mini_batch_size (0 = batch // param_sync_step)")
    ap.add_argument("--lr", default="1e-6", help="Actor AdamW learning rate")
    ap.add_argument("--lr-scheduler", default="constant", help="LR scheduler type (constant, cosine)")
    ap.add_argument("--lr-min", default="0.0", help="Minimum LR for cosine schedule")
    ap.add_argument("--lr-warmup", type=int, default=0, help="Actor LR warmup steps")
    ap.add_argument("--weight-decay", default="0.01", help="Actor AdamW weight decay")
    ap.add_argument("--norm-adv-std", default="True", help="algorithm.norm_adv_by_std_in_grpo (True/False)")
    ap.add_argument("--adv-norm-mode", default="", help="algorithm.adv_norm_mode (group|none|batch; empty=default)")
    ap.add_argument("--loss-agg-mode", default="token-mean", help="Actor loss_agg_mode (token-mean, seq-mean-token-sum-norm, etc.)")
    ap.add_argument("--loss-scale-factor", type=int, default=0, help="Constant loss_scale_factor for seq-mean-token-sum-norm (0 = unset)")
    ap.add_argument("--use-kl-loss", default="False", help="Enable KL loss against ref model (True/False)")
    ap.add_argument("--kl-loss-coef", default="0.003", help="KL loss coefficient when use-kl-loss=True")
    ap.add_argument("--kl-loss-type", default="low_var_kl", help="KL loss type (low_var_kl, kl, mse)")
    ap.add_argument("--freeze-vision", default="False", help="Freeze vision encoder weights during RL (True/False)")
    ap.add_argument("--kv-cache-dtype", default="nvfp4", help="vLLM KV cache dtype (nvfp4, fp8, auto)")
    ap.add_argument("--rollout-is", default="null", help="Rollout IS mode (null, token, sequence)")
    ap.add_argument("--rollout-is-threshold", type=float, default=2.0, help="Upper TIS clip threshold")
    ap.add_argument("--data-shuffle", default="False", help="Dataset shuffle (False keeps block stratification)")
    ap.add_argument("--val-n", type=int, default=1, help="Validation rollouts per val prompt")
    ap.add_argument("--val-top-p", type=float, default=1.0, help="Validation sampling top_p")
    ap.add_argument("--record-mode", default="full", help="RSTACK_RECORD_MODE (full|sample|summary)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--save-freq", type=int, default=10)
    ap.add_argument("--max-ckpts", type=int, default=6)
    ap.add_argument("--test-freq", type=int, default=-1)
    ap.add_argument("--val-before", default="False", help="trainer.val_before_train (True/False)")
    ap.add_argument("--prompt-len", type=int, default=10240)
    ap.add_argument("--resp-len", type=int, default=124928)
    ap.add_argument("--util", type=float, default=0.80)
    ap.add_argument("--filter-groups", default="True")
    ap.add_argument("--filter-groups-metric", default="raw_reward")
    ap.add_argument("--exclude-cut-passes", default="False")
    ap.add_argument("--cut-pass-reward-threshold", type=float, default=0.5)
    ap.add_argument("--enable-group-rel-shaping", default="False")
    ap.add_argument("--sr-gate-threshold", type=float, default=0.50)
    ap.add_argument("--group-rel-max-penalty", type=float, default=0.25)
    ap.add_argument("--group-rel-percentile", type=float, default=50.0)
    ap.add_argument("--group-rel-spread-floor", type=int, default=8000)
    ap.add_argument("--min-pass-reward", type=float, default=0.60)
    ap.add_argument("--toggle-period-steps", type=int, default=0)
    ap.add_argument("--length-weighted-baseline", default="False")
    ap.add_argument("--clip-pass-advantage-zero", default="False")
    ap.add_argument("--rebalance-pos-neg-token-mass", default="False")
    ap.add_argument("--pass-len-power-beta", type=float, default=0.0)
    ap.add_argument("--pass-len-anchor-percentile", type=float, default=25.0)
    ap.add_argument("--turn-spike-max-penalty", type=float, default=0.0)
    ap.add_argument("--turn-spike-threshold", type=float, default=2000.0)
    ap.add_argument("--turn-spike-scale", type=float, default=6000.0)
    ap.add_argument("--adv-tpt-beta", type=float, default=0.0)
    ap.add_argument("--adv-mean-excess-thresh", type=float, default=1500.0)
    ap.add_argument("--adv-mean-excess-scale", type=float, default=0.0)
    ap.add_argument("--adv-ep-len-alpha", type=float, default=0.0)
    ap.add_argument("--adv-ep-len-percentile", type=float, default=15.0)
    ap.add_argument("--adv-turn-thresh", type=float, default=1200.0)
    ap.add_argument("--adv-turn-scale", type=float, default=0.0)
    ap.add_argument("--adv-max-turns-cap", type=float, default=32.0)
    ap.add_argument("--adv-max-turns-scale", type=float, default=0.0)
    ap.add_argument("--dapo-overlong-max-len", type=int, default=124928)
    ap.add_argument("--dapo-overlong-buffer-len", type=int, default=30000)
    ap.add_argument("--dapo-overlong-penalty-factor", type=float, default=0.0)
    ap.add_argument("--mimo-len-max-penalty", type=float, default=0.0)
    ap.add_argument("--mimo-len-min-passes", type=int, default=3)
    ap.add_argument("--mimo-len-anchor-percentile", type=float, default=25.0)
    ap.add_argument("--mimo-len-slack", type=float, default=0.20)
    ap.add_argument("--mimo-len-scale", type=float, default=1.00)
    ap.add_argument("--model", default="", help="Optional MODEL path override (actor_rollout_ref.model.path)")
    ap.add_argument("--resume-mode", default="disable")
    ap.add_argument("--resume-from-path", default="")
    ap.add_argument("--custom-sampler-path", "--sampler-path", dest="custom_sampler_path", default="")
    ap.add_argument("--custom-sampler-name", "--sampler-name", dest="custom_sampler_name", default="")
    ap.add_argument("--sampler-difficulty-profile", default="")
    ap.add_argument("--sampler-curriculum-config", default="")
    ap.add_argument("--sampler-source-parquets", default="")
    ap.add_argument("--custom-dataset-path", "--custom-cls-path", dest="custom_dataset_path", default="")
    ap.add_argument("--custom-dataset-name", "--custom-cls-name", dest="custom_dataset_name", default="")
    ap.add_argument("--dry-run-hydra", action="store_true", help="Print exact Hydra overrides on CPU without touching Ray or GPUs")
    ap.add_argument("--loss-type", default="reinforce", help="bypass_mode loss_type (reinforce|ppo_clip)")
    ap.add_argument("--clip-ratio-low", type=float, default=0.2)
    ap.add_argument("--clip-ratio-high", type=float, default=0.2)
    ap.add_argument("--param-offload", default="False")
    ap.add_argument("--optim-offload", default="False")
    ap.add_argument("--optim-state-offload", default="cpu")
    ap.add_argument("--swap-mem-frac", type=float, default=0.35)
    ap.add_argument("--async-act-offload", default="False")
    ap.add_argument("--low-prec-rs", default=None)
    ap.add_argument("--veomni-compile-hyper-conn", default="1", help="VEOMNI_COMPILE_HYPER_CONN (1|0)")
    ap.add_argument("--veomni-recompute-layers", default="", help="Optional VEOMNI_RECOMPUTE_LAYERS (empty = Full GC)")
    ap.add_argument("--tq-pixel-values-dtype", default="", help="Optional TransferQueue pixel_values dtype (e.g. bfloat16|float32|none)")
    ap.add_argument("--save-contents", default="[model,optimizer,extra]", help="actor_rollout_ref.actor.checkpoint.save_contents")
    ap.add_argument("--load-contents", default="[model,optimizer,extra]", help="actor_rollout_ref.actor.checkpoint.load_contents")
    ap.add_argument("--param-sync-step", type=int, default=1)
    ap.add_argument("--max-off-policy-threshold", type=int, default=5)
    ap.add_argument("--max-off-policy-strategy", default="drop")
    ap.add_argument("--watermark-batches", type=float, default=2.0)
    ap.add_argument("--max-outstanding-batches", type=float, default=4.0)
    ap.add_argument("--topk-log-probs", type=int, default=32)
    ap.add_argument("--bucket-mb", type=int, default=1024)
    ap.add_argument("--tq-storage-units", type=int, default=8)
    ap.add_argument("--fleet-max-uses", type=int, default=0)
    ap.add_argument("--raise-on-stopped", default="0", help="RSTACK_RAISE_ON_STOPPED env var (0|1)")
    ap.add_argument("--use-liger", default="True", help="actor_rollout_ref.model.use_liger (True/False)")
    ap.add_argument("--liger-rope-impl", default="nvidia-triton", help="LIGER_KERNEL_IMPL_ROPE env pin")
    ap.add_argument("--dflash-k", type=int, default=8, help="DFlash-2 num_speculative_tokens (0 disables)")
    ap.add_argument("--omp-num-threads", type=int, default=1, help="OMP_NUM_THREADS for vLLM/trainer workers")
    ap.add_argument("--max-num-seqs", type=int, default=64, help="vLLM max_num_seqs")
    args = ap.parse_args()

    trainer_ips = [x.strip() for x in args.trainer_nodes.split(",") if x.strip()]
    rollout_ips = [x.strip() for x in args.rollout_nodes.split(",") if x.strip()]
    shared_node = (len(trainer_ips) == 1 and trainer_ips == rollout_ips)
    if not shared_node and (set(trainer_ips) & set(rollout_ips)):
        raise ValueError(f"Partially overlapping trainer/rollout nodes not supported: {trainer_ips} vs {rollout_ips}")

    # All 4 NVL72 nodes (1-0, 1-1, 1-12, 1-13) authorized for 8T+8R separate_async.
    head_ip = trainer_ips[0]
    all_nodes_order = []
    node_resources = {}
    if shared_node:
        all_nodes_order = [head_ip]
        node_resources[head_ip] = {"trainer": args.trainer_ngpus, "rollout": args.rollout_ngpus}
    else:
        for ip in trainer_ips:
            all_nodes_order.append(ip)
            node_resources[ip] = {"trainer": args.trainer_ngpus}
        for ip in rollout_ips:
            all_nodes_order.append(ip)
            node_resources[ip] = {"rollout": args.rollout_ngpus}

    total_gpus = len(all_nodes_order) * 4
    cfg = {
        "tag": args.tag,
        "data_dir": args.data_dir if args.data_dir else f"{RUNS}/datasets/libero90_{args.curriculum}",
        "verl_src": args.verl_src,
        "rstack_src": args.rstack_src,
        "robouniverse_src": args.robouniverse_src,
        "run_script": args.run_script,
        "trainer_nnodes": len(trainer_ips),
        "trainer_ngpus": args.trainer_ngpus,
        "rollout_nnodes": len(rollout_ips),
        "rollout_ngpus": args.rollout_ngpus,
        "tp": args.tp,
        "ep": args.ep,
        "sp": args.sp,
        "ple": args.ple,
        "batch": args.batch,
        "mini_batch": args.mini_batch,
        "lr": args.lr,
        "lr_scheduler": args.lr_scheduler,
        "lr_min": args.lr_min,
        "lr_warmup": args.lr_warmup,
        "weight_decay": args.weight_decay,
        "norm_adv_std": args.norm_adv_std,
        "adv_norm_mode": args.adv_norm_mode,
        "loss_agg_mode": args.loss_agg_mode,
        "loss_scale_factor": args.loss_scale_factor,
        "loss_type": args.loss_type,
        "clip_ratio_low": args.clip_ratio_low,
        "clip_ratio_high": args.clip_ratio_high,
        "use_kl_loss": args.use_kl_loss,
        "kl_loss_coef": args.kl_loss_coef,
        "kl_loss_type": args.kl_loss_type,
        "freeze_vision": args.freeze_vision,
        "kv_cache_dtype": args.kv_cache_dtype,
        "rollout_is": args.rollout_is,
        "rollout_is_threshold": args.rollout_is_threshold,
        "data_shuffle": args.data_shuffle,
        "val_n": args.val_n,
        "val_top_p": args.val_top_p,
        "record_mode": args.record_mode,
        "n": args.n,
        "workers": args.workers,
        "steps": args.steps,
        "save_freq": args.save_freq,
        "max_ckpts": args.max_ckpts,
        "test_freq": args.test_freq,
        "val_before": args.val_before,
        "prompt_len": args.prompt_len,
        "resp_len": args.resp_len,
        "util": args.util,
        "filter_groups": args.filter_groups,
        "filter_groups_metric": args.filter_groups_metric,
        "exclude_cut_passes": args.exclude_cut_passes,
        "cut_pass_reward_threshold": args.cut_pass_reward_threshold,
        "enable_group_rel_shaping": args.enable_group_rel_shaping,
        "sr_gate_threshold": args.sr_gate_threshold,
        "group_rel_max_penalty": args.group_rel_max_penalty,
        "group_rel_percentile": args.group_rel_percentile,
        "group_rel_spread_floor": args.group_rel_spread_floor,
        "min_pass_reward": args.min_pass_reward,
        "toggle_period_steps": args.toggle_period_steps,
        "length_weighted_baseline": args.length_weighted_baseline,
        "clip_pass_advantage_zero": args.clip_pass_advantage_zero,
        "rebalance_pos_neg_token_mass": args.rebalance_pos_neg_token_mass,
        "pass_len_power_beta": args.pass_len_power_beta,
        "pass_len_anchor_percentile": args.pass_len_anchor_percentile,
        "turn_spike_max_penalty": args.turn_spike_max_penalty,
        "turn_spike_threshold": args.turn_spike_threshold,
        "turn_spike_scale": args.turn_spike_scale,
        "adv_tpt_beta": args.adv_tpt_beta,
        "adv_mean_excess_thresh": args.adv_mean_excess_thresh,
        "adv_mean_excess_scale": args.adv_mean_excess_scale,
        "adv_ep_len_alpha": args.adv_ep_len_alpha,
        "adv_ep_len_percentile": args.adv_ep_len_percentile,
        "adv_turn_thresh": args.adv_turn_thresh,
        "adv_turn_scale": args.adv_turn_scale,
        "adv_max_turns_cap": args.adv_max_turns_cap,
        "adv_max_turns_scale": args.adv_max_turns_scale,
        "dapo_overlong_max_len": args.dapo_overlong_max_len,
        "dapo_overlong_buffer_len": args.dapo_overlong_buffer_len,
        "dapo_overlong_penalty_factor": args.dapo_overlong_penalty_factor,
        "mimo_len_max_penalty": args.mimo_len_max_penalty,
        "mimo_len_min_passes": args.mimo_len_min_passes,
        "mimo_len_anchor_percentile": args.mimo_len_anchor_percentile,
        "mimo_len_slack": args.mimo_len_slack,
        "mimo_len_scale": args.mimo_len_scale,
        "model": args.model,
        "resume_mode": args.resume_mode,
        "resume_from_path": args.resume_from_path,
        "custom_sampler_path": args.custom_sampler_path,
        "custom_sampler_name": args.custom_sampler_name,
        "sampler_difficulty_profile": args.sampler_difficulty_profile,
        "sampler_curriculum_config": args.sampler_curriculum_config,
        "sampler_source_parquets": args.sampler_source_parquets,
        "custom_dataset_path": args.custom_dataset_path,
        "custom_dataset_name": args.custom_dataset_name,
        "param_offload": args.param_offload,
        "optim_offload": args.optim_offload,
        "optim_state_offload": args.optim_state_offload,
        "swap_mem_frac": args.swap_mem_frac,
        "async_act_offload": args.async_act_offload,
        "low_prec_rs": args.low_prec_rs,
        "veomni_compile_hyper_conn": args.veomni_compile_hyper_conn,
        "veomni_recompute_layers": args.veomni_recompute_layers,
        "tq_pixel_values_dtype": args.tq_pixel_values_dtype,
        "save_contents": args.save_contents,
        "load_contents": args.load_contents,
        "param_sync_step": args.param_sync_step,
        "max_off_policy_threshold": args.max_off_policy_threshold,
        "max_off_policy_strategy": args.max_off_policy_strategy,
        "watermark_batches": args.watermark_batches,
        "max_outstanding_batches": args.max_outstanding_batches,
        "topk_log_probs": args.topk_log_probs,
        "bucket_mb": args.bucket_mb,
        "tq_storage_units": args.tq_storage_units,
        "fleet_max_uses": args.fleet_max_uses,
        "raise_on_stopped": args.raise_on_stopped,
        "use_liger": args.use_liger,
        "liger_rope_impl": args.liger_rope_impl,
        "dflash_k": args.dflash_k,
        "omp_num_threads": args.omp_num_threads,
        "max_num_seqs": args.max_num_seqs,
    }
    if args.dry_run_hydra:
        dry_env = _build_train_env(os.environ, cfg, dry_run=True)
        res = subprocess.run(["bash", cfg["run_script"]], env=dry_env, check=True)
        return res.returncode

    stop_file = f"{RUNS}/{args.tag}/stop_workers.flag"
    Path(f"{RUNS}/{args.tag}/logs").mkdir(parents=True, exist_ok=True)
    if os.path.exists(stop_file):
        os.remove(stop_file)

    for _ in range(10):
        try:
            ray.init(address=ADDR, ignore_reinit_error=True)
            break
        except ConnectionError:
            ray.shutdown()
            time.sleep(5)
    try:
        worker_refs = [
            run_worker_node.options(resources={f"node:{wip}": 0.001}).remote(
                head_ip, wip, args.port, node_resources[wip], stop_file, args.tag
            )
            for wip in all_nodes_order[1:]
        ]
        head_ref = run_head_node.options(resources={f"node:{head_ip}": 0.001}).remote(
            head_ip, args.port, node_resources[head_ip], total_gpus, stop_file, cfg
        )
        rc, tail = ray.get(head_ref)
        print(f"=== async_sc {args.tag} rc={rc} ===")
        print(tail)
        ray.get(worker_refs)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
