#!/bin/bash
# ============================================================
#  Multi-Node Multi-GPU Evaluation Script for CodeVision
#  
#  Usage:
#    - Head node (rank 0):  MASTER_ADDR=<ip> WORLD_SIZE=<N> RANK=0 bash multi_node_eval.sh
#    - Worker node (rank i): MASTER_ADDR=<ip> WORLD_SIZE=<N> RANK=<i> bash multi_node_eval.sh
#
#  Environment Variables (set externally or via scheduler):
#    MASTER_ADDR  - IP address of head node (default: 127.0.0.1)
#    MASTER_PORT  - Ray head port (default: 6379)
#    RANK         - Node rank, 0 = head (default: 0)
#    WORLD_SIZE   - Total number of nodes (default: 1)
# ============================================================
set -euo pipefail

# ------------------------------------------------------------
#  Python Environment
# ------------------------------------------------------------
source ~/.bashrc
source /pfs/ligen/miniconda3/bin/activate codevision
echo "Python: $(which python3)"

# ------------------------------------------------------------
#  Multi-Node Environment
# ------------------------------------------------------------
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-6379}
export NODE_RANK=${RANK:-0}
WORLD_SIZE=${WORLD_SIZE:-1}

# Auto-detect GPUs per node
NGPUS_PER_NODE=$(nvidia-smi -L | wc -l)

echo "============================================================"
echo " Node Rank   : ${NODE_RANK} / $((WORLD_SIZE - 1))"
echo " Master Addr : ${MASTER_ADDR}:${MASTER_PORT}"
echo " GPUs/Node   : ${NGPUS_PER_NODE}"
echo " World Size  : ${WORLD_SIZE}"
echo "============================================================"

# ------------------------------------------------------------
#  Experiment Metadata
# ------------------------------------------------------------
PROJECT_DIR="$(pwd)"
PROJECT_NAME="CodeVision"
EXP_NAME="ckpt62_7_codevision_eval"
SAVE_DIR="/pfs/ligen/code/CodeVision/saves/${EXP_NAME}"
RUNTIME_ENV="verl/trainer/runtime_env.yaml"
export HF_HUB_OFFLINE=1
export WANDB_API_KEY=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

# Ray dashboard address (used by `ray job submit`)
RAY_DASHBOARD_PORT=8265
export RAY_ADDRESS="http://${MASTER_ADDR}:${RAY_DASHBOARD_PORT}"

# Create logs directory
mkdir -p logs

# ------------------------------------------------------------
#  Model & Data Paths
# ------------------------------------------------------------
MODEL_PATH="/pfs/zhangjinghao/running/qwen3vl-8b-full/stage2-sft/sft-instruct-32768-M78-conslr9e5-S88Mcap-neatpacking/checkpoint-18326"

train_files="['/pfs/ligen/code/CodeVision/data/CodeVision-RL/train_group_1.parquet']"

MVTOOLBENCH_DATA="/pfs/ligen/code/CodeVision/data/MVToolBench/mvtoolbench.parquet"
VSTAR_BENCH_VAL_DATA="/pfs/ligen/code/CodeVision/data/Mini-o3/vstar_bench.parquet"
VISUALPROBE_EASY_VAL_DATA="/pfs/ligen/code/CodeVision/data/Mini-o3/visual_probe_easy.parquet"
VISUALPROBE_MEDIUM_VAL_DATA="/pfs/ligen/code/CodeVision/data/Mini-o3/visual_probe_medium.parquet"
VISUALPROBE_HARD_VAL_DATA="/pfs/ligen/code/CodeVision/data/Mini-o3/visual_probe_hard.parquet"

# ------------------------------------------------------------
#  Core Algorithm Hyper-parameters
# ------------------------------------------------------------
adv_estimator="grpo"
loss_agg_mode="token-mean"
clip_ratio_low=0.2
clip_ratio_high=0.28
clip_ratio_c=10.0
use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=True
kl_loss_coef=0.001

# Config File
cfg_path="${PROJECT_DIR}/recipe/codevision/config"
cfg_name="grpo_trainer"
tool_cfg_path="recipe/codevision/config/code_image_tool_config.yaml"
new_sp_path="recipe/codevision/config/sp.txt"

# Batch Size
train_bsz=64
train_mini_bsz=32

train_micro_bsz_per_gpu=1
infer_micro_bsz_per_gpu=1
n_resp_per_prompt=8
max_turns=12

# Sequence Length
max_prompt_len=$((1024 * 16))
max_resp_len=$((1024 * 16))
max_tool_resp_len=$((1024 * 10))
max_image_resolution=$((1024 * 8 * 28 * 28))

# Performance Related Parameter
offload=True
train_sp_size=1
infer_tp_size=4
use_dynamic_bsz=False
actor_ppo_max_token_len=$((max_prompt_len + max_resp_len))
infer_ppo_max_token_len=$((max_prompt_len + max_resp_len))
max_num_batched_tokens=$((max_prompt_len + max_resp_len))

# Reward Model
tool_reward_enable=True
tool_reward_alpha=1.0
tool_reward_beta=0.0
tool_reward_gamma=0.5
tool_reward_delta=0.5
format_reward_weight=0.1
exec_reward_weight=0.0
emerge_reward_weight=0.2

exploration_reward_enable=False
exploration_reward_weight=0.0
exploration_decay_steps=0

# Trainer Schedule & Logging
val_before_train=True
test_freq=20
save_freq=400
total_epochs=1
log_val_generations=8
log_train_generations=8
log_train_freq=20

# Only test mode, training will not start
ONLY_TEST=True
VAL_METRICS_OUTPUT="/pfs/ligen/code/CodeVision/saves/${EXP_NAME}/metrics.json"
val_bsz=8

# NNODES is now determined by WORLD_SIZE
NNODES=${WORLD_SIZE}

# ============================================================
#  Ray Cluster Setup: Head vs Worker
# ============================================================
if [ "${NODE_RANK}" -eq 0 ]; then
    # ----------------------------------------------------------
    #  HEAD NODE
    # ----------------------------------------------------------
    echo "[Head Node] Starting Ray Head..."
    ray start --head \
        --port=${MASTER_PORT} \
        --dashboard-port=${RAY_DASHBOARD_PORT} \
        --num-gpus=${NGPUS_PER_NODE} \
        --include-dashboard=True \
        --disable-usage-stats \
        --node-ip-address ${MASTER_ADDR}

    echo "[Head Node] Waiting for all ${WORLD_SIZE} node(s) to join the cluster..."
    # Wait until all worker nodes have connected
    EXPECTED_GPUS=$((WORLD_SIZE * NGPUS_PER_NODE))
    RETRY=0
    MAX_RETRY=60  # Max wait ~5 minutes (60 * 5s)
    while true; do
        CONNECTED_GPUS=$(python3 -c "import ray; ray.init(address='auto'); print(int(ray.cluster_resources().get('GPU', 0))); ray.shutdown()" 2>/dev/null || echo 0)
        echo "[Head Node] Connected GPUs: ${CONNECTED_GPUS} / ${EXPECTED_GPUS} (attempt ${RETRY}/${MAX_RETRY})"
        if [ "${CONNECTED_GPUS}" -ge "${EXPECTED_GPUS}" ]; then
            echo "[Head Node] All nodes joined. Proceeding to submit job."
            break
        fi
        RETRY=$((RETRY + 1))
        if [ "${RETRY}" -ge "${MAX_RETRY}" ]; then
            echo "[Head Node] WARNING: Timeout waiting for all nodes. Proceeding with ${CONNECTED_GPUS} GPUs."
            break
        fi
        sleep 5
    done

    # ----------------------------------------------------------
    #  Submit the evaluation job
    # ----------------------------------------------------------
    echo "[Head Node] Submitting evaluation job..."
    ray job submit --no-wait \
        --working-dir $(pwd) \
        --runtime-env="${RUNTIME_ENV}" \
        -- python3 -m verl.trainer.main_ppo \
        --config-path=${cfg_path} \
        --config-name=${cfg_name} \
        algorithm.adv_estimator=${adv_estimator} \
        algorithm.use_kl_in_reward=${use_kl_in_reward} \
        algorithm.kl_ctrl.kl_coef=${kl_coef} \
        data.train_batch_size=${train_bsz} \
        data.val_batch_size=${val_bsz} \
        data.max_prompt_length=${max_prompt_len} \
        data.max_response_length=${max_resp_len} \
        data.filter_overlong_prompts=False \
        data.truncation="error" \
        data.return_raw_chat=True \
        data.train_files=${train_files} \
        data.val_files=[${MVTOOLBENCH_DATA},${VSTAR_BENCH_VAL_DATA},${VISUALPROBE_EASY_VAL_DATA},${VISUALPROBE_MEDIUM_VAL_DATA},${VISUALPROBE_HARD_VAL_DATA}] \
        data.return_multi_modal_inputs=False \
        +data.replace_system_prompt=True \
        +data.new_sp_path=${new_sp_path} \
        +data.enable_image_resize=True \
        +data.max_image_resolution=${max_image_resolution} \
        actor_rollout_ref.model.path=${MODEL_PATH} \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.ppo_mini_batch_size=${train_mini_bsz} \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${train_micro_bsz_per_gpu} \
        actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
        actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
        actor_rollout_ref.actor.entropy_coeff=0.0 \
        actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
        actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
        actor_rollout_ref.actor.ulysses_sequence_parallel_size=${train_sp_size} \
        actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
        actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
        actor_rollout_ref.actor.clip_ratio_c=${clip_ratio_c} \
        actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${infer_micro_bsz_per_gpu} \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.mode=async \
        actor_rollout_ref.rollout.enforce_eager=True \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
        actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
        actor_rollout_ref.rollout.tensor_model_parallel_size=${infer_tp_size} \
        actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${max_turns} \
        actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
        actor_rollout_ref.rollout.multi_turn.max_tool_response_length=${max_tool_resp_len} \
        actor_rollout_ref.rollout.multi_turn.format=hermes \
        actor_rollout_ref.rollout.multi_turn.tool_config_path=${tool_cfg_path} \
        actor_rollout_ref.rollout.agent.num_workers=8 \
        actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
        actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
        actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens} \
        actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${infer_micro_bsz_per_gpu} \
        actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
        actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
        +reward_model.tool_reward.enable=${tool_reward_enable} \
        +reward_model.tool_reward.alpha=${tool_reward_alpha} \
        +reward_model.tool_reward.beta=${tool_reward_beta} \
        +reward_model.tool_reward.gamma=${tool_reward_gamma} \
        +reward_model.tool_reward.delta=${tool_reward_delta} \
        +reward_model.format_reward_weight=${format_reward_weight} \
        +reward_model.exec_reward_weight=${exec_reward_weight} \
        +reward_model.emerge_reward_weight=${emerge_reward_weight} \
        +reward_model.exploration_reward.enable=${exploration_reward_enable} \
        +reward_model.exploration_reward.weight=${exploration_reward_weight} \
        +reward_model.exploration_reward.decay_steps=${exploration_decay_steps} \
        trainer.critic_warmup=0 \
        trainer.val_before_train=${val_before_train} \
        trainer.logger='["console","wandb"]' \
        trainer.project_name=${PROJECT_NAME} \
        trainer.experiment_name=${EXP_NAME} \
        trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
        trainer.nnodes=${NNODES} \
        trainer.save_freq=${save_freq} \
        trainer.test_freq=${test_freq} \
        trainer.log_val_generations=${log_val_generations} \
        +trainer.log_train_generations=${log_train_generations} \
        +trainer.log_train_freq=${log_train_freq} \
        trainer.total_epochs=${total_epochs} \
        trainer.default_local_dir=${SAVE_DIR} \
        trainer.resume_mode=auto \
        +trainer.only_test=${ONLY_TEST} \
        +trainer.val_metrics_output=${VAL_METRICS_OUTPUT} \
        2>&1 | tee "logs/head_node_${NODE_RANK}.log"

    echo "[Head Node] Job submitted. Waiting for completion..."

    # ----------------------------------------------------------
    #  Wait for the Ray job to finish, then clean up
    # ----------------------------------------------------------
    # Poll the latest job status until it's no longer RUNNING/PENDING
    while true; do
        JOB_STATUS=$(ray job list 2>/dev/null | head -5 | grep -oP '(?<=status: )\w+' || echo "UNKNOWN")
        if [[ "${JOB_STATUS}" == "SUCCEEDED" ]]; then
            echo "[Head Node] Evaluation job SUCCEEDED."
            break
        elif [[ "${JOB_STATUS}" == "FAILED" || "${JOB_STATUS}" == "STOPPED" ]]; then
            echo "[Head Node] Evaluation job ${JOB_STATUS}. Check logs for details."
            break
        fi
        echo "[Head Node] Job status: ${JOB_STATUS}. Waiting..."
        sleep 30
    done

    echo "[Head Node] Stopping Ray..."
    ray stop
    echo "[Head Node] Done."

else
    # ----------------------------------------------------------
    #  WORKER NODE
    # ----------------------------------------------------------
    echo "[Worker Node ${NODE_RANK}] Connecting to Ray Head at ${MASTER_ADDR}:${MASTER_PORT}..."

    ray start \
        --address="${MASTER_ADDR}:${MASTER_PORT}" \
        --num-gpus=${NGPUS_PER_NODE} \
        --disable-usage-stats \
        --node-ip-address $(hostname -I | awk '{print $1}')

    echo "[Worker Node ${NODE_RANK}] Connected. Waiting for job to finish..."

    # Poll: stay alive until the Ray cluster / head node signals completion
    while true; do
        # Check if Ray is still running on this node
        if ! ray status &>/dev/null; then
            echo "[Worker Node ${NODE_RANK}] Ray is no longer reachable. Exiting."
            break
        fi

        # Check for active jobs via the head node
        ACTIVE_JOBS=$(ray job list 2>/dev/null | grep -c "RUNNING\|PENDING" || echo 0)
        if [ "${ACTIVE_JOBS}" -lt 1 ]; then
            echo "[Worker Node ${NODE_RANK}] No active jobs detected. Stopping."
            break
        fi

        sleep 60
    done

    echo "[Worker Node ${NODE_RANK}] Stopping Ray..."
    ray stop
    echo "[Worker Node ${NODE_RANK}] Done."
fi
