#!/bin/bash
set -euo pipefail
#
# 训练阶段 2：推荐训练 + RA（Reasoning Activation）流水线
#
# 作用：
#   1) 先启动推荐训练（SID 推荐任务），产出 checkpoint
#   2) 自动检测最新 checkpoint，并用其作为 RA 训练的初始模型
#
# 路径与调用关系（脚本级）：
#   - 当前脚本：train/run_training_stage2.sh
#   - 调用：train/scripts/run_training_rec.sh -> train/scripts/train_beauty_sid_rec.py
#   - 调用：train/scripts/run_training_RA.sh -> train/scripts/train_beauty_RA.py
#   - 读取：train/results/beauty_sid_rec/checkpoint-*（选择最终 checkpoint）
#
# 典型用法：
#   bash train/run_training_stage2.sh
#
# 备注：
#   - 该脚本会阻塞等待推荐训练完成（通过 pgrep 检测进程名）
#   - 若推荐训练是 nohup 后台运行，需确保进程名匹配

# 计算脚本目录，确保相对路径稳定
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 推荐训练脚本
REC_SCRIPT="${SCRIPT_DIR}/scripts/run_training_rec.sh"
# RA 训练脚本
RA_SCRIPT="${SCRIPT_DIR}/scripts/run_training_RA.sh"
# 推荐训练输出目录（用于搜 checkpoint）
REC_RESULTS_DIR="${SCRIPT_DIR}/results/beauty_sid_rec"
# 通过进程名匹配等待推荐训练结束
REC_PROCESS_PATTERN="train_beauty_sid_rec.py"

# 运行前检查：推荐训练脚本必须存在且可执行
if [[ ! -x "${REC_SCRIPT}" ]]; then
    echo "Error: ${REC_SCRIPT} not found or not executable." >&2
    exit 1
fi

# 运行前检查：RA 训练脚本必须存在且可执行
if [[ ! -x "${RA_SCRIPT}" ]]; then
    echo "Error: ${RA_SCRIPT} not found or not executable." >&2
    exit 1
fi

# --- Stage 1：启动推荐训练 ---
echo "=== Stage 1: Starting recommendation training (run_training_rec.sh) ==="
bash "${REC_SCRIPT}"

# 等待推荐训练进程结束（每 60s 轮询）
echo "Waiting for recommendation training process to complete..."
sleep 10
while pgrep -f "${REC_PROCESS_PATTERN}" > /dev/null; do
    sleep 60
done
echo "Recommendation training finished."

# 校验结果目录存在
if [[ ! -d "${REC_RESULTS_DIR}" ]]; then
    echo "Error: results directory ${REC_RESULTS_DIR} not found." >&2
    exit 1
fi

# 选择最新 checkpoint（按版本号排序）
last_checkpoint=$(ls -d "${REC_RESULTS_DIR}"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)
if [[ -z "${last_checkpoint}" ]]; then
    echo "Error: no checkpoint directories found under ${REC_RESULTS_DIR}." >&2
    exit 1
fi

echo "Identified final checkpoint for RA stage: ${last_checkpoint}"

# --- Stage 2：启动 RA 训练 ---
echo "=== Stage 2: Starting reasoning activation training (run_training_RA.sh) ==="
bash "${RA_SCRIPT}" "${last_checkpoint}"

echo "Pipeline completed successfully."
