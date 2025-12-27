#!/bin/bash
#
# RA（Reasoning Activation）训练脚本
#
# 作用：
#   - 以推荐模型 checkpoint 为起点，进行 RA 训练。
#   - 每个 epoch 训练完成后（非最后一轮）进行数据重建，
#     使用新的模型生成新的训练数据，进入下一轮迭代。
#
# 路径与调用关系（脚本级）：
#   - 当前脚本：train/scripts/run_training_RA.sh
#   - 调用：train/scripts/train_beauty_RA.py（RA 训练主程序）
#   - 调用：train/scripts/reconstruct_data_parallel.py（并行数据重建）
#   - 依赖：train/scripts/ds_config_zero2.json（DeepSpeed 配置）
#   - 依赖：train/scripts/hostfile（多机/多卡资源）
#
# 典型用法：
#   bash train/scripts/run_training_RA.sh <REC_CHECKPOINT_PATH>
#
# 备注：
#   - 当前脚本会自动检测本机 GPU 数量并作为 --num_gpus 参数
#   - 日志写入每个 epoch 的 logs.log

# 训练配置名（用于输出目录）
export CONFIG_NAME=ReasoningActivation
# 关闭 tokenizer 并行，避免线程警告
export TOKENIZERS_PARALLELISM=false

# 计算脚本目录并切到 train/
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

# 训练总轮数（每轮内部只训练 1 epoch）
NUM_TOTAL_EPOCHS=2
# 初始模型路径（由外部传入，一般是推荐训练的最后 checkpoint）
INITIAL_MODEL_PATH=$1
# 初始训练数据路径（RA 训练数据）
INITIAL_DATA_PATH='../data/training_RA_train.parquet'

# 统一的输出目录前缀
OUTPUT_DIR_BASE="./results/${CONFIG_NAME}"

# 当前循环所使用的模型与数据
CURRENT_MODEL_PATH=${INITIAL_MODEL_PATH}
CURRENT_DATA_PATH=${INITIAL_DATA_PATH}
# 自动获取 GPU 数量
export NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)


# --- Training Loop ---
for (( i=1; i<=${NUM_TOTAL_EPOCHS}; i++ ))
do
    # 每个 epoch 的输出目录
    mkdir -p ${OUTPUT_DIR_BASE}/epoch_${i}
    LOG_FILE="${OUTPUT_DIR_BASE}/epoch_${i}/logs.log"
    echo "=================================" >> ${LOG_FILE}
    echo "          EPOCH ${i} / ${NUM_TOTAL_EPOCHS}" >> ${LOG_FILE}
    echo "=================================" >> ${LOG_FILE}

    echo "[$(date)] Starting training for epoch ${i}..." >> ${LOG_FILE}
    echo "--> Model Path: ${CURRENT_MODEL_PATH}" >> ${LOG_FILE}
    echo "--> Data Path: ${CURRENT_DATA_PATH}" >> ${LOG_FILE}

    # 启动 deepspeed 训练（1 个 epoch），输出到日志
    deepspeed --hostfile=./scripts/hostfile \
        --num_gpus $NUM_GPUS ./scripts/train_beauty_RA.py \
        --model_name_or_path ${CURRENT_MODEL_PATH} \
        --use_lora False \
        --per_device_train_batch_size 2 \
        --num_train_epochs 1 \
        --gradient_checkpointing True \
        --bf16 True \
        --deepspeed ./scripts/ds_config_zero2.json \
        --output_dir ${OUTPUT_DIR_BASE}/epoch_${i} \
        --logging_dir ${OUTPUT_DIR_BASE}/epoch_${i} \
        --data_path ${CURRENT_DATA_PATH} \
        --logging_steps 1 \
        --eval_strategy "no" \
        --eval_on_start False \
        --save_strategy "epoch" \
        --save_total_limit 1 \
        --load_best_model_at_end False \
        --optim adamw_torch \
        --learning_rate 1e-5 \
        --warmup_ratio 0.1 \
        --weight_decay 0.01 \
        --adam_beta1 0.9 \
        --adam_beta2 0.999 \
        --adam_epsilon 1e-8 \
        --max_grad_norm 1.0 \
        --dataloader_num_workers 4 \
        --remove_unused_columns False >> ${LOG_FILE} 2>&1 &

    # 等待训练子进程完成
    TRAIN_PID=$!
    wait $TRAIN_PID

    # 检查训练是否成功
    if [ $? -ne 0 ]; then
        echo "[$(date)] Training for epoch ${i} FAILED. Check log for details." >> ${LOG_FILE}
        exit 1
    fi

    echo "[$(date)] Training for epoch ${i} finished successfully." >> ${LOG_FILE}

    # 更新当前模型路径为本轮输出
    CURRENT_MODEL_PATH=${OUTPUT_DIR_BASE}/epoch_${i}

    # --- Data Reconstruction Step ---
    # 最后一轮不再重建数据
    if [ "$i" -eq ${NUM_TOTAL_EPOCHS} ]; then
        break
    fi

    # 使用当前模型并行重建数据（多 GPU 分片）
    python3 -u ./scripts/reconstruct_data_parallel.py \
        ${CURRENT_MODEL_PATH} \
        ${INITIAL_DATA_PATH} \
        ${CONFIG_NAME} \
        ${i} \
        ${NUM_GPUS} \
        2 >> ${LOG_FILE} 2>&1

    if [ $? -ne 0 ]; then
        echo "[$(date)] Data reconstruction FAILED." >> ${LOG_FILE}
        exit 1
    fi
    echo "[$(date)] Parallel data reconstruction with model ${CURRENT_MODEL_PATH} complete." >> ${LOG_FILE}
    # 更新下一轮训练数据路径
    CURRENT_DATA_PATH=${OUTPUT_DIR_BASE}/epoch_${i}/reconstructed_data.parquet
    echo "CURRENT_DATA_PATH: ${CURRENT_DATA_PATH}" >> ${LOG_FILE}

    echo "[$(date)] Data reconstruction complete." >> ${LOG_FILE}
    echo "---------------------------------\n" >> ${LOG_FILE}
done

# 训练结束总结
echo "[$(date)] All ${NUM_TOTAL_EPOCHS} epochs completed." >> ${LOG_FILE}
echo "Final model is available at: ${CURRENT_MODEL_PATH}" >> ${LOG_FILE}
