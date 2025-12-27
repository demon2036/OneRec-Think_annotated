#!/bin/bash
#
# 训练阶段 1：对齐训练（SID 特殊 token 的可训练嵌入对齐）
#
# 作用：
#   - 使用 train/scripts/train_beauty_align.py 在基础模型上做“对齐训练”。
#   - 该阶段主要训练 SID 特殊 token 的嵌入，使模型理解 SID 格式。
#
# 路径与调用关系（脚本级）：
#   - 当前脚本：train/run_training_stage1.sh
#   - 调用：train/scripts/train_beauty_align.py（通过 deepspeed 启动）
#   - 依赖：train/scripts/ds_config_zero2.json（DeepSpeed 配置）
#   - 依赖：train/scripts/hostfile（多机/多卡资源）
#
# 典型用法：
#   bash train/run_training_stage1.sh
#
# 备注：
#   - nohup + & 会使训练在后台运行，日志写入 beauty_align.log
#   - 如需单机单卡调试，可改为：--num_gpus 1 并调整 hostfile

# 当前脚本所在目录（train/）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 切换到 train/，确保相对路径正确
cd "${SCRIPT_DIR}"

# 基础模型目录（应为已扩词版本）
MODEL_DIR="../basemodel/Qwen3-1-7B-expand"
# 训练/验证数据（parquet）
TRAIN_DATA="../data/training_align_data_train.parquet"
VAL_DATA="../data/training_align_data_val.parquet"

# 使用 deepspeed 启动训练脚本（后台运行，日志重定向）
nohup deepspeed --hostfile=./scripts/hostfile \
    --num_gpus 8 ./scripts/train_beauty_align.py \
    --model_dir "${MODEL_DIR}" \
    --train_data_path "${TRAIN_DATA}" \
    --val_data_path "${VAL_DATA}" \
    --per_device_train_batch_size 8 \
    --num_train_epochs 15 \
    --gradient_checkpointing True \
    --bf16 True \
    --deepspeed ./scripts/ds_config_zero2.json \
    --output_dir ./results/beauty_align \
    --logging_dir ./logs/beauty_sid_align \
    --logging_steps 10 \
    --eval_strategy epoch \
    --eval_on_start False \
    --save_strategy epoch \
    --save_total_limit 15 \
    --metric_for_best_model eval_loss \
    --greater_is_better False \
    --load_best_model_at_end True \
    --optim adamw_torch \
    --learning_rate 1e-4 \
    --warmup_ratio 0.0 \
    --weight_decay 0.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.999 \
    --adam_epsilon 1e-8 \
    --max_grad_norm 1.0 \
    --dataloader_num_workers 4 \
    --remove_unused_columns False >> beauty_align.log 2>&1 &
