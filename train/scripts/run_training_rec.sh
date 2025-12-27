#!/bin/bash
#
# 推荐训练启动脚本（SID 推荐任务）
#
# 作用：
#   - 调用 train/scripts/train_beauty_sid_rec.py 进行推荐训练。
#   - 支持可选 LoRA（默认关闭）。
#   - 将训练日志输出到 beauty_sid_rec.log。
#
# 路径与调用关系（脚本级）：
#   - 当前脚本：train/scripts/run_training_rec.sh
#   - 调用：train/scripts/train_beauty_sid_rec.py
#   - 依赖：train/scripts/ds_config_zero2.json（DeepSpeed 配置）
#   - 依赖：train/scripts/hostfile（多机/多卡资源）
#   - 读取：../basemodel/merged_beauty_model_1-1（模型输入）
#   - 读取：../data/training_prediction_sid_data_*.parquet（训练/验证数据）
#
# 典型用法：
#   bash train/scripts/run_training_rec.sh
#
# 备注：
#   - nohup + & 会使训练在后台运行
#   - 若仅单机单卡，可把 --num_gpus 设为 1 并改 hostfile

# 计算脚本目录并切到 train/（便于使用相对路径）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

# 输入模型目录（合并后的模型，或可改为扩词模型）
MODEL_DIR="../basemodel/merged_beauty_model_1-1"
# 训练/验证数据
TRAIN_DATA="../data/training_prediction_sid_data_train.parquet"
VAL_DATA="../data/training_prediction_sid_data_val.parquet"

# 是否启用 LoRA（true/false）
USE_LORA=false

# 组装 deepspeed 命令（数组形式便于条件拼接）
DEEPSPEED_CMD=(
    deepspeed
    --hostfile=./scripts/hostfile
    --num_gpus 8
    ./scripts/train_beauty_sid_rec.py
    --model_name_or_path "${MODEL_DIR}"
    --train_data_path "${TRAIN_DATA}"
    --val_data_path "${VAL_DATA}"
)

# 若开启 LoRA，追加 LoRA 相关参数；否则显式关闭 LoRA
if [ "${USE_LORA}" = "true" ]; then
    DEEPSPEED_CMD+=(
        --use_lora True
        --lora_r 128
        --lora_alpha 128
        --lora_dropout 0.05
        --lora_target_modules "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    )
else
    DEEPSPEED_CMD+=(--use_lora False)
fi

# 追加通用训练参数（批大小、epoch、优化器等）
DEEPSPEED_CMD+=(
    --per_device_train_batch_size 2
    --num_train_epochs 6
    --gradient_checkpointing True
    --bf16 True
    --deepspeed ./scripts/ds_config_zero2.json
    --output_dir ./results/beauty_sid_rec
    --logging_dir ./logs/beauty_sid_rec
    --logging_steps 10
    --eval_strategy epoch
    --eval_on_start False
    --save_strategy epoch
    --save_total_limit 10
    --metric_for_best_model eval_loss
    --greater_is_better False
    --load_best_model_at_end True
    --optim adamw_torch
    --learning_rate 1e-5
    --warmup_ratio 0.1
    --weight_decay 0.01
    --adam_beta1 0.9
    --adam_beta2 0.999
    --adam_epsilon 1e-8
    --max_grad_norm 1.0
    --dataloader_num_workers 4
    --remove_unused_columns False
)

# 后台启动训练并写日志
nohup "${DEEPSPEED_CMD[@]}" >> beauty_sid_rec.log 2>&1 &
