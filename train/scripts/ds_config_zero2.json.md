# ds_config_zero2.json 说明（DeepSpeed 配置）

文件路径：`train/scripts/ds_config_zero2.json`

用途：
- 为 deepspeed 训练脚本提供 ZeRO-2 + BF16 的默认配置。
- 被以下脚本引用：
  - `train/run_training_stage1.sh`
  - `train/scripts/run_training_rec.sh`
  - `train/scripts/run_training_RA.sh`

## 关键字段逐项说明

### 1) fp16 / bf16
- `fp16.enabled: false`
  - 不启用 FP16。
- `bf16.enabled: true`
  - 启用 BF16（若硬件支持），通常更稳定。

### 2) zero_optimization
- `stage: 2`
  - ZeRO-2：优化器状态与梯度分片，显著节省显存。
- `allgather_partitions: true`
  - 需要参数时进行 all-gather。
- `allgather_bucket_size: 2e8`
  - all-gather 的 bucket 大小（字节），影响通信/内存平衡。
- `overlap_comm: true`
  - 计算与通信重叠以提升效率。
- `reduce_scatter: true`
  - 反向梯度使用 reduce-scatter，减小通信开销。
- `reduce_bucket_size: 2e8`
  - reduce bucket 大小。
- `contiguous_gradients: true`
  - 将梯度连续化以减少内存碎片。

### 3) gradient_accumulation_steps / gradient_clipping
- `gradient_accumulation_steps: "auto"`
  - 由 deepspeed 自动推断累积步数。
- `gradient_clipping: "auto"`
  - 自动使用外部传入的 max_grad_norm。

### 4) train_batch_size / train_micro_batch_size_per_gpu
- `"auto"`
  - 由 deepspeed 从 CLI 参数中推断。
  - 与 `--per_device_train_batch_size`、`--gradient_accumulation_steps` 配合使用。

### 5) optimizer
- `type: "AdamW"`
  - 使用 AdamW 优化器。
- `params: lr / betas / eps / weight_decay = "auto"`
  - 由外部 TrainingArguments / CLI 参数自动注入。

### 6) scheduler
- `type: "WarmupLR"`
  - 预热学习率调度。
- `params: warmup_* = "auto"`
  - 由外部 TrainingArguments / CLI 参数自动注入。

## 常见改动建议（不修改脚本，仅说明）

- 单机单卡调试：可保持此配置不变，但在启动脚本中将 `--num_gpus 1`。
- 显存不足：
  - 降低 `--per_device_train_batch_size`，或提高梯度累积。
  - 或改为 ZeRO-3（需额外验证）。
- 不支持 BF16 的硬件：
  - 将 `bf16.enabled` 设为 false，开启 `fp16.enabled`。

## 注意事项

- 该文件为 JSON，不支持注释。
- 任何更改会影响所有引用该配置的训练脚本。
