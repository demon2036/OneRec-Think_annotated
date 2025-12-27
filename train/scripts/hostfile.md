# hostfile 说明（DeepSpeed 多机/多卡资源配置）

文件路径：`train/scripts/hostfile`

用途：
- 为 deepspeed 提供集群资源列表（机器 IP + GPU slots）。
- 被以下脚本引用：
  - `train/run_training_stage1.sh`
  - `train/scripts/run_training_rec.sh`
  - `train/scripts/run_training_RA.sh`

当前内容示例：
```
10.48.54.155 slots=8
```
含义：
- `10.48.54.155`：单机 IP
- `slots=8`：该机器可用 GPU 数量为 8

## 格式说明
每行一台机器，基本格式：
```
<HOST_OR_IP> slots=<GPU_COUNT>
```
示例（两台机器）：
```
10.0.0.1 slots=8
10.0.0.2 slots=8
```

## 单机/单卡简化运行建议
- 单机 1 卡：
  - hostfile 仍可保留 `slots=1`，或在启动脚本里把 `--num_gpus` 改为 1。
- 单机多卡：
  - hostfile 只需一行，slots 设置为 GPU 数量。

## 注意事项
- hostfile 是纯文本文件，行尾不要有多余空格。
- IP/主机名必须可被各节点互相访问（多机训练时）。
