#!/usr/bin/env bash

# ==============================================================================
# eval_parallel_8gpu.sh
# ==============================================================================
# 用途
# ----
# 在单机 8-GPU 上并行运行“非 CoT”评测（`test/test_model_hitrate.py`），并把每张卡的日志
# 写入独立文件，最后再汇总出一个 summary。
#
# 核心思路（记忆版）
# ----------------
# 1) 先准备一个 exact trie（`precompute_global_trie.py`）用于 SID 受限生成；
# 2) 把测试集按样本索引切成 8 段：每段一个 GPU 负责；
# 3) 8 个 python 进程同时跑，各自写 `gpu_{id}.log`；
# 4) 解析 8 个日志文件，计算“每卡指标平均值”，写到 summary。
#
# 使用方式
# --------
#   ./eval_parallel_8gpu.sh [EXTRA_ARGS]
#
# 强烈建议的运行目录
# ----------------
# 本脚本里调用了 `python3 precompute_global_trie.py` / `python3 test_model_hitrate.py`
# 这两个都是相对路径，因此建议先：
#
#   cd test
#   bash eval_parallel_8gpu.sh
#
# EXTRA_ARGS 会原样透传给 `python3 test_model_hitrate.py`，用于覆盖默认参数，例如：
#   ./eval_parallel_8gpu.sh --num_beams 5 --max_new_tokens 8
#
# 依赖/环境
# --------
# - 需要能 `python3` 运行 transformers/torch 相关依赖（建议 conda/venv）
# - 需要 8 张 GPU（脚本会循环 gpu_id=0..7）
# - 需要测试集 parquet 文件存在（见 TEST_PARQUET）
#
# 输出
# ----
# - 每卡日志：${LOG_DIR}/gpu_{0..7}.log
# - 汇总日志：${LOG_DIR}/summary_results.log
#
# 常见坑点（务必读）
# ----------------
# - TOTAL_SAMPLES 需要与你的 parquet 实际样本数匹配，否则切分会错位。
# - 这里的 summary 是“按 GPU 做平均”（unweighted mean），假设每卡样本数一致。
#   如果 TOTAL_SAMPLES 不能被 8 整除，会丢掉余数样本，且平均值也不再严格等价于全量评测。
#   （脚本不改行为，仅在注释里提示这个事实）
# - GLOBAL_TRIE_FILE 固定写在当前目录（test/）下，若更换模型/tokenizer 请重新生成。
# ==============================================================================

echo "🚀 Starting 8-GPU Parallel Evaluation..."

# ====== 路径配置（最常改的地方）======
# 合并模型目录（base+stage1+stage2 合并后的 checkpoint）
MERGED_MODEL_PATH="../train/results/beauty_sid_rec/checkpoint-8388"
# 可选：在 merged 模型之上再叠加一个 LoRA（为空字符串表示不加载）
ADDITIONAL_LORA_PATH=""
# 测试集 parquet（至少包含 description / groundtruth 两列）
TEST_PARQUET="../data/training_prediction_sid_data_test.parquet"
# 全局 exact trie 文件：用于 SID constrained decoding（不存在就自动生成）
GLOBAL_TRIE_FILE="./exact_trie.pkl"

# 注意：下面 mkdir -p logs 只是“老习惯”，真正的 LOG_DIR 用的是 logs_1010/...
mkdir -p logs
TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs_1010/parallel_eval_${TS}"
mkdir -p "$LOG_DIR"

echo "📝 Log directory: $LOG_DIR"
echo "⏰ Started at: $(date)"

# ====== 并行切分配置（必须与数据匹配）======
# 总样本数（用于计算每卡 offset/num）
# - 推荐做法：用 python/pandas 读取 parquet 的 len(df) 后填到这里
# - 当前默认值是项目作者当时的 test set 大小
TOTAL_SAMPLES=22363
# 每卡负责多少样本（整数除法；如果不能整除，会“舍弃余数”）
SAMPLES_PER_GPU=$((TOTAL_SAMPLES / 8))

# ====== 生成与评测参数（根据显存/速度调）======
# 注意：这些参数会同时影响推理速度与指标：
# - NUM_BEAMS 越大：候选更丰富，但显存/耗时更高
# - MAX_TOKENS 越大：允许生成更长 SID（一般 SID 很短，不需要太大）
BATCH_SIZE=4
NUM_BEAMS=10
MAX_TOKENS=6
# 非 CoT 脚本里 Think 实际被跳过；这里保留参数只是为了接口一致
THINK_TOKENS=0

echo "📋 Precomputing exact trie tree..."
if [ ! -f "$GLOBAL_TRIE_FILE" ]; then
    # 第一次运行时需要构建 trie（会扫描 parquet 里的 SID 并用 tokenizer 编码）
    python3 precompute_global_trie.py \
        --test_parquet_file "$TEST_PARQUET" \
        --model_path "$MERGED_MODEL_PATH" \
        --output_file "$GLOBAL_TRIE_FILE"
    echo "✅ Exact trie precomputed: $GLOBAL_TRIE_FILE"
else
    echo "✅ Exact trie already exists: $GLOBAL_TRIE_FILE"
fi

echo "📊 8-GPU Parallel Configuration:"
echo "  Merged model: $MERGED_MODEL_PATH"
echo "  Additional LoRA: $ADDITIONAL_LORA_PATH"
echo "  Exact trie: $GLOBAL_TRIE_FILE"
echo "  Total samples: $TOTAL_SAMPLES"
echo "  Samples per GPU: $SAMPLES_PER_GPU"
echo "  Batch size per GPU: $BATCH_SIZE"
echo "  Beam search: $NUM_BEAMS"
echo "  Max tokens: $MAX_TOKENS"
echo "  Think tokens: $THINK_TOKENS"
echo "  Print generations: ENABLED"

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

pids=()
for gpu_id in {0..7}; do
    # offset 表示：该 GPU 从第 offset 条样本开始评测
    offset=$((gpu_id * SAMPLES_PER_GPU))
    log_file="${LOG_DIR}/gpu_${gpu_id}.log"
    
    echo "🔄 Starting GPU $gpu_id: samples $offset-$((offset + SAMPLES_PER_GPU - 1))"

    # CUDA_VISIBLE_DEVICES=$gpu_id：
    # - 每个进程只“看到”一张卡，避免多个进程抢同一张卡
    #
    # nohup + 重定向：
    # - 让脚本在 terminal 断开后仍继续运行
    # - stdout/stderr 都写到同一个 log_file（并且 python 内部 logger 也写同一个文件）
    #
    # 注意：这里同时传了 --log_file "$log_file" 以及 shell 重定向 > "$log_file"
    # 两者会混在一起，但通常问题不大；如果你想分离 logger 与 stdout，可以自行改。
    CUDA_VISIBLE_DEVICES=$gpu_id nohup python3 -u test_model_hitrate.py \
        --merged_model_path "${MERGED_MODEL_PATH}" \
        --additional_lora_path "${ADDITIONAL_LORA_PATH}" \
        --test_parquet_file "${TEST_PARQUET}" \
        --global_trie_file "${GLOBAL_TRIE_FILE}" \
        --test_batch_size ${BATCH_SIZE} \
        --num_beams ${NUM_BEAMS} \
        --metrics "hit@1,hit@5,hit@10,ndcg@5,ndcg@10" \
        --max_new_tokens ${MAX_TOKENS} \
        --temperature 0.6 \
        --top_p 1 \
        --think_max_tokens ${THINK_TOKENS} \
        --print_generations \
        --sample_num ${SAMPLES_PER_GPU} \
        --sample_offset ${offset} \
        --gpu_id ${gpu_id} \
        --log_file "$log_file" \
        "$@" > "$log_file" 2>&1 &

    pids+=($!)
    sleep 2
done

echo ""
echo "🔄 All 8 processes started:"
for i in {0..7}; do
    echo "  GPU $i: PID ${pids[$i]} -> ${LOG_DIR}/gpu_${i}.log"
done

echo ""
echo "📋 Monitor commands:"
echo "  # View GPU status"
echo "  nvidia-smi"
echo "  # View specific GPU output (recommended)"
echo "  tail -f ${LOG_DIR}/gpu_0.log"
echo "  # View all GPU outputs"
echo "  tail -f ${LOG_DIR}/gpu_*.log"
echo "  # View process status"
echo "  ps aux | grep test_two_stage_model"

echo ""
echo "⏳ Waiting for all processes to complete..."
wait "${pids[@]}"

# Merge results and save to summary log
# 这里用一个内嵌 python 小脚本做日志解析与汇总：
# - 从每个 gpu_{id}.log 里找 “🎯 Final Hit Rate Results:” 段落
# - 把 hit@K / ndcg@K 抽出来
# - 计算每卡指标的平均值（unweighted mean）
python3 -c "
import re
import os
from glob import glob

log_dir = '${LOG_DIR}'
metrics = ['hit@1', 'hit@5', 'hit@10', 'ndcg@5', 'ndcg@10']
total_metrics = {m: 0.0 for m in metrics}
total_samples = 0

summary_log = f'{log_dir}/summary_results.log'
with open(summary_log, 'w', encoding='utf-8') as f:
    f.write('🔍 8-GPU Parallel Evaluation Summary\\n')
    f.write('=' * 60 + '\\n')
    f.write(f'Timestamp: $(date)\\n')
    f.write(f'Log directory: {log_dir}\\n\\n')

    found_gpus = 0
    for gpu_id in range(8):
        log_file = f'{log_dir}/gpu_{gpu_id}.log'
        if os.path.exists(log_file):
            with open(log_file, 'r', encoding='utf-8', errors='ignore') as gpu_f:
                content = gpu_f.read()

            final_results = re.search(r'🎯 Final Hit Rate Results:.*?={60}(.*?)={60}', content, re.DOTALL)
            if final_results:
                results_text = final_results.group(1)
                gpu_metrics = {}
                for metric in metrics:
                    match = re.search(rf'{metric}:\\s+([\\d\\.]+)', results_text)
                    if match:
                        value = float(match.group(1))
                        total_metrics[metric] += value
                        gpu_metrics[metric] = value

                sample_match = re.search(r'Total samples: (\\d+)', content)
                if sample_match:
                    samples = int(sample_match.group(1))
                    total_samples += samples
                    found_gpus += 1
                    f.write(f'✅ GPU {gpu_id}: {samples} samples\\n')
                    for metric, value in gpu_metrics.items():
                        f.write(f'    {metric}: {value:.4f}\\n')
            else:
                f.write(f'❌ GPU {gpu_id}: No results found\\n')
        else:
            f.write(f'❌ GPU {gpu_id}: Log file not found\\n')

    f.write('\\n')
    if found_gpus > 0:
        avg_metrics = {m: total_metrics[m] / found_gpus for m in metrics}

        f.write('🎯 FINAL AVERAGED RESULTS:\\n')
        f.write('=' * 60 + '\\n')
        for metric, value in avg_metrics.items():
            f.write(f'{metric:>10}: {value:.4f}\\n')
        f.write('=' * 60 + '\\n')
        f.write(f'Total samples: {total_samples}\\n')
        f.write(f'Completed GPUs: {found_gpus}/8\\n')
        f.write('✅ Evaluation completed successfully!\\n')

    else:
        f.write('❌ No valid results found!\\n')

print(f'Summary saved to: {summary_log}')
" >> "${LOG_DIR}/summary_results.log"
