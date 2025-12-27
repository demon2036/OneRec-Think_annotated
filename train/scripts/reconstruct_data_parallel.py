#!/usr/bin/env python3
"""
并行重建数据：先切分数据集，再多 GPU 并行评估并合并结果。

该脚本将 parquet 切成 N 份，每张 GPU 分别调用
train/scripts/eval_and_reconstruct_data.py 进行重建，
最后合并为单一 reconstructed_data.parquet。

项目调用路径（脚本级）：
  - 被调用：train/scripts/run_training_RA.sh（每轮训练后，最后一轮除外）
  - 调用：train/scripts/eval_and_reconstruct_data.py（子进程）

关键输入/输出：
  - 输入：model_path, data_path, config_name, epoch, num_gpus, bs_per_gpu
  - 输出：./results/<config_name>/epoch_<epoch>/reconstructed_data.parquet
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path
import pandas as pd
import math
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

def run_single_gpu(args_tuple):
    """
    在单张 GPU 上执行 eval_and_reconstruct_data.py（处理一个分片）。

    路径：
        train/scripts/reconstruct_data_parallel.py: run_single_gpu

    关键作用：
        设置 CUDA_VISIBLE_DEVICES，并调用子进程处理一个数据分片。

    调用关系（项目内）：
        - 被调用：main() 中的 ProcessPoolExecutor 并行调用
        - 调用：subprocess.run -> eval_and_reconstruct_data.py
    """
    gpu_id, model_path, shard_path, config_name, epoch, bs_per_gpu, output_file, log_file = args_tuple

    # 为该子进程设置环境变量
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['TOKENIZERS_PARALLELISM'] = 'false'

    # 每个 shard 由 eval_and_reconstruct_data.py 进行评估与重建
    cmd = [
        'python3', '-u', './scripts/eval_and_reconstruct_data.py',
        '--model_name_or_path', model_path,
        '--data_path', shard_path,
        '--config_name', f"{config_name}_shard{gpu_id}",
        '--epoch', str(epoch),
        '--matchine', '1',
        '--gpus', '1',
        '--bs_per_gpu', str(bs_per_gpu),
        '--tensor_parallel_size', '1',
    ]

    print(f"[GPU {gpu_id}] Starting with shard: {shard_path}")

    try:
        # 将 stdout/stderr 写入每个 GPU 的日志文件
        with open(log_file, 'w') as log_f:
            result = subprocess.run(
                cmd,
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                check=True
            )
        print(f"[GPU {gpu_id}] Completed successfully")
        return gpu_id, True, None, output_file
    except subprocess.CalledProcessError as e:
        error_msg = f"Exit code {e.returncode}"
        print(f"[GPU {gpu_id}] Failed: {error_msg}")
        return gpu_id, False, error_msg, None
    except Exception as e:
        error_msg = str(e)
        print(f"[GPU {gpu_id}] Exception: {error_msg}")
        return gpu_id, False, error_msg, None

def main():
    """
    主流程：切分 -> 并行评估 -> 合并 -> 清理。

    路径：
        train/scripts/reconstruct_data_parallel.py: main

    调用关系（项目内）：
        - 被调用：__main__ 或 run_training_RA.sh
        - 调用：run_single_gpu(), pandas.read_parquet, DataFrame.to_parquet
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('model_path', type=str, help='Path to trained model')
    parser.add_argument('data_path', type=str, help='Path to original training data')
    parser.add_argument('config_name', type=str, help='Config name')
    parser.add_argument('epoch', type=int, help='Current epoch number')
    parser.add_argument('num_gpus', type=int, help='Number of GPUs to use')
    parser.add_argument('bs_per_gpu', type=int, help='Batch size per GPU')
    args = parser.parse_args()

    print(f"=" * 60)
    print(f"Parallel Data Reconstruction")
    print(f"=" * 60)
    print(f"Model: {args.model_path}")
    print(f"Data: {args.data_path}")
    print(f"GPUs: {args.num_gpus}")
    print(f"=" * 60)

    # 读取并切分数据集
    print(f"\nLoading dataset from: {args.data_path}")
    df = pd.read_parquet(args.data_path)
    total_samples = len(df)
    print(f"Total samples: {total_samples}")

    # 向上取整，确保覆盖全部样本
    samples_per_gpu = math.ceil(total_samples / args.num_gpus)
    print(f"Samples per GPU: {samples_per_gpu}")

    # 创建临时分片目录（按 epoch 分层）
    temp_dir = Path(f"./results/{args.config_name}/epoch_{args.epoch}/temp_shards")
    temp_dir.mkdir(parents=True, exist_ok=True)

    # 生成数据分片
    print(f"\nCreating {args.num_gpus} data shards...")
    shard_paths = []
    for i in range(args.num_gpus):
        start_idx = i * samples_per_gpu
        end_idx = min((i + 1) * samples_per_gpu, total_samples)

        shard_df = df.iloc[start_idx:end_idx].reset_index(drop=True)
        shard_path = temp_dir / f"input_shard_{i}.parquet"
        shard_df.to_parquet(shard_path, index=False)
        shard_paths.append(str(shard_path))

        print(f"  Shard {i}: rows {start_idx}-{end_idx} ({len(shard_df)} samples) -> {shard_path.name}")

    # 为每个 GPU 准备任务
    tasks = []
    for i in range(args.num_gpus):
        output_file = f"./results/{args.config_name}_shard{i}/epoch_{args.epoch}/reconstructed_data.parquet"
        log_file = str(temp_dir / f"log_gpu_{i}.txt")

        tasks.append((
            i,  # GPU 编号
            args.model_path,
            shard_paths[i],
            args.config_name,
            args.epoch,
            args.bs_per_gpu,
            output_file,
            log_file
        ))

    # 并行启动任务
    print(f"\nLaunching {args.num_gpus} parallel GPU processes...")
    print(f"This may take several minutes depending on dataset size...\n")

    failed_gpus = []
    output_files = []

    with ProcessPoolExecutor(max_workers=args.num_gpus) as executor:
        futures = {executor.submit(run_single_gpu, task): task[0] for task in tasks}

        for future in as_completed(futures):
            gpu_id = futures[future]
            try:
                gpu_id, success, error, output_file = future.result()
                if success:
                    output_files.append((gpu_id, output_file))
                else:
                    failed_gpus.append(gpu_id)
                    print(f"[GPU {gpu_id}] Check log: {temp_dir}/log_gpu_{gpu_id}.txt")
            except Exception as e:
                print(f"[GPU {gpu_id}] Unexpected error: {e}")
                failed_gpus.append(gpu_id)

    # 检查执行结果
    if failed_gpus:
        print(f"\n❌ Failed GPUs: {failed_gpus}")
        print(f"Check logs in {temp_dir}/")
        sys.exit(1)

    print(f"\n✅ All {args.num_gpus} processes completed successfully!")
    print("\nMerging reconstructed shard files...")

    # 收集所有重建结果
    output_files.sort(key=lambda x: x[0])  # 按 GPU 编号排序
    all_data = []

    for gpu_id, output_file in output_files:
        output_path = Path(output_file)
        if output_path.exists():
            shard_df = pd.read_parquet(output_path)
            all_data.append(shard_df)
            print(f"  GPU {gpu_id}: {len(shard_df)} rows from {output_path}")
        else:
            print(f"  ⚠️  GPU {gpu_id}: Output file not found: {output_path}")

    if not all_data:
        print("❌ No output files found!")
        sys.exit(1)

    # 合并全部分片
    merged_df = pd.concat(all_data, ignore_index=True)
    print(f"\nTotal merged rows: {len(merged_df)}")

    # 保存最终合并后的重建数据
    final_output_path = f"./results/{args.config_name}/epoch_{args.epoch}/reconstructed_data.parquet"
    os.makedirs(os.path.dirname(final_output_path), exist_ok=True)
    merged_df.to_parquet(final_output_path, index=False)
    print(f"✅ Saved merged data to: {final_output_path}")

    # 清理临时文件
    print("\nCleaning up temporary files...")
    shutil.rmtree(temp_dir)

    # 删除各分片输出目录
    for gpu_id in range(args.num_gpus):
        shard_dir = Path(f"./results/{args.config_name}_shard{gpu_id}")
        if shard_dir.exists():
            shutil.rmtree(shard_dir)

    print("✅ Parallel reconstruction complete!")

if __name__ == "__main__":
    main()
