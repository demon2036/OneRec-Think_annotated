#!/usr/bin/env python3
"""
生成 SID-only 推荐预测数据（用于“给定历史 SID 预测下一个 SID”）。

输入：
- sequential_data_processed.txt
  每行：user_id item_id1 item_id2 ...
  默认视为时间顺序（末尾最新），脚本会用“尾部截断”构造 train/val/test。
- Beauty.pretrain.json
  item_id -> {sid, title, categories, ...}

输出（Parquet）：
- training_prediction_sid_data_train.parquet
- training_prediction_sid_data_val.parquet
- training_prediction_sid_data_test.parquet

每条样本的字段：
- user_id: 用户 ID
- description: "The user has purchased the following items: sid1; sid2; ..."
- groundtruth: 需要预测的“下一个 SID”

调用路径（项目内）：
- 手动/脚本执行：`python data/generate_sid_prediction_data.py`
  -> generate_sid_prediction_data(...)
     -> load_beauty_items(...)
     -> extract_sid_sequence(...)
     -> build_dataset_entry(...)
- 项目内未发现其他模块 import/调用 generate_sid_prediction_data（可视为脚本入口专用）
- load_beauty_items / extract_sid_sequence / build_dataset_entry 仅被 generate_sid_prediction_data 调用

下游数据消费（非函数调用，但决定训练/评测入口）：
- `train/scripts/run_training_rec.sh` 读取 train/val parquet
  -> 传给 `train/scripts/train_beauty_sid_rec.py`
- `test/eval_parallel_8gpu.sh` 使用 test parquet 做评测
- `test/test_model_hitrate.py` / `test/test_model_hitrate_cot.py` / `test/precompute_global_trie.py`
  也默认使用 test parquet 作为评测/预计算输入

构造逻辑（核心）：
1) 将 item_id 序列映射成 sid_sequence（缺失 sid 的 item 会被跳过）。
2) 对同一条序列生成三种切分：
   - train: tail_remove_count=2 -> 先去掉最后 2 个 item，再用最后 1 个当 groundtruth
   - val:   tail_remove_count=1 -> 去掉最后 1 个 item，再用最后 1 个当 groundtruth
   - test:  tail_remove_count=0 -> 不去尾，直接用最后 1 个当 groundtruth
3) description 使用 groundtruth 之前的所有 sid。

最小示例（伪输入）：
sid_sequence = [A, B, C, D]
train: candidate=[A, B] -> description="A;" groundtruth="B"
val:   candidate=[A, B, C] -> description="A; B;" groundtruth="C"
test:  candidate=[A, B, C, D] -> description="A; B; C;" groundtruth="D"

注意：
- 若 sid_sequence 长度不足（<= tail_remove_count + 1），则该 split 不产出样本。
- 只添加注释，不改变原行为。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_beauty_items(beauty_items_file: Path) -> dict:
    """
    读取商品元数据（item_id -> info）。

    调用关系：
    - 被谁调用：generate_sid_prediction_data(...)
    - 调用谁：json.load（标准库）
    - 关键作用：提供 item_id -> sid 的映射来源
    """
    print(f"Loading Beauty items file: {beauty_items_file}")
    with beauty_items_file.open("r", encoding="utf-8") as f:
        beauty_items = json.load(f)
    print(f"Beauty items count: {len(beauty_items)}")
    return beauty_items


def extract_sid_sequence(item_ids: list[str], user_id: str, beauty_items: dict) -> list[str]:
    """
    将 item_id 序列映射为 sid 序列。
    - 若 item_id 在 Beauty.pretrain.json 缺失或没有 sid，则跳过并打印 warning。

    调用关系：
    - 被谁调用：generate_sid_prediction_data(...)
    - 调用谁：不调用其他项目函数；仅访问 beauty_items 字典并打印 warning
    - 关键作用：把原始 item_id 序列转换为可用于推荐预测的 sid 序列
    """
    sid_sequence: list[str] = []
    for item_id in item_ids:
        item_info = beauty_items.get(item_id)
        if not item_info:
            print(f"Warning: item_id {item_id} for user {user_id} not found in Beauty items, skipping.")
            continue
        sid = item_info.get("sid")
        if not sid:
            print(f"Warning: item_id {item_id} for user {user_id} missing sid field, skipping.")
            continue
        sid_sequence.append(sid)
    return sid_sequence


def build_dataset_entry(
    user_id: str,
    sid_sequence: list[str],
    tail_remove_count: int,
) -> dict | None:
    """
    构造单条样本：
    - 先从尾部裁掉 tail_remove_count 个 item
    - 再用最后 1 个作为 groundtruth
    - description 使用 groundtruth 之前的 sid

    调用关系：
    - 被谁调用：generate_sid_prediction_data(...)
    - 调用谁：不调用其他项目函数
    - 关键作用：把一个 sid_sequence 切分成 (description, groundtruth)
    """
    if len(sid_sequence) <= tail_remove_count + 1:
        return None

    # candidate_sequence 是用于构造样本的“有效序列”
    candidate_sequence = (
        sid_sequence[: len(sid_sequence) - tail_remove_count]
        if tail_remove_count > 0
        else sid_sequence
    )

    if len(candidate_sequence) < 2:
        return None

    # groundtruth 是 candidate 的最后一个 sid
    groundtruth = candidate_sequence[-1]
    # description 只包含 groundtruth 之前的历史
    description_sids = candidate_sequence[:-1]

    if not description_sids:
        return None

    # 统一模板：sid1; sid2; ...;（末尾也带分号）
    description = "The user has purchased the following items: " + "; ".join(description_sids) + ";"
    return {
        "user_id": user_id,
        "description": description,
        "groundtruth": groundtruth,
    }


def generate_sid_prediction_data(
    sequential_file: Path,
    beauty_items_file: Path,
    output_train: Path,
    output_val: Path,
    output_test: Path,
) -> None:
    """
    主流程：读取序列 -> 构造 train/val/test -> 保存 parquet 并打印预览。

    调用关系：
    - 被谁调用：仅由本文件 `__main__` 入口调用（脚本式执行）
    - 调用谁：
      - load_beauty_items(...)（读商品元数据）
      - extract_sid_sequence(...)（item_id -> sid）
      - build_dataset_entry(...)（切分样本）
      - pandas.DataFrame / DataFrame.to_parquet（落盘）
    - 关键作用：生成 SID-only 推荐预测训练/验证/测试数据
    """
    beauty_items = load_beauty_items(beauty_items_file)

    print(f"Loading Sequential data file: {sequential_file}")
    with sequential_file.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"Sequential data lines: {len(lines)}")

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    test_rows: list[dict] = []

    # 逐行处理用户序列
    for idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        elements = line.split()
        if len(elements) <= 1:
            continue

        user_id = elements[0]
        item_ids = elements[1:]

        # item_id -> sid 序列（过滤缺失）
        sid_sequence = extract_sid_sequence(item_ids, user_id, beauty_items)
        if len(sid_sequence) == 0:
            continue

        # train: 去掉最后 2 个
        entry_train = build_dataset_entry(user_id, sid_sequence, tail_remove_count=2)
        if entry_train:
            train_rows.append(entry_train)

        # val: 去掉最后 1 个
        entry_val = build_dataset_entry(user_id, sid_sequence, tail_remove_count=1)
        if entry_val:
            val_rows.append(entry_val)

        # test: 完整序列
        entry_test = build_dataset_entry(user_id, sid_sequence, tail_remove_count=0)
        if entry_test:
            test_rows.append(entry_test)

        if (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1} lines...")

    print("Creating DataFrame...")
    df_train = pd.DataFrame(train_rows)
    df_val = pd.DataFrame(val_rows)
    df_test = pd.DataFrame(test_rows)

    # 统计条数并保存
    print(f"Training set entries: {len(df_train)}")
    print(f"Validation set entries: {len(df_val)}")
    print(f"Test set entries: {len(df_test)}")

    print(f"Saving training set to: {output_train}")
    df_train.to_parquet(output_train, engine="pyarrow", index=False)

    print(f"Saving validation set to: {output_val}")
    df_val.to_parquet(output_val, engine="pyarrow", index=False)

    print(f"Saving test set to: {output_test}")
    df_test.to_parquet(output_test, engine="pyarrow", index=False)

    def preview(df: pd.DataFrame, name: str) -> None:
        """
        控制台预览前 2 条样本，便于快速 sanity check。

        调用关系：
        - 被谁调用：generate_sid_prediction_data(...) 内部调用（仅一次/三次）
        - 调用谁：不调用其他项目函数，仅打印 DataFrame 内容
        - 关键作用：快速确认生成样本格式是否正确
        """
        print(f"\n{name} first 2 rows preview:")
        for _, row in df.head(2).iterrows():
            print(f"user_id {row['user_id']}")
            print(f"description: {row['description']}")
            print(f"groundtruth: {row['groundtruth']}")

    preview(df_train, "Training set")
    preview(df_val, "Validation set")
    preview(df_test, "Test set")


if __name__ == "__main__":
    # 默认输入/输出路径（在 data/ 目录下运行）
    sequential_file = Path("./sequential_data_processed.txt")
    beauty_items_file = Path("./Beauty.pretrain.json")
    output_train = Path("./training_prediction_sid_data_train.parquet")
    output_val = Path("./training_prediction_sid_data_val.parquet")
    output_test = Path("./training_prediction_sid_data_test.parquet")

    # 生成 SID 推荐预测数据
    generate_sid_prediction_data(
        sequential_file=sequential_file,
        beauty_items_file=beauty_items_file,
        output_train=output_train,
        output_val=output_val,
        output_test=output_test,
    )
