#!/usr/bin/env python3
"""
生成 RA（Reasoning Activation）训练数据：
在 SID 推荐基础上，额外保留 groundtruth 的 title / categories，
并且 description 中包含“sid + title + categories”的富文本描述。

输入：
- sequential_data_processed.txt
  每行：user_id item_id1 item_id2 ...
- Beauty.pretrain.json
  item_id -> {sid, title, categories, ...}

输出（Parquet）：
- training_RA_train.parquet
- training_RA_val.parquet
- training_RA_test.parquet

每条样本的字段：
- user_id: 用户 ID
- description: 由历史 item 描述拼接而成
- groundtruth: 目标 item 的 sid
- title: groundtruth 的 title（用于 RA 监督）
- categories: groundtruth 的 categories（用于 RA 监督）

构造逻辑与 SID-only 类似：
- train: 去掉最后 2 个，再用剩余最后 1 个当 groundtruth
- val: 去掉最后 1 个，再用剩余最后 1 个当 groundtruth
- test: 不截断，直接用最后 1 个当 groundtruth

最小示例（伪输入）：
item_sequence（已映射成 sid/title/categories）：
    [A, B, C, D]（每个元素包含 sid/title/categories）
train -> candidate=[A, B] -> description 来自 A -> groundtruth=B
val   -> candidate=[A, B, C] -> description 来自 A,B -> groundtruth=C
test  -> candidate=[A, B, C, D] -> description 来自 A,B,C -> groundtruth=D

注意：
- 若 item 缺失 sid，则该 item 会被跳过；title/categories 缺失会以空串填充。
- 函数名 generate_sid_prediction_data 为历史命名，实际产出 RA 数据。

调用路径（项目内）：
- 手动/脚本执行：`python data/generate_RA_data.py`
  -> generate_sid_prediction_data(...)
     -> load_beauty_items(...)
     -> extract_sid_sequence(...)
     -> build_dataset_entry(...)
- 项目内未发现其他模块 import/调用 generate_sid_prediction_data（可视为脚本入口专用）
- load_beauty_items / extract_sid_sequence / build_dataset_entry 仅被 generate_sid_prediction_data 调用

下游数据消费（非函数调用，但决定训练/评测入口）：
- `train/scripts/run_training_RA.sh` 默认使用 `../data/training_RA_train.parquet`
  -> 传给 `train/scripts/train_beauty_RA.py` 的 `--data_path`
- `train/scripts/train_beauty_RA.py` 内部默认读取 `../data/training_RA_train.parquet`，
  并将 `val_data_path` 设为 `../data/training_RA_val.parquet`
- `test/eval_parallel_8gpu_cot.sh` 使用 `../data/training_RA_test.parquet` 做评测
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
    - 关键作用：提供 item_id -> sid/title/categories 的映射来源
    """
    print(f"Loading Beauty items file: {beauty_items_file}")
    with beauty_items_file.open("r", encoding="utf-8") as f:
        beauty_items = json.load(f)
    print(f"Beauty items count: {len(beauty_items)}")
    return beauty_items


def extract_sid_sequence(item_ids: list[str], user_id: str, beauty_items: dict) -> list[dict]:
    """
    将 item_id 序列映射为 item_sequence（每个元素含 sid/title/categories）。
    - 缺失 sid 的 item 会被跳过
    - title/categories 允许为空字符串

    调用关系：
    - 被谁调用：generate_sid_prediction_data(...)
    - 调用谁：不调用其他项目函数；仅访问 beauty_items 字典并打印 warning
    - 关键作用：构造 RA 所需的“富字段历史序列”
    """
    item_sequence: list[dict] = []
    for item_id in item_ids:
        item_info = beauty_items.get(item_id)
        if not item_info:
            print(f"Warning: item_id {item_id} for user {user_id} not found in Beauty items, skipping.")
            continue
        sid = item_info.get("sid")
        if not sid:
            print(f"Warning: item_id {item_id} for user {user_id} missing sid field, skipping.")
            continue

        title = item_info.get("title", "")
        categories = item_info.get("categories", "")

        # 仅保留 RA 需要的字段
        item_sequence.append({
            "sid": sid,
            "title": title,
            "categories": categories
        })
    return item_sequence


def build_dataset_entry(
    user_id: str,
    item_sequence: list[dict],
    tail_remove_count: int,
) -> dict | None:
    """
    构造单条 RA 样本：
    - 先去尾 tail_remove_count 个 item
    - 用剩余最后 1 个当 groundtruth
    - description 拼接 groundtruth 之前的所有 item（含 sid/title/categories）

    调用关系：
    - 被谁调用：generate_sid_prediction_data(...)
    - 调用谁：不调用其他项目函数
    - 关键作用：把一个 item_sequence 切分成 RA 监督所需的字段
    """
    if len(item_sequence) <= tail_remove_count + 1:
        return None

    # candidate_sequence 是用于构造样本的“有效序列”
    candidate_sequence = (
        item_sequence[: len(item_sequence) - tail_remove_count]
        if tail_remove_count > 0
        else item_sequence
    )

    if len(candidate_sequence) < 2:
        return None

    # groundtruth 是 candidate 的最后一个 item
    groundtruth_item = candidate_sequence[-1]
    # description 仅使用 groundtruth 之前的历史
    description_items = candidate_sequence[:-1]

    if not description_items:
        return None

    item_descriptions = []
    for item in description_items:
        sid = item["sid"]
        title = item["title"]
        categories = item["categories"]

        # 与对齐数据一致的模板，但此处用于 RA 的“富文本历史描述”
        item_desc = f'{sid}, its title is "{title}", its categories are "{categories}"'
        item_descriptions.append(item_desc)

    # 拼接成统一模板
    description = "The user has purchased the following items: " + "; ".join(item_descriptions) + ";"

    return {
        "user_id": user_id,
        "description": description,
        "groundtruth": groundtruth_item["sid"],
        "title": groundtruth_item["title"],
        "categories": groundtruth_item["categories"],
    }


def generate_sid_prediction_data(
    sequential_file: Path,
    beauty_items_file: Path,
    output_train: Path,
    output_val: Path,
    output_test: Path,
) -> None:
    """
    主流程：读取序列 -> 生成 RA train/val/test -> 保存 parquet -> 打印预览。

    调用关系：
    - 被谁调用：仅由本文件 `__main__` 入口调用（脚本式执行）
    - 调用谁：
      - load_beauty_items(...)（读商品元数据）
      - extract_sid_sequence(...)（item_id -> {sid,title,categories}）
      - build_dataset_entry(...)（切分样本）
      - pandas.DataFrame / DataFrame.to_parquet（落盘）
    - 关键作用：生成 RA 训练/验证/测试数据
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

        # item_id -> {sid,title,categories} 序列
        item_sequence = extract_sid_sequence(item_ids, user_id, beauty_items)
        if len(item_sequence) == 0:
            continue

        # train: 去掉最后 2 个
        entry_train = build_dataset_entry(user_id, item_sequence, tail_remove_count=2)
        if entry_train:
            train_rows.append(entry_train)

        # val: 去掉最后 1 个
        entry_val = build_dataset_entry(user_id, item_sequence, tail_remove_count=1)
        if entry_val:
            val_rows.append(entry_val)

        # test: 完整序列
        entry_test = build_dataset_entry(user_id, item_sequence, tail_remove_count=0)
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
        - 关键作用：快速确认 RA 样本字段是否齐全
        """
        print(f"\n{name} first 2 rows preview:")
        for _, row in df.head(2).iterrows():
            print(f"user_id {row['user_id']}")
            print(f"description: {row['description']}")
            print(f"groundtruth: {row['groundtruth']}")
            print(f"title: {row['title']}")
            print(f"categories: {row['categories']}")

    preview(df_train, "Training set")
    preview(df_val, "Validation set")
    preview(df_test, "Test set")


if __name__ == "__main__":
    # 默认输入/输出路径（在 data/ 目录下运行）
    sequential_file = Path("./sequential_data_processed.txt")
    beauty_items_file = Path("./Beauty.pretrain.json")
    output_train = Path("./training_RA_train.parquet")
    output_val = Path("./training_RA_val.parquet")
    output_test = Path("./training_RA_test.parquet")

    # 生成 RA 数据（函数名沿用历史命名）
    generate_sid_prediction_data(
        sequential_file=sequential_file,
        beauty_items_file=beauty_items_file,
        output_train=output_train,
        output_val=output_val,
        output_test=output_test,
    )
