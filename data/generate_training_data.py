#!/usr/bin/env python3
"""
生成对齐训练用的文本描述数据（仅含 user_id 与 description）。

输入：
- sequential_data_processed.txt
  每行：user_id item_id1 item_id2 ...（以空格分隔）
  脚本默认把“末尾”视为最近一次交互。
- Beauty.pretrain.json
  一个 dict：item_id -> {sid, title, categories, ...}

输出（Parquet）：
- training_align_data_train.parquet：去掉最后 2 个商品后的序列描述
- training_align_data_val.parquet：去掉最后 1 个商品后的序列描述
- training_align_data_test.parquet：完整序列描述

每条样本的字段：
- user_id: 原始用户 ID（字符串）
- description: 统一模板英文描述
  "The user has purchased the following items: {sid,title,categories}; ...;"

调用路径（项目内）：
- 手动/脚本执行：`python data/generate_training_data.py`
  -> generate_training_data(...)
     -> build_description(...)  # 内部函数
- 项目内未发现其他模块 import/调用 generate_training_data（可视为脚本入口专用）
- build_description 仅在 generate_training_data 内部被调用

下游数据消费（非函数调用，但决定训练入口）：
- `train/run_training_stage1.sh` 读取：
  - `../data/training_align_data_train.parquet`
  - `../data/training_align_data_val.parquet`
  并传给 `train/scripts/train_beauty_align.py` 的参数

最小示例（伪输入）：
sequential_data_processed.txt 某行：
    42 100 101 102
Beauty.pretrain.json（简化）：
    "100": {"sid": "<|sid_begin|><s_a_1><|sid_end|>", "title": "A", "categories": "C1"}
    "101": {"sid": "<|sid_begin|><s_a_2><|sid_end|>", "title": "B", "categories": "C2"}
    "102": {"sid": "<|sid_begin|><s_a_3><|sid_end|>", "title": "C", "categories": "C3"}

生成结果：
train（去掉最后2个）仅包含 100 -> description里只写 100
val（去掉最后1个）包含 100,101 -> description里写 100,101
test（完整）包含 100,101,102 -> description里写 100,101,102

注意：
- 若某 item_id 在 Beauty.pretrain.json 中缺失，或缺少 sid/title/categories，
  会被跳过；如果整段序列都被跳过，则该用户行不会进入数据集。
- 只添加注释，不改变原行为。
"""

import json
import pandas as pd

def generate_training_data(sequential_file, beauty_items_file, output_train_file, output_val_file, output_test_file):
    """
    根据用户序列生成对齐训练数据（train/val/test 三份）。

    参数：
    - sequential_file: 序列文件路径（txt）
    - beauty_items_file: 商品元数据（json）
    - output_train_file/output_val_file/output_test_file: 输出 parquet 路径

    调用关系：
    - 被谁调用：仅由本文件 `__main__` 入口调用（脚本式执行）
    - 调用谁：
      - 内部函数 build_description(...)（拼接描述）
      - pandas.DataFrame / DataFrame.to_parquet（落盘）
    - 关键作用：把“item_id 序列”转成可训练的自然语言描述数据
    """
    try:
        # 读取商品元数据（dict: item_id -> info）
        with open(beauty_items_file, 'r', encoding='utf-8') as f:
            beauty_items = json.load(f)

        # 读取用户序列（每行一个用户）
        with open(sequential_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # 三个数据拆分：train / val / test
        training_data_train = []
        training_data_val = []
        training_data_test = []
        # 统计缺失 item 或缺失字段的数量（仅用于 debug，未写入文件）
        missing_items_count = 0

        def build_description(item_ids, user_id):
            """
            将 item_id 序列转换成自然语言描述片段列表。

            规则：
            - 从 beauty_items 中取出 sid/title/categories
            - 如果任一字段缺失，则该 item 计入 missing 并跳过

            返回：
            - item_descriptions: list[str]，每个元素是一条 item 描述
            - local_missing_count: 本次序列中被跳过的 item 数量

            调用关系：
            - 被谁调用：仅被 generate_training_data(...) 调用（内部函数）
            - 调用谁：不调用其他项目函数；仅访问 beauty_items 字典
            - 关键作用：把 item_id 映射为可拼接的“sid + title + categories”描述片段
            """
            item_descriptions = []
            local_missing_count = 0

            for item_id in item_ids:
                # 根据 item_id 找到商品元信息
                item_info = beauty_items.get(item_id)
                if not item_info:
                    local_missing_count += 1
                    continue

                # 取出 sid/title/categories（关键字段）
                sid = item_info.get('sid', '')
                title = item_info.get('title', '')
                categories = item_info.get('categories', '')

                if sid and title and categories:
                    # 固定模板：sid + title + categories
                    item_desc = f'{sid}, its title is "{title}", its categories are "{categories}"'
                    item_descriptions.append(item_desc)
                else:
                    local_missing_count += 1

            return item_descriptions, local_missing_count

        # 逐行处理用户序列
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue

            elements = line.split()
            if len(elements) <= 1:
                continue

            # elements[0] 为用户 ID，后面是 item_id 序列
            user_id = elements[0]
            item_ids = elements[1:]

            # test：完整序列（不截断）
            full_item_descriptions, missing_count_full = build_description(item_ids, user_id)
            missing_items_count += missing_count_full

            if full_item_descriptions:
                test_description = "The user has purchased the following items: " + "; ".join(full_item_descriptions) + ";"
                training_data_test.append({
                    'user_id': user_id,
                    'description': test_description
                })

            # val：去掉最后 1 个 item
            if len(item_ids) > 1:
                val_item_ids = item_ids[:-1]
                val_item_descriptions, missing_count_val = build_description(val_item_ids, user_id)
                missing_items_count += missing_count_val

                if val_item_descriptions:
                    val_description = "The user has purchased the following items: " + "; ".join(val_item_descriptions) + ";"
                    training_data_val.append({
                        'user_id': user_id,
                        'description': val_description
                    })

            # train：去掉最后 2 个 item
            if len(item_ids) > 2:
                train_item_ids = item_ids[:-2]
                train_item_descriptions, missing_count_train = build_description(train_item_ids, user_id)
                missing_items_count += missing_count_train

                if train_item_descriptions:
                    train_description = "The user has purchased the following items: " + "; ".join(train_item_descriptions) + ";"
                    training_data_train.append({
                        'user_id': user_id,
                        'description': train_description
                    })

        # 写出 parquet（只包含 user_id 和 description 两列）
        df_train = pd.DataFrame(training_data_train)
        df_val = pd.DataFrame(training_data_val)
        df_test = pd.DataFrame(training_data_test)

        df_train.to_parquet(output_train_file, engine='pyarrow', index=False)
        df_val.to_parquet(output_val_file, engine='pyarrow', index=False)
        df_test.to_parquet(output_test_file, engine='pyarrow', index=False)

    except Exception as e:
        print(f"Failed to generate training data: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 默认输入/输出路径（与 data/ 目录同级运行时可直接使用）
    sequential_file = "./sequential_data_processed.txt"
    beauty_items_file = "./Beauty.pretrain.json"
    output_train_file = "./training_align_data_train.parquet"
    output_val_file = "./training_align_data_val.parquet"
    output_test_file = "./training_align_data_test.parquet"

    # 生成三份对齐训练数据
    generate_training_data(
        sequential_file,
        beauty_items_file,
        output_train_file,
        output_val_file,
        output_test_file
    )
