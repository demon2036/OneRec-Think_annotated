#!/usr/bin/env python3

"""
precompute_global_trie.py
========================

用途
----
为并行评测（`test/test_model_hitrate.py` / `test/test_model_hitrate_cot.py`）预先构建一个
“全局 SID 精确 Trie（exact trie）”，并保存为 pickle 文件（默认 `./global_trie.pkl`）。

为什么需要 Trie？
---------------
本项目的推荐结果不是自然语言，而是一个**严格格式**的 SID token 串，例如：

    <|sid_begin|><s_a_12><s_b_34><s_c_56><s_d_78><|sid_end|>

评测时我们希望模型生成的输出被**强约束**在“合法 SID 集合”里，避免：
- 输出不完整/格式错误的 SID；
- 输出测试集之外的 SID（评测不公平，且容易导致指标无意义）；
- beam search 产生大量无效候选，浪费显存/算力。

因此，我们用 `prefix_allowed_tokens_fn`（Transformers 的受限生成接口）在解码每一步时
告诉模型“下一步允许生成哪些 token”。这个允许集合来自一个 Trie：

    exact_trie[pos][token_id] -> {next_token_id_1, next_token_id_2, ...}

其中 `pos` 表示“SID token 序列中的位置（从 0 开始）”，`token_id` 表示当前位置生成的 token，
value 是下一位置允许的 token 集合。

输入/输出
---------
输入：
- `--test_parquet_file`：评测用 parquet，至少包含两列：
  - `description`：提示词/上下文（文本里可能包含历史 SID 列表）
  - `groundtruth`：真实下一物品的 SID（或包含 SID 的字符串）
- `--model_path`：用来加载 tokenizer 的模型目录（必须与评测时 tokenizer 一致）

输出：
- `--output_file`：pickle 文件，内容是一个 dict（见 `trie_data`）

常见用法
--------
1) 先生成 trie：

    python3 test/precompute_global_trie.py \\
      --test_parquet_file ../data/training_prediction_sid_data_test.parquet \\
      --model_path ../train/results/beauty_sid_rec/checkpoint-8388 \\
      --output_file test/exact_trie.pkl

2) 再在评测脚本里传入：

    python3 test/test_model_hitrate.py --global_trie_file test/exact_trie.pkl ...

注意事项（非常重要）
-------------------
- Trie 必须与评测时 tokenizer **完全一致**（同一个 vocab / merges），否则 token 序列会对不上，
  轻则约束失效，重则导致生成被“锁死”只剩 EOS。
- 这里的 trie_type 固定为 `'exact'`：仅允许生成出现在测试集（description + groundtruth）里
  抽取到的 SID。
"""

import pandas as pd
import pickle
import argparse
import os
import re
from transformers import AutoTokenizer


def extract_all_sids_from_text(text):
    """
    从一段文本中提取**所有**符合 SID 格式的子串。

    为什么可能有多个？
    - `description` 里通常包含用户历史购买序列，会出现多个 SID。

    返回：
    - List[str]：每个元素都是形如
      `<|sid_begin|><s_a_...><s_b_...><s_c_...><s_d_...><|sid_end|>` 的完整 SID 串。

    所在位置
    --------
    - 路径：`test/precompute_global_trie.py`
    - 函数：`extract_all_sids_from_text(text)`

    被谁调用（项目内）
    ----------------
    - `test/precompute_global_trie.py:build_global_trie(...)`（从 parquet 的 description 中抽取历史 SID）

    调用了谁
    --------
    - Python：`re.findall(...)`
    """
    sid_pattern = r'<\|sid_begin\|><s_a_\d+><s_b_\d+><s_c_\d+><s_d_\d+><\|sid_end\|>'
    matches = re.findall(sid_pattern, text)
    return matches


def extract_sid_from_text(text):
    """
    从一段文本中提取**第一个** SID（若存在），否则回退返回原文本的 strip。

    典型场景：
    - `groundtruth` 字段通常是一个 SID 串；但也可能是“带包装”的文本（例如包含提示词/换行），
      因此用正则抽取更鲁棒。

    所在位置
    --------
    - 路径：`test/precompute_global_trie.py`
    - 函数：`extract_sid_from_text(text)`

    被谁调用（项目内）
    ----------------
    - `test/precompute_global_trie.py:build_global_trie(...)`（从 parquet 的 groundtruth 抽取目标 SID）

    调用了谁
    --------
    - Python：`re.search(...)`
    """
    sid_pattern = r'<\|sid_begin\|><s_a_\d+><s_b_\d+><s_c_\d+><s_d_\d+><\|sid_end\|>'
    match = re.search(sid_pattern, text)
    if match:
        return match.group(0)
    return text.strip()


def build_global_trie(test_parquet_file, model_path, output_file):
    """
    主流程：从测试集抽取 SID -> 转成 token 序列 -> 构建 exact trie -> pickle 保存。

    exact trie 的结构（非常关键，建议先读懂）：
    - 我们先把每个 SID 用 tokenizer 编码成 token_id 序列，例如：

        sid = "<|sid_begin|><s_a_1><s_b_2><s_c_3><s_d_4><|sid_end|>"
        tokens = [151644, 123, 456, 789, 1011, 151645]   # 仅示意，实际 id 取决于 tokenizer

    - 对每个位置 pos，建立“当前 token -> 下一 token 的允许集合”：

        pos=0: 151644 -> {123, 124, ...}   # 所有 SID 的第 2 个 token 的集合
        pos=1: 123    -> {456}             # 若某个 SID 在 pos=1 为 123，则下一步只能走它的后继
        ...
        pos=最后: token -> {eos_id}         # 到达 SID 末尾时允许 EOS 结束生成

    为什么末尾加 EOS？
    - 评测脚本在“无法继续匹配”时通常会回退到 EOS；把 EOS 明确加入 trie 的终止边，
      能让 constrained decoding 更稳定地停止。

    所在位置
    --------
    - 路径：`test/precompute_global_trie.py`
    - 函数：`build_global_trie(test_parquet_file, model_path, output_file)`

    典型调用路径（从外部入口到这里）
    -----------------------------
    - `test/eval_parallel_8gpu.sh` -> `python3 precompute_global_trie.py ...` ->（`__main__`）-> `build_global_trie(...)`
    - `test/eval_parallel_8gpu_cot.sh` -> `python3 precompute_global_trie.py ...` ->（`__main__`）-> `build_global_trie(...)`
    - 手动运行：`python3 test/precompute_global_trie.py ...` ->（`__main__`）-> `build_global_trie(...)`

    被谁调用
    --------
    - `test/precompute_global_trie.py` 的 `__main__` 区块（命令行入口）

    调用了谁（项目内）
    ----------------
    - `extract_all_sids_from_text(...)`
    - `extract_sid_from_text(...)`

    调用了谁（关键外部依赖）
    ----------------------
    - pandas：`pd.read_parquet(...)`
    - Transformers：`AutoTokenizer.from_pretrained(...)` / `tokenizer.encode(...)`
    - `pickle.dump(...)`（保存 trie 文件）

    关键作用（给后续评测脚本提供“受限生成”的搜索空间）
    --------------------------------------------
    - `test/test_model_hitrate.py` 与 `test/test_model_hitrate_cot.py` 会加载 output_file，
      并据此构造 `prefix_allowed_tokens_fn`，从而让模型只能生成合法 SID。
    """
    print(f"Loading test data from: {test_parquet_file}")
    df = pd.read_parquet(test_parquet_file)
    print(f"Total samples in test set: {len(df)}")

    print(f"Loading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print("Extracting all SIDs from test set (description + groundtruth)...")
    valid_sids = set()

    for _, row in df.iterrows():
        # 1) 从 description 抽取历史序列里的所有 SID
        description_sids = extract_all_sids_from_text(row['description'])
        for sid in description_sids:
            if sid and '<|sid_begin|>' in sid and '<|sid_end|>' in sid:
                valid_sids.add(sid)

        # 2) 从 groundtruth 抽取真实目标 SID
        groundtruth_sid = extract_sid_from_text(row['groundtruth'])
        if groundtruth_sid and '<|sid_begin|>' in groundtruth_sid and '<|sid_end|>' in groundtruth_sid:
            valid_sids.add(groundtruth_sid)
    
    print(f"Found {len(valid_sids)} unique valid SIDs in test set")

    print("Converting SIDs to token sequences...")
    sid_token_sequences = []
    for sid in valid_sids:
        # 注意：add_special_tokens=False，保证编码结果只对应 SID 本身，而不额外插入 BOS/EOS。
        tokens = tokenizer.encode(sid, add_special_tokens=False)
        sid_token_sequences.append(tokens)
    
    print(f"Converted {len(sid_token_sequences)} SIDs to token sequences")

    from collections import defaultdict
    # exact_trie[pos][current_token] = set(next_tokens)
    # 先用 set 去重，最后再转成 list 方便序列化 & 后续使用。
    exact_trie = defaultdict(lambda: defaultdict(set))

    max_length = max(len(seq) for seq in sid_token_sequences) if sid_token_sequences else 0
    print(f"Maximum SID token length: {max_length}")

    for seq in sid_token_sequences:
        for pos in range(len(seq)):
            current_token = seq[pos]
            if pos + 1 < len(seq):
                next_token = seq[pos + 1]
                exact_trie[pos][current_token].add(next_token)
            else:
                # 到达某条 SID 的最后一个 token：允许生成 EOS 结束。
                eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
                exact_trie[pos][current_token].add(eos_id)

    # defaultdict/set 不能直接 pickle 给最“通用”的消费者（也不直观），这里转为普通 dict + list。
    final_exact_trie = {}
    for pos in exact_trie:
        final_exact_trie[pos] = {}
        for token_id in exact_trie[pos]:
            final_exact_trie[pos][token_id] = list(exact_trie[pos][token_id])
    
    print(f"Built exact trie tree:")
    print(f"  Total unique SIDs: {len(valid_sids)}")
    print(f"  Search space size: {len(valid_sids):,} (exact match only)")
    print(f"  Trie depth: {max_length}")
    
    for pos in range(min(6, max_length)):
        num_tokens = len(final_exact_trie.get(pos, {}))
        print(f"  Position {pos}: {num_tokens} possible tokens")

    trie_data = {
        # constrained decoding 主体：exact trie
        'exact_trie': final_exact_trie,
        # 合法 SID 字符串集合（用于统计/调试；评测脚本也会打印这个数量）
        'valid_sids': valid_sids,
        # 合法 SID 的 token 序列（可用于调试 tokenization 是否一致）
        'valid_sid_tokens': sid_token_sequences,
        # 记录 tokenizer 来源，便于排查“trie 与 tokenizer 不匹配”的坑
        'tokenizer_name': model_path,
        # 来自 parquet 的样本数量（仅信息字段）
        'total_samples': len(df),
        # 搜索空间规模（exact 模式下就是 SID 去重后的数量）
        'search_space_size': len(valid_sids),
        # Trie 最大深度（即 SID token 序列的最大长度）
        'max_length': max_length,
        # 类型标记：评测脚本会校验必须是 exact
        'trie_type': 'exact'
    }
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'wb') as f:
        pickle.dump(trie_data, f)
    
    print(f"Exact trie saved to: {output_file}")
    return trie_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute global trie for parallel evaluation")
    parser.add_argument("--test_parquet_file", type=str, required=True, help="Test parquet file")
    parser.add_argument("--model_path", type=str, required=True, help="Model path for tokenizer")
    parser.add_argument("--output_file", type=str, default="./global_trie.pkl", help="Output pickle file")
    
    args = parser.parse_args()
    build_global_trie(args.test_parquet_file, args.model_path, args.output_file)
