# test/（评测与复现实验）注释版说明

本目录包含 OneRec-Think 的离线评测脚本。它们的共同目标是：

- 给定一个**可推理的模型目录**（`--merged_model_path`，通常是 base + LoRA 合并后的 checkpoint）
- 给定一个**测试集 parquet**（至少含 `description` / `groundtruth`）
- 让模型输出一个“结构化推荐结果”——SID token 串
- 计算离线指标：`hit@K`、`ndcg@K`

为了让评测稳定且可并行，本目录还引入了一个关键组件：**exact trie**（SID 精确前缀树），用于
transformers 的 constrained decoding（`prefix_allowed_tokens_fn`）。

---

## 1. 文件一览（每个文件负责什么）

- `precompute_global_trie.py`
  - 从测试集 parquet 里抽取所有出现过的 SID（来自 `description` 和 `groundtruth`）
  - 用指定 tokenizer 把 SID 编码成 token_id 序列
  - 构建 `exact_trie` 并 pickle 保存
  - 供后续评测脚本做“受限生成”使用

- `test_model_hitrate.py`（非 CoT）
  - 使用 chat prompt 模板（包含空的 `<think>...</think>`）
  - 在 `</think>` 后直接生成 SID（beam search）
  - 用 `prefix_allowed_tokens_fn` 约束输出必须沿 exact trie 走（保证输出是合法 SID）
  - 计算 hit/ndcg

- `test_model_hitrate_cot.py`（CoT 增强）
  - Stage 1：先为每个样本采样多条 Think（思考文本）
  - Stage 2：把 Think 填回 `<think>...</think>`，再在 `</think>` 后生成 SID（beam + trie）
  - 最后对候选 SID 去重并取 Top-10 评测

- `eval_parallel_8gpu.sh`（8 卡并行，非 CoT）
  - 预计算 trie（如不存在）
  - 把测试集按 offset 切为 8 份并发运行 `test_model_hitrate.py`
  - 汇总每卡日志为 summary（平均指标）

- `eval_parallel_8gpu_cot.sh`（8 卡并行，CoT）
  - 同上，但运行 `test_model_hitrate_cot.py`

---

## 2. 最关键的概念：SID 与 exact trie

### 2.1 SID 是什么？

本项目把“推荐的物品/商品”表示为一个严格格式的 token 串（SID），典型形式：

```
<|sid_begin|><s_a_12><s_b_34><s_c_56><s_d_78><|sid_end|>
```

直觉上，它相当于一个“结构化 ID”，模型需要输出的是“哪个 item”，而不是解释文本。

### 2.2 为什么需要 constrained decoding？

如果不约束，模型可能输出：

- 不完整 SID（缺 begin/end）
- 多余自然语言
- 生成测试集中从未出现过的 SID（难以定义评测）

因此我们在生成时使用 transformers 提供的回调：

- `prefix_allowed_tokens_fn(batch_id, input_ids) -> List[token_id]`

在每一步解码时告诉模型“下一步允许生成哪些 token”，把输出空间压缩到**合法 SID 集合**。

### 2.3 exact trie 的结构长什么样？

`precompute_global_trie.py` 会输出一个 pickle（dict），其中最重要的是：

- `exact_trie[pos][token_id] -> List[next_token_id]`

这里的 `pos` 指的是“SID token 序列的位置（从 0 开始）”，不包含 prompt、也不包含换行等其它 token。

---

## 3. 运行方式（单卡/8 卡）

### 3.1 强烈建议的工作目录

两个 `.sh` 脚本里以相对路径调用：

- `python3 precompute_global_trie.py`
- `python3 test_model_hitrate*.py`

因此建议先进入 `test/` 再运行：

```
cd test
```

### 3.2 先生成 exact trie（只需一次）

（示例参数仅作参考，请按你的模型路径与数据路径修改）

```
python3 precompute_global_trie.py \
  --test_parquet_file ../data/training_prediction_sid_data_test.parquet \
  --model_path ../train/results/beauty_sid_rec/checkpoint-8388 \
  --output_file ./exact_trie.pkl
```

### 3.3 单卡评测：非 CoT

```
python3 test_model_hitrate.py \
  --merged_model_path ../train/results/beauty_sid_rec/checkpoint-8388 \
  --test_parquet_file ../data/training_prediction_sid_data_test.parquet \
  --global_trie_file ./exact_trie.pkl \
  --test_batch_size 1 \
  --num_beams 10 \
  --max_new_tokens 6
```

### 3.4 单卡评测：CoT

```
python3 test_model_hitrate_cot.py \
  --merged_model_path ../train/results/ReasoningActivation/epoch_2/checkpoint-125 \
  --test_parquet_file ../data/training_RA_test.parquet \
  --global_trie_file ./exact_trie.pkl \
  --test_batch_size 1 \
  --num_thinking_samples 4 \
  --num_beams_per_sample 4 \
  --think_max_tokens 128 \
  --sid_max_tokens 8
```

### 3.5 8 卡并行：非 CoT

```
bash eval_parallel_8gpu.sh
```

### 3.6 8 卡并行：CoT

```
bash eval_parallel_8gpu_cot.sh
```

---

## 4. 测试数据 parquet 的最小 schema

两份评测脚本都要求 parquet 至少包含：

- `description`：str，作为 prompt 的 user 内容
- `groundtruth`：str，真实目标（至少包含 SID）

可选字段：

- `user_id`：用于日志/调试（无则脚本会自动生成）

---

## 5. 指标定义（理解日志时用）

### 5.1 hit@K

对每个样本，如果 Top-K 候选里出现过 groundtruth 的 SID，则记为命中 1，否则 0。
最终对所有样本取平均。

### 5.2 ndcg@K

同样只考虑一个正例（groundtruth），但命中位置越靠前得分越高：

- 命中在 rank=r（0-based）时：`DCG = 1 / log2(r+2)`
- `IDCG` 在“只有一个正例”的设定下恒为 1
- `NDCG = DCG / IDCG`

---

## 6. 常见排错清单（最容易踩的坑）

1) `--global_trie_file` 缺失/路径错误
   - 现象：评测脚本启动即报错（找不到文件或要求必须提供）
   - 解决：先运行 `precompute_global_trie.py` 生成，再把路径传给评测脚本

2) trie 与 tokenizer 不匹配（最致命）
   - 现象：受限生成变成“只允许 EOS”，模型几乎啥都生成不出来；或输出 SID 完全异常
   - 解决：用**同一个** `--model_path` 生成 trie，并用同一个模型目录运行评测

3) CUDA OOM（显存不足）
   - 非 CoT：降低 `--num_beams` 或 `--test_batch_size`
   - CoT：降低 `--num_thinking_samples` / `--num_beams_per_sample` / `--think_max_tokens`
   - 脚本内部也会在 OOM 时自动降低 beam，但总体策略仍建议手动调参

4) 并行切分不正确（TOTAL_SAMPLES 写错）
   - 现象：某些 GPU 日志显示处理样本数异常；或最后汇总样本总数对不上
   - 解决：用 pandas 真实读取 parquet 长度并更新脚本里的 `TOTAL_SAMPLES`

