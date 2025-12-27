# OneRec-Think_annotated 超详细中文 README

本 README 只覆盖 **三大部分：数据 / 训练 / 评测**，并用**图 + 表**展示：
- **路径依赖**（哪些文件由谁产出、被谁消费）
- **调用路径**（入口脚本 -> 关键函数 -> 产物）
- **每一步的意义**（为什么存在、做了什么）

> 目录内所有路径均为仓库相对路径（以当前仓库根目录为基准）。

---

## 1) 数据（Data）

### 1.1 输入/输出与路径依赖（总表）

| 类型 | 文件路径 | 由谁生成 | 被谁消费 | 说明 / 意义 |
|---|---|---|---|---|
| 原始序列 | `data/sequential_data_processed.txt` | 数据准备（外部） | `data/generate_training_data.py` / `data/generate_sid_prediction_data.py` / `data/generate_RA_data.py` | 用户序列主数据（末尾为最近一次交互）。|
| 商品元数据 | `data/Beauty.pretrain.json` | 数据准备（外部） | 同上 | item_id -> `{sid,title,categories}` 映射，生成 SID/文本描述。|
| 说明文件 | `data/sequential_data_processed.txt.md` | 本仓库提供 | 人工阅读 | 解释序列格式与切分逻辑。|
| 说明文件 | `data/Beauty.pretrain.json.md` | 本仓库提供 | 人工阅读 | 解释字段 schema 与脚本消费方式。|
| 对齐训练数据 | `data/training_align_data_train.parquet` | `data/generate_training_data.py` | `train/run_training_stage1.sh` -> `train/scripts/train_beauty_align.py` | 对齐阶段训练集（历史描述）。|
| 对齐验证数据 | `data/training_align_data_val.parquet` | 同上 | 同上 | 对齐阶段验证集。|
| 对齐测试数据 | `data/training_align_data_test.parquet` | 同上 | （可用于调试） | 对齐阶段测试集。|
| SID 推荐训练 | `data/training_prediction_sid_data_train.parquet` | `data/generate_sid_prediction_data.py` | `train/scripts/run_training_rec.sh` -> `train/scripts/train_beauty_sid_rec.py` | SID-only 推荐训练集。|
| SID 推荐验证 | `data/training_prediction_sid_data_val.parquet` | 同上 | 同上 | SID-only 推荐验证集。|
| SID 推荐测试 | `data/training_prediction_sid_data_test.parquet` | 同上 | `test/*` 评测脚本 | 评测使用的 SID 推荐测试集。|
| RA 训练集 | `data/training_RA_train.parquet` | `data/generate_RA_data.py` | `train/scripts/run_training_RA.sh` -> `train/scripts/train_beauty_RA.py` | RA 训练集（含 title/categories）。|
| RA 验证集 | `data/training_RA_val.parquet` | 同上 | `train/scripts/train_beauty_RA.py` | RA 验证集。|
| RA 测试集 | `data/training_RA_test.parquet` | 同上 | `test/eval_parallel_8gpu_cot.sh` | CoT 评测用测试集。|

---

### 1.2 数据生成调用路径图（图示）

```mermaid
flowchart LR
    A[sequential_data_processed.txt] --> D1[data/generate_training_data.py]
    B[Beauty.pretrain.json] --> D1
    D1 --> P1[training_align_data_train.parquet]
    D1 --> P2[training_align_data_val.parquet]
    D1 --> P3[training_align_data_test.parquet]

    A --> D2[data/generate_sid_prediction_data.py]
    B --> D2
    D2 --> S1[training_prediction_sid_data_train.parquet]
    D2 --> S2[training_prediction_sid_data_val.parquet]
    D2 --> S3[training_prediction_sid_data_test.parquet]

    A --> D3[data/generate_RA_data.py]
    B --> D3
    D3 --> R1[training_RA_train.parquet]
    D3 --> R2[training_RA_val.parquet]
    D3 --> R3[training_RA_test.parquet]
```

---

### 1.3 数据脚本“调用链 + 函数 + 意义”（明细表）

| 步骤 | 入口脚本 | 关键函数链（文件::函数） | 主要输入 | 主要输出 | 意义 |
|---|---|---|---|---|---|
| 对齐数据生成 | `data/generate_training_data.py` | `generate_training_data()` -> `build_description()`（内部函数） | `sequential_data_processed.txt` + `Beauty.pretrain.json` | `training_align_data_{train,val,test}.parquet` | 把 item 序列转成 **“sid+title+categories”描述文本**，用于 stage1 对齐训练。|
| SID 推荐数据生成 | `data/generate_sid_prediction_data.py` | `generate_sid_prediction_data()` -> `load_beauty_items()` -> `extract_sid_sequence()` -> `build_dataset_entry()` | 同上 | `training_prediction_sid_data_{train,val,test}.parquet` | 把 item 序列转成 **SID-only 的历史描述 + groundtruth SID**。|
| RA 数据生成 | `data/generate_RA_data.py` | `generate_sid_prediction_data()` -> `load_beauty_items()` -> `extract_sid_sequence()` -> `build_dataset_entry()` | 同上 | `training_RA_{train,val,test}.parquet` | 生成 **包含 title/categories 的 RA 训练样本**，为后续推理提示提供监督信息。|

> 切分规则统一：序列末尾为“最近一次交互”。
> - train：去掉最后 2 个，再用剩余最后 1 个当 groundtruth（SID/RA）
> - val：去掉最后 1 个，再用剩余最后 1 个当 groundtruth（SID/RA）
> - test：不截断，直接用最后 1 个当 groundtruth（SID/RA）

---

## 2) 训练（Train）

### 2.1 训练前置路径依赖（模型/配置）

| 依赖类型 | 文件/目录 | 由谁生成 | 被谁消费 | 说明 |
|---|---|---|---|---|
| 基础模型 | `basemodel/Qwen3-1-7B` | `basemodel/download_basemodel.py` | `basemodel/expand_vocab.py` | 下载 HuggingFace 模型快照。|
| 扩词模型 | `basemodel/Qwen3-1-7B-expand` | `basemodel/expand_vocab.py` | `train/run_training_stage1.sh`、`basemodel/merge_model.py` | 加入 SID token 后的模型。|
| 对齐 LoRA | `train/results/beauty_align/checkpoint-*` | `train/run_training_stage1.sh` | `basemodel/merge_model.py` | 对齐阶段训练产物。|
| 合并模型 | `basemodel/merged_beauty_model_1-1` | `basemodel/merge_model.py` | `train/scripts/run_training_rec.sh` | 将 LoRA 融合进基础模型，供推荐训练使用。|
| DeepSpeed 配置 | `train/scripts/ds_config_zero2.json` | 手工提供 | 所有 deepspeed 训练脚本 | 训练参数与并行配置。|
| 机器资源文件 | `train/scripts/hostfile` | 手工提供 | 所有 deepspeed 训练脚本 | 多机/多卡资源描述。|

---

### 2.2 训练全流程图（图示）

```mermaid
flowchart TD
    BM1[basemodel/download_basemodel.py] --> BM2[basemodel/Qwen3-1-7B]
    BM2 --> BM3[basemodel/expand_vocab.py]
    BM3 --> BM4[basemodel/Qwen3-1-7B-expand]

    D1[data/training_align_data_train.parquet] --> ST1[train/run_training_stage1.sh]
    D2[data/training_align_data_val.parquet] --> ST1
    BM4 --> ST1
    ST1 --> CK1[train/results/beauty_align/checkpoint-*]

    CK1 --> MERGE[basemodel/merge_model.py]
    BM4 --> MERGE
    MERGE --> BM5[basemodel/merged_beauty_model_1-1]

    D3[data/training_prediction_sid_data_train.parquet] --> REC[train/scripts/run_training_rec.sh]
    D4[data/training_prediction_sid_data_val.parquet] --> REC
    BM5 --> REC
    REC --> CK2[train/results/beauty_sid_rec/checkpoint-*]

    D5[data/training_RA_train.parquet] --> RA[train/scripts/run_training_RA.sh]
    CK2 --> RA
    RA --> RA_OUT[train/results/ReasoningActivation/epoch_*/]
    RA --> RECON[train/scripts/reconstruct_data_parallel.py]
    RECON --> RECON_OUT[reconstructed_data.parquet]
```

---

### 2.3 训练步骤“调用链 + 函数 + 意义”（明细表）

| 阶段 | 入口脚本 | 关键函数链（文件::函数） | 输入 | 输出 | 意义 |
|---|---|---|---|---|---|
| Stage 1 对齐训练 | `train/run_training_stage1.sh` | `train_beauty_align.py::prepare_dataset()` -> `tokenize_function()` -> `get_special_tokens()` -> `Trainer.train()` | `basemodel/Qwen3-1-7B-expand` + `training_align_data_{train,val}.parquet` | `train/results/beauty_align/checkpoint-*` | 仅训练 SID 特殊 token embedding，使模型理解 SID 格式。|
| 合并模型 | `basemodel/merge_model.py` | `merge_and_save_models()` | 扩词模型 + 对齐 LoRA | `basemodel/merged_beauty_model_1-1` | 将 LoRA 烘焙进模型，得到可直接推理的完整模型。|
| Stage 2 推荐训练 | `train/scripts/run_training_rec.sh` | `train_beauty_sid_rec.py::prepare_chat_dataset()` -> `tokenize_function()` -> `get_special_tokens()` -> `CustomDataCollator` -> `Trainer.train()` | 合并模型 + `training_prediction_sid_data_{train,val}.parquet` | `train/results/beauty_sid_rec/checkpoint-*` | SID-only 推荐任务训练。|
| Stage 2 RA 训练 | `train/scripts/run_training_RA.sh` | `train_beauty_RA.py::prepare_chat_dataset()` -> `tokenize_function()` -> `CustomDataCollator` -> `Trainer.train()` | 推荐模型 checkpoint + `training_RA_train.parquet` | `train/results/ReasoningActivation/epoch_*/checkpoint-*` | 加入 RA 提示的微调训练。|
| RA 数据重建 | `train/scripts/reconstruct_data_parallel.py` | `run_single_gpu()` -> `eval_and_reconstruct_data.py::main()` -> `extract_sid()` | 当前 epoch 模型 + RA 训练数据 | `reconstructed_data.parquet` | 用 vLLM 重建 RA 数据（更新 title/categories 强度）。|

---

### 2.4 RA 重建循环（局部放大图）

```mermaid
flowchart LR
    M[epoch_i 模型] --> P[reconstruct_data_parallel.py]
    D[training_RA_train.parquet] --> P
    P --> S1[切分 shard_0..N]
    S1 --> E1[eval_and_reconstruct_data.py (GPU 0)]
    S1 --> E2[eval_and_reconstruct_data.py (GPU 1)]
    S1 --> E3[...]
    E1 --> O[reconstructed_data.parquet]
    E2 --> O
    E3 --> O
    O --> NEXT[作为下一轮训练数据]
```

---

## 3) 评测（Eval）

### 3.1 评测路径依赖（总表）

| 类型 | 文件路径 | 由谁生成 | 被谁消费 | 说明 |
|---|---|---|---|---|
| 合并模型 | `basemodel/merged_beauty_model_1-1` 或 `train/results/.../checkpoint-*` | 训练阶段 | `test/test_model_hitrate*.py` | 评测时加载的模型/Tokenizer（必须与 trie 一致）。|
| SID 测试集 | `data/training_prediction_sid_data_test.parquet` | `data/generate_sid_prediction_data.py` | `test/test_model_hitrate.py` | 非 CoT 评测输入。|
| RA 测试集 | `data/training_RA_test.parquet` | `data/generate_RA_data.py` | `test/test_model_hitrate_cot.py` | CoT 评测输入。|
| Exact Trie | `test/exact_trie.pkl` | `test/precompute_global_trie.py` | `test/test_model_hitrate*.py` | 受限生成的 SID 前缀树，保证输出合法 SID。|
| 并行评测入口 | `test/eval_parallel_8gpu.sh` | 脚本入口 | 非 CoT 评测 | 自动生成 trie + 8 卡并行 + 汇总。|
| 并行评测入口 | `test/eval_parallel_8gpu_cot.sh` | 脚本入口 | CoT 评测 | 自动生成 trie + 8 卡并行 + 汇总。|

---

### 3.2 非 CoT 评测流程图（图示）

```mermaid
flowchart LR
    T1[test/eval_parallel_8gpu.sh] --> TRIE[test/precompute_global_trie.py]
    TRIE --> P1[test/exact_trie.pkl]
    P1 --> H1[test/test_model_hitrate.py]
    M1[merged model] --> H1
    D1[training_prediction_sid_data_test.parquet] --> H1
    H1 --> L1[logs/gpu_*.log + summary]
```

---

### 3.3 CoT 评测流程图（图示）

```mermaid
flowchart LR
    C1[test/eval_parallel_8gpu_cot.sh] --> TRIE2[test/precompute_global_trie.py]
    TRIE2 --> P2[test/exact_trie.pkl]
    P2 --> H2[test/test_model_hitrate_cot.py]
    M2[RA 模型或合并模型] --> H2
    D2[training_RA_test.parquet] --> H2
    H2 --> L2[logs/gpu_*.log + summary]
```

---

### 3.4 评测脚本“调用链 + 函数 + 意义”（明细表）

| 步骤 | 入口脚本 | 关键函数链（文件::函数） | 输入 | 输出 | 意义 |
|---|---|---|---|---|---|
| 构建 SID Trie | `test/precompute_global_trie.py` | `build_global_trie()` -> `extract_all_sids_from_text()` / `extract_sid_from_text()` | test parquet + tokenizer | `test/exact_trie.pkl` | 约束 SID 生成，保证合法输出。|
| 非 CoT 评测 | `test/test_model_hitrate.py` | `parse_args()` -> `load_merged_model()` -> `run_evaluation()` -> `get_topk_results()` -> `hit_k()` / `ndcg_k()` | merged model + test parquet + exact trie | 评测日志/指标 | 直接在空 `<think>` 后生成 SID，计算 hit@K / ndcg@K。|
| CoT 评测 | `test/test_model_hitrate_cot.py` | `parse_args()` -> `load_merged_model()` -> `batch_generate_thinking_optimized()` -> `generate_sid_standard()` -> `get_topk_results()` -> `hit_k()` / `ndcg_k()` | RA/merged model + RA test parquet + exact trie | 评测日志/指标 | 先采样 Think，再受限生成 SID，评测 Top-K。|
| 8 卡并行入口（非 CoT） | `test/eval_parallel_8gpu.sh` | shell 调度 + 并行多进程 | GPU 资源 + test parquet | `logs_*/summary_results.log` | 自动切分样本并汇总平均指标。|
| 8 卡并行入口（CoT） | `test/eval_parallel_8gpu_cot.sh` | shell 调度 + 并行多进程 | GPU 资源 + test parquet | `logs_*/summary_cot_results.log` | 自动切分样本并汇总平均指标。|

---

### 3.5 评测时最关键的“路径一致性”规则

1. **Trie 与 tokenizer 必须一致**：`test/exact_trie.pkl` 必须由 **同一个模型目录的 tokenizer** 生成。
2. **测试集与评测脚本要匹配**：
   - 非 CoT：`training_prediction_sid_data_test.parquet`
   - CoT：`training_RA_test.parquet`
3. **模型路径要与训练阶段产物一致**：
   - 评测推荐模型时通常用 `train/results/beauty_sid_rec/checkpoint-*` 或合并模型。
   - CoT 评测常用 `train/results/ReasoningActivation/epoch_*/checkpoint-*`。

---

# ✅ 完成提示

如果你准备将本仓库推送到 GitHub：
1) 我可以直接在本地初始化 git 并提交 README。  
2) 但需要你提供 GitHub 远端仓库地址（HTTPS 或 SSH）。

请告诉我：
- 远端仓库 URL（如 `git@github.com:xxx/yyy.git` 或 `https://github.com/xxx/yyy.git`）
- 需要推送的分支名（如 `main`）
- 是否需要添加 `.gitignore`（例如忽略 `logs_*/`、`results/` 等训练产物）
