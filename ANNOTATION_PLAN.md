# OneRec-Think（annotated copy）注释计划

目标：在 `OneRec-Think_annotated/` 内对 `basemodel/`、`data/`、`train/`、`test/` 做“可读性注释版”维护：**不改变原始行为**的前提下，给每个脚本补齐模块级说明、函数级说明、关键逻辑的逐行解释；复杂逻辑补充最小可运行示例或伪输入输出示例。

## 0. 当前状态（本次已完成）

- 已创建：`OneRec-Think_annotated/`
- 已复制：`basemodel/`、`data/`、`train/`、`test/`（完整拷贝）

## 1. 注释规范（统一约定）

### Python（`.py`）
- 模块顶部加入：模块 docstring（脚本用途、输入输出、关键依赖、典型用法）
- 每个函数加入：docstring（参数含义、返回值、异常/边界条件、示例）
- 逐行注释原则：
  - **不**要求“每一行都写一条中文注释”，但要确保每个语句块/关键变量的意图清楚；
  - 对“容易看懂的样板代码”（如 `import`、简单赋值）以块注释合并说明；
  - 对复杂逻辑（数据格式转换、token/SID 规则、分布式/并行等）写到“逐句级别”。
- 复杂逻辑示例：
  - 尽量给一个最小输入（几行假数据 / 一个 dict）并展示关键中间结果（打印/伪输出）。

### Shell（`.sh`）
- 文件头部加入：用途说明、依赖（CUDA/conda/路径变量）、运行示例
- 对每个关键命令添加行内注释：该命令在做什么、会写入哪些输出目录、依赖哪些环境变量
- 如果脚本依赖外部环境（多机 hostfile、8GPU），补充“如何在单机/单卡简化运行”的说明（不改脚本行为，仅注释说明）。

### JSON / 数据文件（`.json` / `.txt` / `.parquet`）
- 原文件不修改结构；由于 JSON 不支持注释：
  - 为每个数据文件创建同名 sidecar 文档：`<file>.md`（例如 `Beauty.pretrain.json.md`）
  - sidecar 需要说明：字段 schema、示例片段、如何被哪个脚本消费、典型坑点
- `.txt`（如序列数据）同理：创建 `*.txt.md` 描述格式与示例。

## 2. 执行顺序（建议）

1) 先注释训练入口脚本：`train/run_training_stage1.sh`、`train/run_training_stage2.sh`
2) 再注释 `train/scripts/` 里各训练/数据重建脚本（训练参数最复杂）
3) 再注释 `data/` 里的数据生成脚本（明确数据 schema）
4) 最后注释 `basemodel/`（下载/扩词/merge 相对独立）
5) 最后补齐 `test/`（评测流程 + 复现说明）

## 3. 注释覆盖清单（勾选=已完成）

> 状态说明：
> - ⬜ 未注释：尚未开始
> - 🟨 进行中：已加部分说明但未达到“逐句清楚/含示例”
> - ✅ 已完成：达到本计划的注释标准

### basemodel/

- ✅ `basemodel/download_basemodel.py`：说明下载来源/目录结构/可复现性
- ✅ `basemodel/expand_vocab.py`：说明 SID token 扩展规则、tokenizer/model 保存位置
- ✅ `basemodel/merge_model.py`：说明 LoRA merge 流程、输入 checkpoint、输出目录

### data/

- ⬜ `data/generate_training_data.py`：对齐训练 parquet 生成逻辑 + schema
- ⬜ `data/generate_sid_prediction_data.py`：SID-only 推荐训练数据生成逻辑 + schema
- ⬜ `data/generate_RA_data.py`：RA（Reasoning Activation）数据生成逻辑 + schema
- ⬜ `data/Beauty.pretrain.json.md`（sidecar）：`Beauty.pretrain.json` 字段/示例/用途
- ⬜ `data/sequential_data_processed.txt.md`（sidecar）：序列数据格式/示例/用途

### train/

- ✅ `train/run_training_stage1.sh`：对齐阶段入口脚本（LoRA + 数据路径）
- ✅ `train/run_training_stage2.sh`：推荐+RA 组合流水线入口（checkpoint 选择逻辑）

### train/scripts/

- ✅ `train/scripts/run_training_rec.sh`：推荐训练启动参数（MODEL_DIR/DATA/输出目录）
- ✅ `train/scripts/run_training_RA.sh`：RA 训练启动参数（依赖推荐 checkpoint）
- ✅ `train/scripts/train_beauty_align.py`：对齐训练主程序（模型/数据/训练循环）
- ✅ `train/scripts/train_beauty_sid_rec.py`：SID 推荐训练主程序
- ✅ `train/scripts/train_beauty_RA.py`：RA 训练主程序
- ✅ `train/scripts/eval_and_reconstruct_data.py`：评估+数据重建（若涉及多进程/分布式要补例子）
- ✅ `train/scripts/reconstruct_data_parallel.py`：并行重建逻辑（输入切分/输出合并示例）
- ✅ `train/scripts/ds_config_zero2.json.md`（sidecar）：DeepSpeed 配置字段说明
- ✅ `train/scripts/hostfile.md`（sidecar）：hostfile 格式说明（多机/单机示例）

### test/

- ✅ `test/eval_parallel_8gpu.sh`：无 CoT 的并行评测流程（变量含义/输出）
- ✅ `test/eval_parallel_8gpu_cot.sh`：CoT-first 再推荐的评测流程（两阶段输入输出）
- ✅ `test/test_model_hitrate.py`：hitrate 计算逻辑（输入格式/指标定义）
- ✅ `test/test_model_hitrate_cot.py`：CoT 场景的 hitrate 逻辑（pipeline 说明）
- ✅ `test/precompute_global_trie.py`：trie 预计算（结构/用途/示例）

## 4. 完成标准（验收）

- 注释版脚本在不改参数的情况下，行为与原脚本一致（仅新增注释/文档）
- 每个复杂模块至少提供 1 个最小示例（或伪输入输出）帮助理解
- sidecar 文档能回答：文件是谁生成/谁消费、字段是什么、最小样例长什么样
