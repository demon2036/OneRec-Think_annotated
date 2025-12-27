#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_model_hitrate.py
=====================

一句话概括
----------
这是一个“离线评测脚本”：给定一个**已合并**的两阶段模型（stage1+stage2）和一个测试 parquet，
用 **beam search + 受限生成（SID trie）** 生成 Top-K 候选 SID，并计算 hit@K / ndcg@K。

为什么这个脚本看起来像“两阶段”，但又没真的两阶段？
---------------------------------------------
本项目的对话模板里包含 `<think>...</think>`（为 CoT 预留），但是在这个脚本里我们：
- 直接跳过 Think 阶段（think 为空字符串）；
- 让模型在 `</think>` 之后直接生成 SID（推荐结果）。

所以你可以把它理解为：

    Prompt(含空 <think>)  ->  直接生成 SID  ->  解析候选  ->  计算指标

核心概念：SID（推荐物品的结构化 token）
------------------------------------
模型输出不是自然语言，而是一个严格格式的 SID token 串，例如：

    <|sid_begin|><s_a_12><s_b_34><s_c_56><s_d_78><|sid_end|>

为了避免模型输出“乱七八糟的文本”，我们使用 `prefix_allowed_tokens_fn`
在解码时强制下一 token 必须沿着预计算好的 exact trie 走，从而保证输出一定是合法 SID。

输入数据（parquet）
------------------
`--test_parquet_file` 至少需要两列：
- `description`：作为 user 内容（通常包含历史购买序列/上下文）
- `groundtruth`：真实目标 SID（或包含 SID 的字符串）

输出
----
- 日志文件（`--log_file`）：包含每步进度、以及最终指标
-（可选）如果 `--print_generations`，会把每个样本的候选输出与分数写入日志

快速运行（单卡）
--------------
    python3 test/test_model_hitrate.py \\
      --merged_model_path <MODEL_DIR> \\
      --test_parquet_file <TEST.parquet> \\
      --global_trie_file test/exact_trie.pkl \\
      --test_batch_size 1 --num_beams 10

并行评测（8 卡）
--------------
推荐使用 `test/eval_parallel_8gpu.sh`，它会自动：
1) 预计算 trie（若不存在）
2) 将测试集按 offset 切分为 8 份并并行跑
3) 汇总 8 份日志到 summary

注意事项/坑点
-------------
- `--global_trie_file` 必须提供并且必须是 `precompute_global_trie.py` 生成的 exact trie，
  否则 `prefix_allowed_tokens_fn` 会报错或约束无效。
- trie 必须与评测时 tokenizer 完全一致（同一个模型目录/同一份 vocab）。
- 如果显存不足，会自动降低 beam size；但这会改变“Top-K 的 K”，日志里会写出实际使用的 beam。
"""

import argparse
import json
import os
import sys
import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import logging
import random
import datetime
import numpy as np
import re
from collections import defaultdict
from typing import List, Dict, Any, Callable


def parse_args():
    """
    解析命令行参数。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`parse_args()`

    典型调用路径（从“外部入口”到这里）
    -------------------------------
    - `test/eval_parallel_8gpu.sh` -> `python3 test_model_hitrate.py ...` -> `main()` -> `parse_args()`
    - 或者手动：`python3 test/test_model_hitrate.py ...` -> `main()` -> `parse_args()`

    被谁调用（项目内）
    ----------------
    - `test/test_model_hitrate.py:main()`

    调用了谁（关键依赖）
    ------------------
    - `argparse.ArgumentParser(...)`
    - `parser.add_argument(...)`（注册所有 CLI 参数）

    设计原则：
    - 评测本身是“纯推理”，所以这里的参数大多与 *generation*（beam/temperature/top_p）、
      *数据切分*（sample_num/offset）和 *日志输出* 有关。
    - 一些参数（如 enable_cot/think_max_tokens）是为了与 CoT 脚本保持接口一致；
      本脚本实际会跳过 Think 阶段（见 `run_evaluation` 里的注释）。
    """
    parser = argparse.ArgumentParser(description="Two-stage Model Hit Rate Test with Beam Search")

    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    parser.add_argument("--merged_model_path", type=str,
                        default="/llm-reco-ssd-share/zhangrongzhou/Qwen3/merged_beauty_model_1-2",
                        help="Merged model path (base + stage1 + stage2)")
    parser.add_argument("--additional_lora_path", type=str, default=None,
                        help="Optional additional LoRA path to load on top of merged model")

    parser.add_argument("--test_parquet_file", type=str, 
                        default="../data/training_prediction_sid_data_test.parquet",
                        help="Test parquet file path")

    parser.add_argument("--test_batch_size", type=int, default=1, help="Test batch size")
    parser.add_argument("--num_beams", type=int, default=20, help="Number of beams for beam search")
    parser.add_argument("--sample_num", type=int, default=-1,
                        help="test sample number, -1 represents using all test data")
    parser.add_argument("--sample_offset", type=int, default=0,
                        help="sample offset for multi-GPU parallel processing")
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="GPU ID for logging purposes")
    parser.add_argument("--metrics", type=str, default="hit@1,hit@5,hit@10,ndcg@5,ndcg@10",
                        help="test metrics, separate by comma")
    parser.add_argument("--filter_items", action="store_true", default=False,
                        help="whether filter illegal items")

    parser.add_argument("--max_new_tokens", type=int, default=50,
                        help="maximum number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="temperature for generation")
    parser.add_argument("--top_p", type=float, default=0.9, help="top_p for generation")

    parser.add_argument("--enable_cot", action="store_true", default=False,
                        help="enable two-stage generation: Think then constrained Response")
    parser.add_argument("--think_max_tokens", type=int, default=64,
                        help="max new tokens for the Think stage")
    parser.add_argument("--print_generations", action="store_true", default=False,
                        help="print prompts, think, and response candidates")

    parser.add_argument("--log_file", type=str,
                        default="./logs/two_stage_test.log",
                        help="all output log file path")
    parser.add_argument("--global_trie_file", type=str, default=None,
                        help="Pre-computed global trie file for parallel evaluation")
    
    return parser.parse_args()


def set_seed(seed):
    """
    设定随机种子以尽量保证可复现。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`set_seed(seed)`

    典型调用路径
    ----------
    - `main()` -> `run_evaluation(args)` -> `set_seed(args.seed)`

    被谁调用
    --------
    - `test/test_model_hitrate.py:run_evaluation()`

    调用了谁（关键依赖）
    ------------------
    - Python：`random.seed`
    - NumPy：`numpy.random.seed`
    - PyTorch：`torch.manual_seed` / `torch.cuda.manual_seed_all`
    - cuDNN：`torch.backends.cudnn.*`（控制 deterministic 行为）

    注意：
    - 对于 transformers 的生成过程，即使固定 seed，在多 GPU / 不同 CUDA 版本下仍可能存在微小差异。
    - 这里额外把 cuDNN 设为 deterministic，并关闭 benchmark，避免卷积等算子走不同的最快路径。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False


def setup_logging(log_file):
    """
    配置 logger：把所有信息写入一个 log 文件，便于离线汇总和排查错误。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`setup_logging(log_file)`

    典型调用路径
    ----------
    - `main()` -> `run_evaluation(args)` -> `setup_logging(args.log_file)`

    被谁调用
    --------
    - `test/test_model_hitrate.py:run_evaluation()`

    调用了谁（关键依赖）
    ------------------
    - `os.makedirs(...)`（确保日志目录存在）
    - `logging.getLogger(...)` / `logging.FileHandler(...)` / `logging.Formatter(...)`

    约定：
    - logger 名称固定为 `two_stage_test`
    - 每次运行都会覆盖（mode='w'），避免不同 runs 混在一起难以阅读
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logger = logging.getLogger('two_stage_test')
    logger.setLevel(logging.DEBUG)
    
    if logger.handlers:
        logger.handlers.clear()
    
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s')
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    
    return logger


def format_chat_prompt(user_content):
    """
    把一条用户内容（通常来自 parquet 的 `description`）包装成 Qwen 风格的 chat prompt。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`format_chat_prompt(user_content)`

    典型调用路径
    ----------
    - `run_evaluation()` -> `DataLoader(...)` -> `TestCollator.__call__()` -> `format_chat_prompt(...)`

    被谁调用
    --------
    - `test/test_model_hitrate.py:TestCollator.__call__()`

    调用了谁
    --------
    - 不调用项目内其它函数（纯字符串拼接）；但它的输出会被 tokenizer 编码，并被
      `ParquetTestDataset.get_prefix_allowed_tokens_fn()` 里的 `</think>` 定位逻辑使用。

    关键点（一定要看懂）：
    - prompt **强制包含** `<think> ... </think>` 块（这里为空），这是为了让模型的“输出区域”
      位于 `</think>` 之后。
    - 受限生成（SID trie）逻辑会在生成阶段搜索 `</think>`，并从它之后开始约束 token。

    你可以把最终要生成的内容理解为：

        ... <|im_start|>assistant
        <think>
        (这里可以为空，也可以是 CoT)
        </think>
        \\n<|sid_begin|>...<|sid_end|>
    """
    system_message = "You are a professional recommendation expert who needs to recommend the next possible purchase for users based on their purchase history. Please predict the most likely next product that the user will purchase based on the user's historical purchase information."
    
    chat_prompt = f"""<|im_start|>system
{system_message}<|im_end|>
<|im_start|>user
{user_content}<|im_end|>
<|im_start|>assistant
<think>

</think>
"""
    return chat_prompt


def load_merged_model(model_path, additional_lora_path=None, logger=None):
    """
    加载“已合并模型”和 tokenizer，并可选叠加额外 LoRA。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`load_merged_model(model_path, additional_lora_path, logger)`

    典型调用路径
    ----------
    - `main()` -> `run_evaluation(args)` -> `load_merged_model(args.merged_model_path, ...)`

    被谁调用
    --------
    - `test/test_model_hitrate.py:run_evaluation()`

    调用了谁（关键依赖）
    ------------------
    - Transformers：`AutoTokenizer.from_pretrained` / `AutoModelForCausalLM.from_pretrained`
    - PEFT（可选）：`PeftModel.from_pretrained`（当 additional_lora_path 存在）
    - PyTorch：`.to(device)`（强制上 GPU）

    关键作用
    --------
    - **把 tokenizer 和 model 同时从同一个目录加载**：这对 SID tokenization 与 trie 匹配极其关键。
    - **确保 model 真正在 GPU 上**：避免“看起来有 CUDA 但推理仍在 CPU”的常见坑。

    这里的“merged model”含义：
    - base 模型 + stage1 LoRA merge + stage2 LoRA merge（或其他合并方式）
    - 评测时我们只做推理，因此直接 `AutoModelForCausalLM.from_pretrained(model_path)` 即可

    设备策略（为什么这里写得比较“硬”）：
    - 不使用 `device_map="auto"`，而是显式 `.to(cuda:N)`：
      在某些环境里 device_map 可能导致模型还在 CPU 上，或者分布不符合预期；
      评测时我们更希望“明确地上 GPU”。
    """
    logger.info(f"Loading merged model from: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # 生成任务推荐左 padding（更适合“在末尾续写”）
    
    # 强制上 GPU：不用 `device_map`，而是“直接加载 -> `.to(cuda)`”（更可控、更不容易“还在 CPU”）
    if torch.cuda.is_available():
        device = f"cuda:{torch.cuda.current_device()}"
        logger.info(f"🔧 Forcing model to GPU: {device}")
        
        # 直接加载并搬到 GPU：对单卡推理通常最稳定
        logger.info("Loading model and moving to GPU...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        
        # 强制搬到目标 GPU
        logger.info(f"Moving model to {device}...")
        model = model.to(device)
        logger.info(f"✅ Model moved to GPU")
        
        # 校验：确保参数真的在 cuda 上
        first_param_device = next(model.parameters()).device
        if 'cuda' in str(first_param_device):
            logger.info(f"✅ Confirmed: Model is on {first_param_device}")
        else:
            logger.error(f"❌ Failed: Model is still on {first_param_device}")
            raise RuntimeError("Failed to move model to GPU")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32
        )
    
    logger.info(f"Merged model loaded successfully, tokenizer vocab size: {tokenizer.vocab_size}")
    
    # 调试信息：打印 CUDA 设备信息（排查“跑在 CPU / 用错卡”等问题）
    logger.info(f"🔍 Model device info:")
    logger.info(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"  Current CUDA device: {torch.cuda.current_device()}")
        logger.info(f"  CUDA device count: {torch.cuda.device_count()}")
        logger.info(f"  CUDA device name: {torch.cuda.get_device_name()}")
    
    # 检查模型参数设备（即使未来用了 device_map，也能通过参数 device 判断实际落点）
    if hasattr(model, 'hf_device_map'):
        logger.info(f"  Model device map: {model.hf_device_map}")
        # 再次确认：参数是否真的在 GPU
        first_param = next(model.parameters())
        actual_device = first_param.device
        logger.info(f"  Model parameters actual device: {actual_device}")
        if 'cpu' in str(actual_device):
            logger.error("❌ MODEL IS STILL ON CPU! Need to fix this!")
        else:
            logger.info(f"✅ Model is correctly on GPU: {actual_device}")
    else:
        first_param = next(model.parameters())
        logger.info(f"  Model parameters device: {first_param.device}")
    
    # 可选：在“合并后的模型”之上再叠加一个 LoRA（用于消融/热修复）
    if additional_lora_path and os.path.exists(additional_lora_path):
        logger.info(f"Loading additional LoRA from: {additional_lora_path}")
        try:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, additional_lora_path)
            logger.info("Additional LoRA loaded successfully")
        except Exception as e:
            logger.error(f"Error loading additional LoRA: {e}")
            logger.info("Continuing with merged model only")
    elif additional_lora_path:
        logger.warning(f"Additional LoRA path does not exist: {additional_lora_path}")
        logger.info("Continuing with merged model only")
    
    return model, tokenizer


class ParquetTestDataset(Dataset):
    """
    从 parquet 加载评测样本的 Dataset。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 类：`ParquetTestDataset`

    典型调用路径
    ----------
    - `run_evaluation()` -> `ParquetTestDataset(...)`
    - `run_evaluation()` -> `DataLoader(dataset, ...)`（DataLoader 会进一步调用本类的 `__len__`/`__getitem__`）
    - `run_evaluation()` -> `dataset.get_prefix_allowed_tokens_fn(tokenizer, trie_file)`

    被谁调用
    --------
    - 直接构造：`test/test_model_hitrate.py:run_evaluation()`
    - `__len__`/`__getitem__`：由 `torch.utils.data.DataLoader` 在迭代时调用

    调用了谁（关键依赖）
    ------------------
    - pandas：`pd.read_parquet(...)`（读取数据）
    - `get_prefix_allowed_tokens_fn` 内部：`pickle.load`（读取 trie 文件）

    parquet schema（最低要求）：
    - description: str   # 提示词（prompt）的 user 内容（可能包含历史序列）
    - groundtruth: str   # 真实目标（至少包含 SID）
    - user_id: 可选

    并行评测切分方式（非常重要）：
    - `sample_offset`：跳过前 N 条样本（例如 GPU3 从第 3*N 开始）
    - `sample_num`：只取前 M 条样本（从 offset 后开始算）

    这两个参数配合 `eval_parallel_8gpu.sh` 使用，能做到“8 卡各跑一段互不重叠的子集”。
    """
    
    def __init__(self, parquet_file, sample_num=-1, sample_offset=0, logger=None):
        """
        读取 parquet 并按 offset/sample_num 做切片。

        所在位置
        --------
        - 路径：`test/test_model_hitrate.py`
        - 方法：`ParquetTestDataset.__init__(...)`

        被谁调用
        --------
        - `test/test_model_hitrate.py:run_evaluation()`（创建 dataset）

        调用了谁
        --------
        - `pd.read_parquet(...)`
        - DataFrame 的 `iloc` / `reset_index`（做切片）
        """
        self.logger = logger or logging.getLogger(__name__)
        self.logger.info(f"Loading test data from parquet file: {parquet_file}")
        
        # 读取 parquet（pandas 会把它加载成 DataFrame）
        self.df = pd.read_parquet(parquet_file)
        self.logger.info(f"Loaded {len(self.df)} samples from parquet")
        
        # offset + 截断：用于多 GPU 并行评测的数据切分
        if sample_offset > 0:
            self.df = self.df.iloc[sample_offset:].reset_index(drop=True)
            self.logger.info(f"Applied offset {sample_offset}, remaining samples: {len(self.df)}")
        
        if sample_num > 0 and sample_num < len(self.df):
            self.df = self.df.iloc[:sample_num].reset_index(drop=True)
            self.logger.info(f"Limited to {sample_num} samples for this GPU")
        
        # 期望列：description / groundtruth（user_id 可选）
        required_cols = ['description', 'groundtruth']
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"Required column '{col}' not found in parquet file. Available: {list(self.df.columns)}")
    
    def __len__(self):
        """
        返回样本数量。

        被谁调用
        --------
        - `torch.utils.data.DataLoader`：用于计算迭代长度（例如 tqdm 的 total）

        调用了谁
        --------
        - 只依赖 `len(self.df)`（无外部调用）
        """
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        返回第 idx 条样本（未 tokenize，仍是原始文本）。

        被谁调用
        --------
        - `torch.utils.data.DataLoader` 在迭代时调用

        调用了谁
        --------
        - pandas DataFrame：`self.df.iloc[idx]`
        - `dict.get`：读取可选 user_id

        关键作用
        --------
        - 这里返回的 `input_ids` 字段名有点“迷惑”，它实际是文本（description），
          tokenization 会在 `run_evaluation()` 中真正发生（tokenizer(...)）。
        """
        row = self.df.iloc[idx]
        return {
            'input_ids': row['description'],
            'labels': row['groundtruth'],
            'user_id': row.get('user_id', f'user_{idx}')
        }
    
    def get_prefix_allowed_tokens_fn(self, tokenizer, global_trie_file=None):
        """
        构造 transformers `prefix_allowed_tokens_fn`，用于 **SID 受限生成**。

        所在位置
        --------
        - 路径：`test/test_model_hitrate.py`
        - 方法：`ParquetTestDataset.get_prefix_allowed_tokens_fn(...)`

        典型调用路径
        ----------
        - `run_evaluation()` -> `dataset.get_prefix_allowed_tokens_fn(tokenizer, args.global_trie_file)`
        - 返回的 `prefix_allowed_tokens_fn` 会在 `final_model.generate(...)` 的每一步被调用

        被谁调用
        --------
        - 直接：`test/test_model_hitrate.py:run_evaluation()`
        - 间接：Transformers `generate()`（对返回的回调函数进行高频调用）

        调用了谁（关键依赖）
        ------------------
        - `pickle.load(...)`（加载 exact trie）
        - `tokenizer("</think>", ...)` / `tokenizer.encode("\\n", ...)`（定位分隔符与换行 token）
        - 内部闭包函数：
          - `find_last_sublist(...)`
          - `prefix_allowed_tokens_fn(...)`

        输入：
        - tokenizer：必须与 trie 生成时的 tokenizer 一致
        - global_trie_file：由 `precompute_global_trie.py` 生成的 pickle（trie_type 必须是 exact）

        输出：
        - 一个函数 `prefix_allowed_tokens_fn(batch_id, input_ids)`，返回“下一步允许生成的 token_id 列表”

        受限生成的“心智模型”
        -------------------
        你可以把生成过程拆成两段：

        A) `</think>` 之前：允许模型自由生成（本脚本实际不会生成这段，因为 prompt 已经给定了空 think）
        B) `</think>` 之后：强约束为“换行 + SID token 序列”

        本脚本对 `</think>` 之后的策略非常严格：
        1) 第一个 token 必须是换行 '\\n'（与 `format_chat_prompt` 的模板对齐）
        2) 换行之后，从 SID 的第 0 个 token 开始沿 trie 走：
           - pos=0：通常只允许 `<|sid_begin|>` 的 token_id
           - pos=1..：根据上一个 token_id 决定允许集合
           - 若找不到合法后继：回退到 EOS（结束生成）

        这样做的结果：
        - beam search 的每条 beam 都只能生成 trie 中存在的 SID（exact match）
        - 评测时只需要解析 SID 并做对比，不用处理“垃圾文本”的各种边界情况
        """
        
        if not global_trie_file:
            raise ValueError("Global trie file path must be provided")
        
        if not os.path.exists(global_trie_file):
            raise FileNotFoundError(f"Global trie file not found: {global_trie_file}. Please run precompute_global_trie.py first.")
        
        # 加载预计算的 exact trie（由 precompute_global_trie.py 生成）
        self.logger.info(f"Loading pre-computed exact trie from: {global_trie_file}")
        import pickle
        with open(global_trie_file, 'rb') as f:
            trie_data = pickle.load(f)
        
        # 校验 trie 类型：必须是 exact
        trie_type = trie_data.get('trie_type', None)
        if trie_type != 'exact':
            raise ValueError(f"Expected exact trie file, but got trie_type='{trie_type}'. Please regenerate the trie file.")
        
        # 取出 exact trie 结构与统计信息
        allowed_tokens = trie_data['exact_trie']
        valid_sids = trie_data['valid_sids']
        search_space_size = trie_data.get('search_space_size', 0)
        max_length = trie_data.get('max_length', 0)
        
        self.logger.info(f"Loaded exact trie:")
        self.logger.info(f"  Total unique SIDs: {len(valid_sids)}")
        self.logger.info(f"  Search space size: {search_space_size:,} (exact match only)")
        self.logger.info(f"  Trie depth: {max_length}")
        
        for pos in range(min(6, max_length)):
            num_tokens = len(allowed_tokens.get(pos, {}))
            self.logger.info(f"  Position {pos}: {num_tokens} possible tokens")
        
        # 取出 `</think>` 的 token 序列：用于定位“思考块结束”的位置。
        sep = tokenizer("</think>", add_special_tokens=False)["input_ids"]
        
        def find_last_sublist(lst, sub):
            """
            在 lst 中从后往前查找 sub（子序列）最后一次出现的位置（返回起始下标）。

            被谁调用
            --------
            - 仅在 `prefix_allowed_tokens_fn(...)` 内部被调用（这是一个局部工具函数）
            """
            if not sub:
                return None
            n, m = len(lst), len(sub)
            for start in range(n - m, -1, -1):
                if lst[start:start + m] == sub:
                    return start
            return None
        
        def prefix_allowed_tokens_fn(batch_id, sentence):
            """
            transformers 会在每一步解码时调用这个函数：
            - sentence：当前序列的 token_id（包含 prompt + 已生成部分）

            我们要根据 sentence 的状态返回“下一 token 的允许集合”。

            注意：这个函数会被非常频繁地调用（每步/每 beam），所以逻辑要尽量直接。

            被谁调用（非常关键）
            ------------------
            - Transformers：`model.generate(prefix_allowed_tokens_fn=...)`
              在 beam search 的每一步都会调用，用于“剪枝”非法 token。

            调用了谁（关键依赖）
            ------------------
            - 本方法内部定义的 `find_last_sublist(...)`
            - `tokenizer.get_vocab()` / `tokenizer.encode(...)`
            - exact trie dict：`allowed_tokens[...]`
            """
            sentence = sentence.tolist()
            
            # 1) 找到 `</think>` 在当前序列里的最后一次出现（用于处理 prompt 里可能多次出现的情况）
            pos = find_last_sublist(sentence, sep)
            if pos is None:
                # 还没到 `</think>` 之后：不做约束（允许任意 token）
                return list(tokenizer.get_vocab().values())
            
            # 2) 切出 `</think>` 之后“已经生成”的部分
            pos_after_sep = pos + len(sep)
            generated_after_sep = sentence[pos_after_sep:]
            
            # 3) 计算“生成到哪一步”
            current_pos = len(generated_after_sep)
            # 此时 generated_after_sep 包含：
            # - 第 0 个 token：我们强制为换行 '\n'
            # - 第 1..：SID token 序列（<|sid_begin|> ... <|sid_end|>）
            #
            # current_pos 表示“已经生成了多少个 token”（不包含 prompt 部分）。
            
            # 4) 处理 `</think>` 后的“换行 + SID”输出协议
            if current_pos == 0:
                # `</think>` 后的第一个 token 必须是换行：让输出与模板/解析逻辑严格对齐
                newline_tokens = tokenizer.encode('\n', add_special_tokens=False)
                return newline_tokens
            else:
                # 换行之后：开始对 SID token 序列做 exact trie 约束
                sid_pos = current_pos - 1
                # sid_pos 是“已经生成的 SID token 数量”：
                # - sid_pos=0：说明刚生成完换行，下一步应该生成 SID 的第 0 个 token（通常是 <|sid_begin|>）
                # - sid_pos=1：说明 SID 的第 0 个 token 已经生成，下一步要生成第 1 个 token
                
                # 5) 在 exact trie 上查“下一步允许集合”
                if sid_pos == 0:
                    # SID 的第一个 token（pos=0）通常就是 `<|sid_begin|>` 的 token_id
                    if 0 in allowed_tokens:
                        allowed = list(allowed_tokens[0].keys())
                        return allowed
                    else:
                        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
                        return [eos_id]
                else:
                    # 其余位置：用“上一位置的 token”去 trie 里查后继集合
                    if len(generated_after_sep) > sid_pos:
                        # 已生成的 SID token 里，“最后一个 token”是 generated_after_sep[sid_pos]
                        # 它对应 trie 的位置 prev_pos = sid_pos - 1：
                        #   - sid_pos=1 => prev_pos=0（用第 0 个 SID token 查下一步允许集合）
                        prev_token = generated_after_sep[sid_pos]
                        prev_pos = sid_pos - 1
                        
                        if prev_pos in allowed_tokens and prev_token in allowed_tokens[prev_pos]:
                            allowed = allowed_tokens[prev_pos][prev_token]
                            return allowed
                    
                    # 没有合法后继：回退到 EOS（尽快结束），避免生成出“半截 SID”
                    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
                    return [eos_id]
        
        return prefix_allowed_tokens_fn


class TestCollator:
    """
    DataLoader 的 collate_fn：把 Dataset 返回的 dict 列表拼成 batch。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 类：`TestCollator`

    典型调用路径
    ----------
    - `run_evaluation()` -> `collator = TestCollator(args, tokenizer)`
    - `run_evaluation()` -> `DataLoader(..., collate_fn=collator, ...)`
    - DataLoader 在取到若干条样本后会回调 `collator.__call__(batch)`

    被谁调用
    --------
    - `TestCollator.__init__`：`test/test_model_hitrate.py:run_evaluation()`
    - `TestCollator.__call__`：`torch.utils.data.DataLoader` 在迭代时调用

    调用了谁
    --------
    - `format_chat_prompt(...)`（把 description 变成完整 prompt）

    这里做的事情很“轻”：
    - 把每条样本的 `description` 通过 `format_chat_prompt` 包装成完整 prompt
    - 把 `groundtruth` 收集到 targets

    为什么不在 Dataset 里直接做 prompt？
    - Dataset 负责“读取数据”；Collator 负责“按 batch 组装模型输入”，职责更清晰。
    - 某些情况下 prompt 模板会变，放在 collator 更便于切换。
    """
    
    def __init__(self, args, tokenizer):
        """
        保存 args/tokenizer，并设置 padding_side。

        被谁调用
        --------
        - `test/test_model_hitrate.py:run_evaluation()`
        """
        self.args = args
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = 0
        self.tokenizer.padding_side = "left"

    def __call__(self, batch):
        """
        把一个“样本 dict 列表”转换为模型输入 batch。

        被谁调用
        --------
        - `torch.utils.data.DataLoader`（迭代时自动调用）

        调用了谁
        --------
        - `format_chat_prompt(...)`：将每条 description 拼成 chat prompt

        返回字段
        --------
        - inputs: List[str]（prompt 文本）
        - targets: List[str]（groundtruth 原始字符串，后续会抽取 SID）
        """
        batch_prompts = []
        targets = [d["labels"] for d in batch]
        
        for d in batch:
            message = d["input_ids"]
            # 把 description 包装成 chat prompt
            prompt_text = format_chat_prompt(message)
            batch_prompts.append(prompt_text)
        
        return {
            "inputs": batch_prompts,
            "targets": targets
        }


def extract_sid_from_text(text):
    """
    从任意字符串中抽取一个 SID（若存在）。

    评测时我们关心的是“模型输出的 SID 是否等于 groundtruth 的 SID”。
    但模型输出字符串里可能包含：
    - 完整 prompt（decode 时 skip_special_tokens=False）
    - `</think>` 前后的残留 token
    - 多余空格/换行
    所以这里用正则稳定抽取。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`extract_sid_from_text(text)`

    被谁调用（项目内）
    ----------------
    - `extract_assistant_response(...)`（从完整 decode 文本里提取 SID）
    - `get_topk_results(...)`（对候选与 target 都做 SID 抽取）
    - `ParquetTestDataset.__init__`/`precompute_global_trie.py` 中也有同名逻辑（但不是同一个函数）

    调用了谁
    --------
    - Python `re.search(...)`
    """
    import re
    # SID 正则：<|sid_begin|><s_a_X><s_b_X><s_c_X><s_d_X><|sid_end|>
    sid_pattern = r'<\|sid_begin\|><s_a_\d+><s_b_\d+><s_c_\d+><s_d_\d+><\|sid_end\|>'
    match = re.search(sid_pattern, text)
    if match:
        return match.group(0)
    return text.strip()

def extract_all_sids_from_text(text):
    """
    从文本中抽取所有 SID（用于调试/分析；评测主流程通常只需要第一个）。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`extract_all_sids_from_text(text)`

    被谁调用
    --------
    - 当前文件内：主要用于潜在的分析/扩展（主评测流程不依赖它）

    调用了谁
    --------
    - Python `re.findall(...)`
    """
    import re
    # SID 正则：<|sid_begin|><s_a_X><s_b_X><s_c_X><s_d_X><|sid_end|>
    sid_pattern = r'<\|sid_begin\|><s_a_\d+><s_b_\d+><s_c_\d+><s_d_\d+><\|sid_end\|>'
    matches = re.findall(sid_pattern, text)
    return matches

def get_topk_results(predictions, scores, targets, k, all_items=None):
    """
    把 beam search 生成结果转换为“是否命中”的 0/1 序列。

    输入形状（非常重要）：
    - predictions: List[str]，长度 = B * k
      其中每个样本会有 k 条候选（beam），按顺序平铺在一个 list 里：
        sample0: [cand0..cand(k-1)]
        sample1: [cand0..cand(k-1)]
        ...
    - scores: List[float]，长度同 predictions，一一对应
    - targets: List[str]，长度 = B

    输出：
    - results: List[List[int]]，长度 = B
      每个内部 list 长度 = k，按 score 从高到低排序后，
      命中 target 的位置标记为 1，其余为 0。

    这样后续 hit@K / ndcg@K 就可以只在 0/1 序列上计算。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`get_topk_results(predictions, scores, targets, k, all_items)`

    典型调用路径
    ----------
    - `run_evaluation()`（生成 decoded + scores）-> `get_topk_results(...)`
      -> `get_metrics_results(...)` -> `hit_k/ndcg_k`

    被谁调用
    --------
    - `test/test_model_hitrate.py:run_evaluation()`

    调用了谁
    --------
    - `extract_sid_from_text(...)`（对候选/target 做统一抽取）
    - Python `sorted(...)`（按 scores 排序）
    """
    results = []
    B = len(targets)
    predictions = [_.split("</think>")[-1] for _ in predictions]
    predictions = [_.strip().replace(" ", "") for _ in predictions]
    
    # 只保留“结构化答案 SID”，把 prompt/think 等前缀去掉，避免比较时被噪声干扰
    predictions = [extract_sid_from_text(pred) for pred in predictions]
    
    if all_items is not None:
        for i, seq in enumerate(predictions):
            if seq not in all_items:
                scores[i] = -1000
    
    for b in range(B):
        batch_seqs = predictions[b * k: (b + 1) * k]
        batch_scores = scores[b * k: (b + 1) * k]
        
        pairs = [(seq, score) for seq, score in zip(batch_seqs, batch_scores)]
        sorted_pairs = sorted(pairs, key=lambda x: x[1], reverse=True)
        
        # target 同样只抽取 SID（保证两边比较的是同一类东西）
        target_item = extract_sid_from_text(targets[b])
        
        one_results = []
        for pred_seq, pred_score in sorted_pairs:
            if pred_seq == target_item:
                one_results.append(1)
            else:
                one_results.append(0)
        
        results.append(one_results)
    
    return results


def hit_k(topk_results, k):
    """
    hit@k：Top-k 里只要出现过一次命中就算命中。

    形式化定义：
    - 对每个样本 i，若 max(results[i][:k]) == 1，则记为 hit_i=1，否则 hit_i=0
    - 返回平均值 sum(hit_i)/N

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`hit_k(topk_results, k)`

    被谁调用
    --------
    - `get_metrics_results(...)`

    调用了谁
    --------
    - 只做 list 运算（无外部依赖）
    """
    hit = 0.0
    for row in topk_results:
        if len(row) >= k and max(row[:k]) == 1:
            hit += 1
    return hit / len(topk_results)


def ndcg_k(topk_results, k):
    """
    ndcg@k：考虑命中的“排名位置”，越靠前奖励越大。

    这里用的简化形式：
    - 只有一个正例（groundtruth），所以 IDCG 恒等于 rank=1 的 DCG：
        IDCG = 1 / log2(1+1) = 1
    - 若命中发生在位置 r（0-based），则：
        DCG = 1 / log2((r+1) + 1) = 1/log2(r+2)
    - 没命中则 DCG=0

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`ndcg_k(topk_results, k)`

    被谁调用
    --------
    - `get_metrics_results(...)`

    调用了谁
    --------
    - NumPy：`np.log2(...)`
    """
    ndcg = 0.0
    for row in topk_results:
        dcg = 0.0
        for i in range(min(k, len(row))):
            if row[i] == 1:
                dcg += 1.0 / np.log2(i + 2)
        idcg = 1.0 / np.log2(2)  # 最理想情况：命中出现在第 1 位（rank=1）
        ndcg += dcg / idcg
    return ndcg / len(topk_results)


def get_metrics_results(topk_results, metrics):
    """
    按字符串列表（例如 `['hit@1','ndcg@10']`）批量计算指标并返回 dict。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`get_metrics_results(topk_results, metrics)`

    被谁调用
    --------
    - `run_evaluation()`（阶段性打印与最终打印都会调用）

    调用了谁
    --------
    - `hit_k(...)`
    - `ndcg_k(...)`
    """
    res = {}
    for m in metrics:
        if m.lower().startswith("hit"):
            k = int(m.split("@")[1])
            res[m] = hit_k(topk_results, k)
        elif m.lower().startswith("ndcg"):
            k = int(m.split("@")[1])
            res[m] = ndcg_k(topk_results, k)
        else:
            raise NotImplementedError(f"Metric {m} not implemented")
    
    return res


def extract_assistant_response(generated_text):
    """
    从 decode 出来的完整文本里提取“assistant 最终答案”（SID）。

    decode 时我们设置了 skip_special_tokens=False，因此 generated_text 可能包含：
    - system/user/assistant 的 chat 模板 token
    - `<think>...</think>`
    - 以及真正的 SID 输出

    为了稳健：
    1) 优先找 `</think>` 之后的片段
    2) 再尝试 `<|im_start|>assistant` 块
    3) 最后回退到整段文本

    不论哪条路径，最终都用 `extract_sid_from_text` 抽取 SID。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`extract_assistant_response(generated_text)`

    被谁调用
    --------
    - `run_evaluation()`（仅当 `--print_generations` 开启，用于把候选解析成人可读的 SID）

    调用了谁
    --------
    - `extract_sid_from_text(...)`
    """
    # 优先：抽取 `</think>` 之后的内容（我们约定 SID 一定出现在这里）
    if "</think>" in generated_text:
        response_part = generated_text.split("</think>")[-1].strip()
        # 再用正则把 SID 抠出来（忽略其它杂质）
        return extract_sid_from_text(response_part)
    
    # 回退：按 chat 模板的 assistant 区块提取
    if "<|im_start|>assistant" in generated_text:
        parts = generated_text.split("<|im_start|>assistant")
        if len(parts) > 1:
            assistant_response = parts[1]
            if "<|im_end|>" in assistant_response:
                assistant_response = assistant_response.split("<|im_end|>")[0]
            # 仍然只取 SID
            return extract_sid_from_text(assistant_response.strip())
    
    # 最后回退：从整段文本里直接找 SID
    return extract_sid_from_text(generated_text)


def run_evaluation(args):
    """
    评测主流程（建议按编号阅读，记忆会更牢）：

    1) set_seed：固定随机性
    2) setup_logging：把所有输出写到日志
    3) load_merged_model：加载模型+tokenizer，确保上 GPU
    4) ParquetTestDataset：读取 parquet，并按 offset/num 切片
    5) get_prefix_allowed_tokens_fn：加载 exact trie，构造受限生成函数
    6) DataLoader：按 batch 读取样本（默认 batch_size=1/4）
    7) generate：
       - 跳过 Think（think=""）
       - 用 beam search 直接生成 SID（受 trie 约束）
       - OOM 时自动降低 num_beams
    8) 解析候选 -> topk_results -> 累积 -> 计算指标
    9) 输出最终 hit/ndcg

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`run_evaluation(args)`

    典型调用路径（项目内“最外层入口”）
    -------------------------------
    - `test/eval_parallel_8gpu.sh` -> `python3 test_model_hitrate.py ...` -> `main()` -> `run_evaluation(args)`
    - 或手动运行脚本：`python3 test/test_model_hitrate.py ...` -> `main()` -> `run_evaluation(args)`

    被谁调用
    --------
    - `test/test_model_hitrate.py:main()`

    调用了谁（项目内）
    ----------------
    - `set_seed(...)`
    - `setup_logging(...)`
    - `load_merged_model(...)`
    - `ParquetTestDataset(...)` / `ParquetTestDataset.get_prefix_allowed_tokens_fn(...)`
    - `TestCollator(...)`
    - `get_topk_results(...)`
    - `get_metrics_results(...)`（阶段性与最终）

    调用了谁（关键外部依赖）
    ----------------------
    - PyTorch：`DataLoader` / `torch.no_grad`
    - Transformers：`model.generate(...)`（并将 prefix_allowed_tokens_fn 注入 constrained decoding）
    - tqdm：`tqdm(...)`（进度条）
    """
    set_seed(args.seed)
    logger = setup_logging(args.log_file)
    logger.info(f"🚀 Starting Two-stage Model Hit Rate Evaluation [GPU {args.gpu_id}]")
    logger.info(f"Args: {vars(args)}")
    
    # 1) 加载模型（merged）与 tokenizer
    logger.info("=" * 60)
    logger.info("Loading merged model...")
    final_model, tokenizer = load_merged_model(
        args.merged_model_path, 
        args.additional_lora_path, 
        logger
    )
    final_model.eval()
    
    # 2) 加载测试集 + 构造 trie 约束函数
    logger.info("📊 Loading test dataset...")
    if not os.path.exists(args.test_parquet_file):
        raise FileNotFoundError(f"Parquet file not found: {args.test_parquet_file}")
    
    test_dataset = ParquetTestDataset(args.test_parquet_file, args.sample_num, args.sample_offset, logger)
    prefix_allowed_tokens_fn = test_dataset.get_prefix_allowed_tokens_fn(tokenizer, args.global_trie_file)
    logger.info(f"Using parquet file: {args.test_parquet_file}")
    if args.global_trie_file:
        logger.info(f"✅ Global trie file: {args.global_trie_file}")
    logger.info("✅ SID constrained generation enabled")
    
    collator = TestCollator(args, tokenizer)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        collate_fn=collator,
        shuffle=False,
        num_workers=0,  # 兼容性优先：某些环境多进程 DataLoader 容易出问题
        pin_memory=True
    )
    
    logger.info(f"📈 Test data size: {len(test_dataset)}")
    
    # 3) 开始评测主循环
    metrics = args.metrics.split(",")
    all_topk_results = []  # 累积所有样本的topk结果
    total = 0
    
    logger.info("🚀 Starting evaluation...")
    
    import time
    start_time = time.time()
    
    with torch.no_grad():
        progress_bar = tqdm(test_loader, desc="Testing")
        for step, batch in enumerate(progress_bar):
            inputs_texts = batch["inputs"]
            targets = batch["targets"]
            bs = len(targets)
            
            # 计算进度信息：便于长评测时估算剩余时间
            current_step = step + 1
            total_steps = len(test_loader)
            elapsed = time.time() - start_time
            if current_step > 0:
                avg_time = elapsed / current_step
                remaining_time = avg_time * (total_steps - current_step)
                
                # 时间格式化：mm:ss
                elapsed_str = f"{int(elapsed//60):02d}:{int(elapsed%60):02d}"
                remaining_str = f"{int(remaining_time//60):02d}:{int(remaining_time%60):02d}"
                
                # 纯文本进度条（写入日志，便于 8 卡并行时离线查看）
                progress_pct = current_step / total_steps
                bar_length = 10
                filled = int(progress_pct * bar_length)
                bar = '█' * filled + '░' * (bar_length - filled)
                
                progress_info = f"Testing: {progress_pct*100:3.0f}%|{bar}| {current_step}/{total_steps} [{elapsed_str}<{remaining_str}, {avg_time:.2f}s/it]"
                logger.info(progress_info)
            
            # === 跳过 CoT 思考阶段：直接生成 SID ===
            # 这一步是“兼容 CoT 模板，但不做 CoT”的关键：
            # - prompt 里仍然包含 <think>...</think>
            # - 但 think 内容为空，模型会在 </think> 后直接生成 SID
            think_texts = [""] * bs
            logger.info(f"🚀 Skipping CoT Think stage - generating SID directly for batch {step}...")

            # === 直接生成 SID（无 CoT；也不额外加 "Response:" 前缀）===
            # prompt 本身就以 `</think>\n` 结束，后续约束逻辑会从这里开始限制输出为 SID
            response_inputs_texts = inputs_texts
            
            # 编码（tokenize）：把 prompt 转成 input_ids（左 padding 以配合“续写式生成”）
            enc = tokenizer(
                response_inputs_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=tokenizer.model_max_length
            )
            enc = {k: v.to(final_model.device) for k, v in enc.items()}
            
            # 调试：确认 tensor 和模型都在同一张 GPU 上（避免“模型在 CPU 导致巨慢/报错”）
            logger.info(f"🔍 Response stage device info:")
            logger.info(f"  Input tensor device: {enc['input_ids'].device}")
            logger.info(f"  Model device: {next(final_model.parameters()).device}")
            
            # 束搜索（beam search）：若 OOM，则自动逐步降低 beam（直到 1）
            num_beams = args.num_beams
            while True:
                try:
                    generate_kwargs = {
                        "input_ids": enc["input_ids"],
                        "attention_mask": enc.get("attention_mask", None),
                        "max_new_tokens": args.max_new_tokens,
                        "num_beams": num_beams,
                        "num_return_sequences": num_beams,
                        "output_scores": True,
                        "return_dict_in_generate": True,
                        "early_stopping": True,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                    }
                    
                    # 加入 SID 受限生成（exact trie）
                    if prefix_allowed_tokens_fn is not None:
                        generate_kwargs["prefix_allowed_tokens_fn"] = prefix_allowed_tokens_fn
                    
                    output = final_model.generate(**generate_kwargs)
                    break
                except RuntimeError as e:
                    err = str(e).lower()
                    if "out of memory" in err or "cuda" in err:
                        logger.warning(f"CUDA OOM with beam={num_beams}. Reducing beam size.")
                        num_beams -= 1
                        if num_beams < 1:
                            raise RuntimeError("Beam search OOM even with beam=1") from e
                        torch.cuda.empty_cache()
                    else:
                        raise
            
            # 解码（decode）：把生成的 token 序列还原成字符串（保留特殊 token，便于后续解析 SID）
            output_ids = output["sequences"]
            scores = output.get("sequences_scores", None)
            decoded = tokenizer.batch_decode(
                output_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            
            # 分数处理：sequences_scores 是每条 beam 的对数概率（越大越好）
            if scores is not None:
                if hasattr(scores, 'detach'):
                    scores_list = [float(s) for s in scores.detach().cpu().tolist()]
                else:
                    scores_list = [float(s) for s in scores]
            else:
                scores_list = [0.0] * len(decoded)
            
            # 可选：把每个样本的候选（含 score）写到日志，便于人工抽查（spot-check）
            if args.print_generations:
                for i in range(bs):
                    start = i * num_beams
                    end = start + num_beams
                    cands = decoded[start:end]
                    cand_scores = scores_list[start:end]
                    
                    logger.info(f"----- SAMPLE {step*bs + i} -----")
                    if args.enable_cot and think_texts[i]:
                        logger.info(f"THINK: {think_texts[i]}")
                    
                    # 打印完整 prompt（非常长；只建议在小样本调试时开启）
                    logger.info(f"PROMPT: {inputs_texts[i]}")
                    
                    logger.info("RESPONSE_CANDIDATES:")
                    for j, (c, sc) in enumerate(zip(cands, cand_scores)):
                        response = extract_assistant_response(c)
                        logger.info(f"  Rank {j+1}: score={sc:.4f} → {response}")
                    logger.info(f"TARGET: {targets[i]}")
                    logger.info("-" * 50)
            
            # 计算 top-k 命中序列（0/1），由于 exact trie 已经约束搜索空间，这里不再做额外过滤
            topk_res = get_topk_results(
                decoded, scores_list, 
                targets, num_beams,
                all_items=None
            )
            
            # 累积所有样本的结果：后面统一计算全量指标
            all_topk_results.extend(topk_res)
            total += bs
            
            # 每 50 step 打一次“阶段性指标”，方便观察评测是否正常推进
            if (step + 1) % 50 == 0:
                # 用当前累积结果计算一次临时指标（不是最终指标）
                temp_metrics_results = get_metrics_results(all_topk_results, metrics)
                logger.info("=" * 50)
                logger.info(f"📊 PROGRESS REPORT - Step {step+1}/{len(test_loader)}")
                logger.info(f"💾 Processed samples: {total}")
                logger.info("📈 Current Metrics:")
                for metric, value in temp_metrics_results.items():
                    logger.info(f"  {metric:>10}: {value:.4f}")
                logger.info("=" * 50)
    
    # 4) 最终指标：在全量累积结果上统一计算
    final_metrics_results = get_metrics_results(all_topk_results, metrics)
    
    logger.info("=" * 60)
    logger.info("🎯 Final Hit Rate Results:")
    logger.info("=" * 60)
    for metric, value in final_metrics_results.items():
        logger.info(f"{metric:>10}: {value:.4f}")
    logger.info("=" * 60)
    
    # 5) 打印评测摘要（便于 8 卡汇总脚本解析）
    logger.info("\n📊 Test Summary:")
    logger.info(f"Merged model: {args.merged_model_path}")
    if args.additional_lora_path:
        logger.info(f"Additional LoRA: {args.additional_lora_path}")
    logger.info(f"Parquet file: {args.test_parquet_file}")
    logger.info(f"Total samples: {total}")
    logger.info(f"Batch size: {args.test_batch_size}")
    logger.info(f"Beam size: {args.num_beams}")
    logger.info(f"CoT enabled: {args.enable_cot}")
    if args.enable_cot:
        logger.info(f"Think max tokens: {args.think_max_tokens}")
    
    logger.info("\n✅ Evaluation completed successfully!")
    
    return final_metrics_results


def main():
    """
    脚本入口函数（main）。

    所在位置
    --------
    - 路径：`test/test_model_hitrate.py`
    - 函数：`main()`

    被谁调用
    --------
    - Python 解释器：当执行 `python3 test/test_model_hitrate.py ...` 时进入
    - `test/eval_parallel_8gpu.sh`：通过命令行启动该脚本，从而间接触发 main

    调用了谁
    --------
    - `parse_args()`
    - `run_evaluation(args)`
    """
    args = parse_args()
    
    try:
        results = run_evaluation(args)
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
