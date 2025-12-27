#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_model_hitrate_cot.py
========================

一句话概括
----------
这是一个“CoT（Chain-of-Thought）增强”的离线评测脚本：对每个样本先生成多条 Think（思考）
文本，再在 `</think>` 之后用 **SID trie 受限 beam search** 生成候选 SID，最后计算 hit@K / ndcg@K。

为什么要分两阶段？
---------------
你可以把它理解为：

    Stage 1（Think）：让模型“用自然语言/推理”生成若干条思考轨迹（采样 do_sample）
    Stage 2（SID）：把思考轨迹塞回 prompt 的 <think> 块里，然后强约束生成 SID（beam + trie）

这样做的直觉：
- Think 阶段提供“隐式的偏好/推理线索”（例如从历史里总结用户偏好）
- SID 阶段只负责输出结构化答案，避免自然语言干扰评测

与非 CoT 脚本的关键区别
----------------------
`test/test_model_hitrate.py`：Think 为空，直接生成 SID。
`test/test_model_hitrate_cot.py`：Think 先采样 N 条，每条 Think 再生成 M 条 SID beam。

所以候选总数（每个样本）是：

    N = num_thinking_samples
    M = num_beams_per_sample
    total_candidates = N * M

但为了让指标和常见 Top-10 对齐，脚本会对 SID 去重后取 Top-10（不足则补齐）。

输入数据（parquet）
------------------
`--test_parquet_file` 至少需要两列：
- `description`
- `groundtruth`

输出
----
- 日志文件（`--log_file`）
-（可选）`--print_generations` 会打印部分 think 和 Top-10 SID 候选（用于人工检查）

并行评测（8 卡）
--------------
推荐使用 `test/eval_parallel_8gpu_cot.sh`，它会自动：
1) 预计算 exact trie（若不存在）
2) 用 sample_offset 切分 8 份并行跑
3) 汇总日志并输出平均指标

重要坑点
--------
- `--global_trie_file` 必须来自 `test/precompute_global_trie.py` 且 trie_type 为 exact。
- trie/tokenizer 必须一致（同一个 model_path），否则受限生成会失效或直接被 EOS 锁死。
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


def extract_all_sids_from_text(text):
    """
    从文本中抽取所有 SID（通常用于从 description 里提取历史购买序列）。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`extract_all_sids_from_text(text)`

    被谁调用（项目内）
    ----------------
    - 当前脚本主评测链路（`run_evaluation`）并不依赖它（它更像工具函数/扩展位）。
    - 你如果想做“历史 SID 统计/过滤/调试”，可以在 `run_evaluation` 里引入它。

    调用了谁
    --------
    - Python：`re.findall(...)`
    """
    sid_pattern = r'<\|sid_begin\|><s_a_\d+><s_b_\d+><s_c_\d+><s_d_\d+><\|sid_end\|>'
    matches = re.findall(sid_pattern, text)
    return matches


def extract_sid_from_text(text):
    """
    从文本中抽取第一个 SID；若不存在则返回 strip 后的原文本。

    评测时我们最终只比较 SID，所以无论模型输出含不含模板 token，都用这个函数“强行抽取”。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`extract_sid_from_text(text)`

    被谁调用（项目内）
    ----------------
    - `process_unique_top10_candidates(...)`（去重 Top-10 时把候选文本抽成 SID）
    - `get_topk_results(...)`（对候选与 target 都做 SID 抽取，保证比较同一对象）
    - `run_evaluation()` 的日志打印（打印候选时会抽取 SID 以便阅读）

    调用了谁
    --------
    - Python：`re.search(...)`
    """
    sid_pattern = r'<\|sid_begin\|><s_a_\d+><s_b_\d+><s_c_\d+><s_d_\d+><\|sid_end\|>'
    match = re.search(sid_pattern, text)
    if match:
        return match.group(0)
    return text.strip()


def parse_args():
    """
    参数解析。

    记忆方式（把参数按“阶段”分组）：
    - 数据切分：sample_num / sample_offset（并行评测必用）
    - Think 阶段（采样）：think_max_tokens / think_temperature / think_top_p / num_thinking_samples
    - SID 阶段（beam+约束）：sid_max_tokens / num_beams_per_sample / global_trie_file
    - 指标与日志：metrics / log_file / print_generations

    注意：
    - `--num_beams` 在本脚本里不是核心参数（主要用 `--num_beams_per_sample`）。
      保留它更多是为了和其他脚本参数接口一致。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`parse_args()`

    典型调用路径（从外部入口到这里）
    -----------------------------
    - `test/eval_parallel_8gpu_cot.sh` -> `python3 test_model_hitrate_cot.py ...` -> `main()` -> `parse_args()`
    - 手动运行：`python3 test/test_model_hitrate_cot.py ...` -> `main()` -> `parse_args()`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:main()`

    调用了谁（关键依赖）
    ------------------
    - `argparse.ArgumentParser(...)`
    - `parser.add_argument(...)`
    """
    parser = argparse.ArgumentParser(description="Optimized CoT Model Hit Rate Test")

    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    parser.add_argument("--merged_model_path", type=str,
                        default="../train/results/ReasoningActivation/epoch_2/checkpoint-125",
                        help="Merged model path")
    parser.add_argument("--additional_lora_path", type=str, default=None,
                        help="Optional additional LoRA path")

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

    parser.add_argument("--think_max_tokens", type=int, default=128,
                        help="max new tokens for thinking stage")
    parser.add_argument("--sid_max_tokens", type=int, default=20,
                        help="max new tokens for SID generation stage")

    parser.add_argument("--think_temperature", type=float, default=0.8, 
                        help="temperature for CoT thinking generation")
    parser.add_argument("--think_top_p", type=float, default=0.95, 
                        help="top_p for CoT thinking generation")

    parser.add_argument("--sid_temperature", type=float, default=0.6, 
                        help="temperature for SID generation")
    parser.add_argument("--sid_top_p", type=float, default=0.9, 
                        help="top_p for SID generation")
    parser.add_argument("--num_thinking_samples", type=int, default=4,
                        help="number of thinking samples to generate")
    parser.add_argument("--num_beams_per_sample", type=int, default=4,
                        help="number of beams for each thinking sample")

    parser.add_argument("--print_generations", action="store_true", default=False,
                        help="print prompts, think, and response candidates")
    parser.add_argument("--log_file", type=str,
                        default="./logs/cot_optimized_test.log",
                        help="all output log file path")
    parser.add_argument("--global_trie_file", type=str, default=None,
                        help="Pre-computed global trie file for parallel evaluation")
    
    return parser.parse_args()


def set_seed(seed):
    """
    固定随机种子，尽量保证可复现。

    但要接受一个现实：
    - Think 阶段启用了采样（do_sample=True），即使同 seed，不同硬件/并行方式也可能有轻微差异；
      这属于“生成模型评测的正常波动”。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`set_seed(seed)`

    典型调用路径
    ----------
    - `main()` -> `run_evaluation(args)` -> `set_seed(args.seed)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:run_evaluation()`

    调用了谁（关键依赖）
    ------------------
    - Python：`random.seed`
    - NumPy：`numpy.random.seed`
    - PyTorch：`torch.manual_seed` / `torch.cuda.manual_seed_all`
    - cuDNN：`torch.backends.cudnn.*`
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
    把评测过程写入文件日志，方便 8-GPU 脚本做汇总解析。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`setup_logging(log_file)`

    典型调用路径
    ----------
    - `main()` -> `run_evaluation(args)` -> `setup_logging(args.log_file)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:run_evaluation()`

    调用了谁
    --------
    - `os.makedirs(...)`
    - `logging.getLogger(...)` / `logging.FileHandler(...)` / `logging.Formatter(...)`
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logger = logging.getLogger('cot_test')
    logger.setLevel(logging.DEBUG)
    
    if logger.handlers:
        logger.handlers.clear()
    
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s')
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    
    return logger


def format_chat_prompt_think_stage(user_content):
    """
    Think 阶段的 prompt：只到 `<|im_start|>assistant` 为止，不强行插入 `<think>`。

    为什么不插？
    - Think 阶段目标是生成“推理文本”，我们期望模型自己产出 `<think>...</think>` 或直接输出思考；
      后续再由 `extract_thinking_content` 把思考部分抽出来。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`format_chat_prompt_think_stage(user_content)`

    典型调用路径
    ----------
    - `run_evaluation()` -> `batch_generate_thinking_optimized(...)` -> `format_chat_prompt_think_stage(...)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:batch_generate_thinking_optimized()`

    调用了谁
    --------
    - 不调用项目内其它函数（纯字符串模板）
    """
    system_message = "You are a professional recommendation expert who needs to recommend the next possible purchase for users based on their purchase history. Please predict the most likely next product that the user will purchase based on the user's historical purchase information."
    
    chat_prompt = f"""<|im_start|>system
{system_message}<|im_end|>
<|im_start|>user
{user_content}<|im_end|>
<|im_start|>assistant
"""
    return chat_prompt


def extract_thinking_content(generated_text, user_content):
    """
    从 Think 阶段的输出里抽取真正的“思考文本”。

    这里的策略是“尽力而为”（heuristic）：
    1) 如果输出包含 `<think>`，则优先抽取 `<think>` 与 `</think>` 之间的内容；
    2) 为了减少 prompt 残留干扰，会尝试先按 user_content 切分，仅保留 assistant 部分；
    3) 若没有 `<think>`，返回空字符串。

    为什么允许返回空？
    - 某些模型/设置可能不会显式输出 `<think>` 标签；
    - 即使思考为空，SID 阶段仍可运行（等价于非 CoT 评测）。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`extract_thinking_content(generated_text, user_content)`

    典型调用路径
    ----------
    - `run_evaluation()` -> `batch_generate_thinking_optimized(...)` -> `extract_thinking_content(...)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:batch_generate_thinking_optimized()`

    调用了谁
    --------
    - 仅做字符串处理（split/查找），无外部依赖
    """
    # 在输出中查找 `<think>` 片段（我们只关心“思考内容”，不关心最终 SID）
    if "<think>" in generated_text:
        # 尽量把 prompt 残留切掉：优先用 user_content 做切分，只保留 assistant 生成的部分
        if user_content in generated_text:
            assistant_part = generated_text.split(user_content)[-1]
        else:
            assistant_part = generated_text
        
        # 抽取 `<think> ... </think>` 中间的内容
        if "<think>" in assistant_part:
            think_part = assistant_part.split("<think>")[-1]
            # 截断到 `</think>` 之前，避免混入后续生成的其它内容
            if "</think>" in think_part:
                think_part = think_part.split("</think>")[0]
            return think_part.strip()
    
    return ""


def format_chat_prompt_sid_stage(user_content, thinking_content):
    """
    SID 阶段的 prompt：强制包含 `<think> ... </think>`，并把上一阶段抽取的 thinking_content 填进去。

    关键点：
    - prompt 以 `</think>\\n` 结束（注意结尾换行），这与 CoT 版的 prefix_allowed_tokens_fn
      里使用的分隔符 `</think>\\n` 必须严格一致，否则约束会找不到分隔符。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`format_chat_prompt_sid_stage(user_content, thinking_content)`

    典型调用路径
    ----------
    - `run_evaluation()` -> `generate_sid_standard(...)` -> `format_chat_prompt_sid_stage(...)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:generate_sid_standard()`

    调用了谁
    --------
    - 不调用项目内其它函数（纯字符串模板）
    """
    system_message = "You are a professional recommendation expert who needs to recommend the next possible purchase for users based on their purchase history. Please predict the most likely next product that the user will purchase based on the user's historical purchase information."
    
    chat_prompt = f"""<|im_start|>system
{system_message}<|im_end|>
<|im_start|>user
{user_content}<|im_end|>
<|im_start|>assistant
<think>
{thinking_content}
</think>
"""
    return chat_prompt


def load_merged_model(model_path, additional_lora_path=None, logger=None):
    """
    加载模型+tokenizer，并显式把模型搬到当前 CUDA device（避免模型落在 CPU）。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`load_merged_model(model_path, additional_lora_path, logger)`

    典型调用路径
    ----------
    - `main()` -> `run_evaluation(args)` -> `load_merged_model(args.merged_model_path, ...)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:run_evaluation()`

    调用了谁（关键依赖）
    ------------------
    - Transformers：`AutoTokenizer.from_pretrained` / `AutoModelForCausalLM.from_pretrained`
    - PyTorch：`.to(device)`（强制上 GPU）
    - PEFT（可选）：`PeftModel.from_pretrained`（当 additional_lora_path 存在）

    关键作用（贯穿整个评测）
    --------------------
    - tokenizer：决定 SID 字符串如何切分成 token_id（必须与 trie 生成时一致）
    - model：负责 Think 阶段采样生成 + SID 阶段束搜索生成
    """
    logger.info(f"Loading merged model from: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # 生成任务推荐左 padding（更适合“在末尾续写”）
    
    # 强制上 GPU：显式 `.to(cuda)`，避免某些环境里模型仍留在 CPU
    if torch.cuda.is_available():
        device = f"cuda:{torch.cuda.current_device()}"
        logger.info(f"🔧 Forcing model to GPU: {device}")
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        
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
    
    # 可选：在 merged 模型之上再叠加 LoRA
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
    parquet 数据集加载器（同非 CoT 脚本）。

    记忆要点：
    - 这个 Dataset 输出的 `input_ids` 实际上是文本（description），不是 token id；
      tokenization 发生在后面的生成函数里。
    - sample_offset/sample_num 是并行切分的关键参数。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 类：`ParquetTestDataset`

    典型调用路径
    ----------
    - `run_evaluation()` -> `ParquetTestDataset(...)`
    - `run_evaluation()` -> `DataLoader(dataset, ...)`
    - `run_evaluation()` -> `dataset.get_prefix_allowed_tokens_fn(tokenizer, trie_file)`

    被谁调用
    --------
    - 直接构造：`test/test_model_hitrate_cot.py:run_evaluation()`
    - `__len__`/`__getitem__`：由 `torch.utils.data.DataLoader` 调用

    调用了谁
    --------
    - pandas：`pd.read_parquet(...)`
    - `get_prefix_allowed_tokens_fn` 内部：`pickle.load(...)`
    """
    
    def __init__(self, parquet_file, sample_num=-1, sample_offset=0, logger=None):
        """
        读取 parquet 并按 offset/sample_num 切片（用于并行评测切分）。

        被谁调用
        --------
        - `run_evaluation()`（创建 dataset）

        调用了谁
        --------
        - `pd.read_parquet(...)`
        - DataFrame：`iloc` / `reset_index`
        """
        self.logger = logger or logging.getLogger(__name__)
        self.logger.info(f"Loading test data from parquet file: {parquet_file}")
        
        # 读取 parquet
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
        - `torch.utils.data.DataLoader`
        """
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        返回第 idx 条样本（未 tokenize，仍是原始文本）。

        被谁调用
        --------
        - `torch.utils.data.DataLoader`

        关键作用
        --------
        - 字段名 `input_ids` 在这里其实是“文本 description”，不是 token id；
          真正的 tokenization 在后续的 Think/SID 生成函数里发生。
        """
        row = self.df.iloc[idx]
        return {
            'input_ids': row['description'],
            'labels': row['groundtruth'],
            'user_id': row.get('user_id', f'user_{idx}')
        }
    
    def get_prefix_allowed_tokens_fn(self, tokenizer, global_trie_file=None):
        """
        构造 CoT 版本的 SID 受限生成函数（exact trie）。

        与非 CoT 版本的差异（最容易搞混的点）：
        - 这里把分隔符定义为 `</think>\\n`（包含换行），因为 SID 阶段 prompt 的末尾就是这样写的。
        - 约束从 `</think>\\n` 之后立刻开始（不再额外强制一个“第一 token 是换行”）。

        所在位置
        --------
        - 路径：`test/test_model_hitrate_cot.py`
        - 方法：`ParquetTestDataset.get_prefix_allowed_tokens_fn(tokenizer, global_trie_file)`

        典型调用路径
        ----------
        - `run_evaluation()` -> `dataset.get_prefix_allowed_tokens_fn(tokenizer, args.global_trie_file)`
        - 返回的 `prefix_allowed_tokens_fn` 会被注入到
          `generate_sid_standard()` -> `model.generate(prefix_allowed_tokens_fn=...)`
          并在“每一步解码 / 每条 beam”被高频调用

        被谁调用
        --------
        - 直接：`test/test_model_hitrate_cot.py:run_evaluation()`
        - 间接：Transformers 的 `generate()`（调用本方法返回的回调函数）

        调用了谁（关键依赖）
        ------------------
        - `pickle.load(...)`（加载 exact trie）
        - tokenizer 编码：`tokenizer(\"</think>\\n\", ...)`（定位分隔符）
        - 内部闭包函数：
          - `find_last_sublist(...)`
          - `prefix_allowed_tokens_fn(...)`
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
        
        self.logger.info(f"Loaded exact trie for CoT:")
        self.logger.info(f"  Total unique SIDs: {len(valid_sids)}")
        self.logger.info(f"  Search space size: {search_space_size:,} (exact match only)")
        self.logger.info(f"  Trie depth: {max_length}")
        
        for pos in range(min(6, max_length)):
            num_tokens = len(allowed_tokens.get(pos, {}))
            self.logger.info(f"  Position {pos}: {num_tokens} possible tokens")
        
        # 分隔符：`</think>\\n`（必须与 SID 阶段 prompt 的结尾严格一致）
        sep = tokenizer("</think>\n", add_special_tokens=False)["input_ids"]
        
        self.logger.info(f"CoT SID constraint setup:")
        self.logger.info(f"  </think>\\n tokens: {sep}")
        self.logger.info(f"  Direct SID generation after </think>\\n")
        
        def find_last_sublist(lst, sub):
            """
            在 lst 中从后往前查找 sub（子序列）最后一次出现的位置（返回起始下标）。

            被谁调用
            --------
            - 仅在下面的 `prefix_allowed_tokens_fn(...)` 内部被调用（局部工具函数）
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
            constrained decoding 回调：
            - 找到 `</think>\\n` 的最后一次出现位置
            - 从它之后开始，按 sid_pos 在 exact trie 上查“下一 token 允许集合”

            这里的回退策略相对宽松：
            - 如果 trie 不完整或找不到合法后继，会放开为“允许全部 token”
              （避免解码彻底卡死，但也可能降低约束强度）。

            被谁调用（非常关键）
            ------------------
            - Transformers：`model.generate(prefix_allowed_tokens_fn=...)`
              在束搜索（beam search）的每一步都会调用，用于“剪枝”非法 token。

            调用了谁
            --------
            - `find_last_sublist(...)`
            - `tokenizer.get_vocab()`（回退时放开全部 token）
            - exact trie dict：`allowed_tokens[...]`
            """
            sentence = sentence.tolist()
            
            # 1) 找到 `</think>\\n` 的最后一次出现（SID 阶段 prompt 以它结尾）
            pos = find_last_sublist(sentence, sep)
            if pos is None:
                # 找不到分隔符：放开约束（允许任意 token），避免解码直接卡死
                return list(tokenizer.get_vocab().values())
            
            # 2) 切出分隔符之后已经生成的 token，并把它们当作 SID token 序列来约束
            pos_after_sep = pos + len(sep)
            generated_after_sep = sentence[pos_after_sep:]
            sid_pos = len(generated_after_sep)
            
            # 3) 按 sid_pos 在 exact trie 上查“下一 token 允许集合”
            if sid_pos == 0:
                # SID 序列第 0 个 token：通常是 `<|sid_begin|>`
                if 0 in allowed_tokens:
                    allowed = list(allowed_tokens[0].keys())
                    return allowed
                else:
                    # trie 异常：放开约束（更稳妥，但会降低“只输出 SID”的保证）
                    return list(tokenizer.get_vocab().values())
            else:
                # sid_pos>0：用“上一位置 token”查后继集合
                if sid_pos > 0 and len(generated_after_sep) >= sid_pos:
                    prev_token = generated_after_sep[sid_pos - 1]
                    prev_pos = sid_pos - 1
                    
                    if prev_pos in allowed_tokens and prev_token in allowed_tokens[prev_pos]:
                        allowed = allowed_tokens[prev_pos][prev_token]
                        return allowed
                
                # 没有合法后继：放开约束（避免 beam 被全部剪光导致生成失败）
                return list(tokenizer.get_vocab().values())
        
        return prefix_allowed_tokens_fn


class TestCollator:
    """
    把 batch 中的 `description`/`groundtruth` 聚合成 list，便于后续生成函数按样本处理。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 类：`TestCollator`

    典型调用路径
    ----------
    - `run_evaluation()` -> `collator = TestCollator(args, tokenizer)`
    - `run_evaluation()` -> `DataLoader(..., collate_fn=collator, ...)`
    - DataLoader 在迭代时会调用 `collator.__call__(batch)`

    被谁调用
    --------
    - `TestCollator.__init__`：`test/test_model_hitrate_cot.py:run_evaluation()`
    - `TestCollator.__call__`：`torch.utils.data.DataLoader`

    调用了谁
    --------
    - 当前实现只做字段聚合，不调用其它项目函数
    """
    
    def __init__(self, args, tokenizer):
        """
        保存 args/tokenizer，并设置 tokenizer 的 padding_side。

        被谁调用
        --------
        - `run_evaluation()`
        """
        self.args = args
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = 0
        self.tokenizer.padding_side = "left"
    
    def __call__(self, batch):
        """
        DataLoader 回调：把一批样本（list[dict]）转换成主循环需要的结构。

        被谁调用
        --------
        - `torch.utils.data.DataLoader`

        调用了谁
        --------
        - 不调用其它函数（这里只做 list 聚合）
        """
        targets = [d["labels"] for d in batch]
        user_contents = [d["input_ids"] for d in batch]
        
        return {
            "user_contents": user_contents,
            "targets": targets
        }


def batch_generate_thinking_optimized(model, tokenizer, user_contents, args, logger):
    """
    Think 阶段：批量生成多条思考内容（优化点：把所有 prompt 拼成一个大 batch 一次 generate）。

    输入/输出形状（一定要在脑子里画出来）
    --------------------------------
    输入：
    - user_contents: List[str]，长度 = B
    - num_thinking_samples = N

    我们会构造一个大列表 all_think_prompts，长度 = B * N：
    - (sample_idx=0) 复制 N 份 prompt
    - (sample_idx=1) 再复制 N 份 prompt
    ...

    然后一次性 generate，最后用 batch_mapping 把输出“还原”回：
    - all_thinking_contents: List[List[str]]，形状 = [B][N]

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`batch_generate_thinking_optimized(model, tokenizer, user_contents, args, logger)`

    典型调用路径
    ----------
    - `main()` -> `run_evaluation(args)` ->（主循环每个 batch）-> `batch_generate_thinking_optimized(...)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:run_evaluation()`

    调用了谁（项目内）
    ----------------
    - `format_chat_prompt_think_stage(...)`（构造 Think 阶段 prompt）
    - `extract_thinking_content(...)`（从 decode 文本中抽取思考内容）

    调用了谁（关键外部依赖）
    ----------------------
    - Transformers：`model.generate(...)`（do_sample=True 采样生成）
    - Transformers Tokenizer：`tokenizer(...)` / `tokenizer.batch_decode(...)`
    """
    logger.info("🚀 Optimized batch thinking generation started...")

    all_think_prompts = []
    batch_mapping = []
    
    for sample_idx, user_content in enumerate(user_contents):
        think_prompt = format_chat_prompt_think_stage(user_content)
        for thinking_idx in range(args.num_thinking_samples):
            all_think_prompts.append(think_prompt)
            batch_mapping.append((sample_idx, thinking_idx))
    
    logger.info(f"📊 Batch thinking: {len(all_think_prompts)} prompts for {len(user_contents)} samples × {args.num_thinking_samples} thinking samples")

    enc_think_batch = tokenizer(
        all_think_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=tokenizer.model_max_length
    )
    enc_think_batch = {k: v.to(model.device) for k, v in enc_think_batch.items()}

    # Think 阶段使用采样（do_sample=True）：
    # - num_beams=1：不做 beam，单纯靠随机性采多个思考样本
    # - temperature/top_p：控制思考多样性（越大越发散）
    logger.info("🤔 并行生成所有 thinking 样本（一次大 batch generate）...")
    think_outputs = model.generate(
        input_ids=enc_think_batch["input_ids"],
        attention_mask=enc_think_batch.get("attention_mask", None),
        max_new_tokens=args.think_max_tokens,
        num_beams=1,
        do_sample=True,
        temperature=args.think_temperature,
        top_p=args.think_top_p,
        return_dict_in_generate=True,
        output_scores=False,
        early_stopping=False,
        use_cache=True,
        output_hidden_states=False
    )

    think_decoded_all = tokenizer.batch_decode(think_outputs["sequences"], skip_special_tokens=True)

    all_thinking_contents = [[] for _ in range(len(user_contents))]
    
    for i, (sample_idx, thinking_idx) in enumerate(batch_mapping):
        thinking = extract_thinking_content(think_decoded_all[i], user_contents[sample_idx])
        all_thinking_contents[sample_idx].append(thinking)
    
    logger.info(f"✅ Batch thinking generation completed: {len(user_contents)} samples × {args.num_thinking_samples} thinking samples")
    
    return all_thinking_contents


def generate_sid_standard(model, tokenizer, user_content, thinking_content,
                        prefix_allowed_tokens_fn, args, logger):
    """
    SID 阶段：给定 1 条 user_content + 1 条 thinking_content，生成若干条 SID beam。

    关键点：
    - 这里是“结构化输出”，所以我们使用：
      - beam search（num_beams_per_sample）
      - prefix_allowed_tokens_fn（exact trie 约束）
    - 若 OOM，会自动把 beam 降 1 重试，直到 1 为止。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`generate_sid_standard(model, tokenizer, user_content, thinking_content, prefix_allowed_tokens_fn, args, logger)`

    典型调用路径
    ----------
    - `run_evaluation()`（每个样本的每条 thinking）-> `generate_sid_standard(...)` -> `model.generate(...)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:run_evaluation()`

    调用了谁（项目内）
    ----------------
    - `format_chat_prompt_sid_stage(...)`（把 thinking 填回 `<think>...</think>`）

    调用了谁（关键外部依赖）
    ----------------------
    - Transformers：`model.generate(...)`（束搜索生成 SID）
    - PyTorch：`torch.cuda.empty_cache()`（OOM 回退时）

    关键作用
    --------
    - 这是“把 CoT 变成可评测的结构化推荐结果”的关键一跳：
      Think 阶段只生成文本；真正输出 SID 的是这里。
    """
    sid_prompt = format_chat_prompt_sid_stage(user_content, thinking_content)
    
    enc_sid = tokenizer(
        [sid_prompt],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=tokenizer.model_max_length
    )
    enc_sid = {k: v.to(model.device) for k, v in enc_sid.items()}

    num_beams = args.num_beams_per_sample
    
    generate_kwargs = {
        "input_ids": enc_sid["input_ids"],
        "attention_mask": enc_sid.get("attention_mask", None),
        "max_new_tokens": args.sid_max_tokens,
        "num_beams": num_beams,
        "num_return_sequences": num_beams,
        "output_scores": True,
        "return_dict_in_generate": True,
        "early_stopping": True,
        "use_cache": True,
    }
    
    # 加入 SID 受限生成（exact trie）
    if prefix_allowed_tokens_fn is not None:
        generate_kwargs["prefix_allowed_tokens_fn"] = prefix_allowed_tokens_fn
    
    try:
        output = model.generate(**generate_kwargs)
        
    except RuntimeError as e:
        err = str(e).lower()
        if "out of memory" in err or "cuda" in err:
            logger.warning(f"CUDA OOM with beam={num_beams}. Reducing beam size.")
            num_beams -= 1
            if num_beams < 1:
                raise RuntimeError("Beam search OOM even with beam=1") from e
            torch.cuda.empty_cache()
            generate_kwargs["num_beams"] = num_beams
            generate_kwargs["num_return_sequences"] = num_beams
            output = model.generate(**generate_kwargs)
        else:
            raise
    
    return output, num_beams


def process_unique_top10_candidates(predictions, scores, effective_num_beams):
    """
    把 (N * M) 条候选去重为 Top-10（按 score 取最大）。

    背景：
    - 每个样本会产生 N 条思考 * 每条思考 M 条 SID beam => N*M 条候选
    - 但很多候选 SID 可能重复（不同思考走到了同一个 SID）
    - 评测通常希望固定 Top-10，因此这里做：
      1) 用 sid_to_score 记录每个 SID 的最高分
      2) 按分数排序取前 10
      3) 不足 10 时用“重复最后一条并逐步减分”的方式补齐（保持长度固定）

    注意：
    - 这里的“补齐”只影响指标计算所需的形状一致性；如果真实 unique 不足 10，
      那说明模型/约束下可行解本身就少。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`process_unique_top10_candidates(predictions, scores, effective_num_beams)`

    典型调用路径
    ----------
    - `run_evaluation()`（拿到 N*M 候选）-> `process_unique_top10_candidates(...)` ->（固定 Top-10）-> `get_topk_results(...)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:run_evaluation()`

    调用了谁
    --------
    - `extract_sid_from_text(...)`（把候选文本统一抽取成 SID）
    - Python：`sorted(...)`（按分数排序）
    """
    batch_size = len(predictions) // effective_num_beams
    new_predictions = []
    new_scores = []

    for b in range(batch_size):
        start = b * effective_num_beams
        end = start + effective_num_beams

        batch_preds = predictions[start:end]
        batch_scores = scores[start:end]

        sid_to_score = {}
        for pred, score in zip(batch_preds, batch_scores):
            sid_part = pred.split("</think>")[-1].strip().replace(" ", "")
            sid = extract_sid_from_text(sid_part)

            if sid in sid_to_score:
                sid_to_score[sid] = max(sid_to_score[sid], score)
            else:
                sid_to_score[sid] = score

        sorted_items = sorted(sid_to_score.items(), key=lambda x: x[1], reverse=True)
        top10_items = sorted_items[:10]

        sample_preds = []
        sample_scores = []

        for sid, score in top10_items:
            if batch_preds:
                prefix = batch_preds[0].split("</think>")[0] + "</think>"
                full_pred = prefix + "\n" + sid
            else:
                full_pred = sid
            sample_preds.append(full_pred)
            sample_scores.append(score)

        while len(sample_preds) < 10:
            if sample_preds:
                sample_preds.append(sample_preds[-1])
                penalty = (len(sample_preds) - len(top10_items)) * 0.1
                sample_scores.append(sample_scores[-1] - penalty)
            else:
                sample_preds.append("")
                sample_scores.append(-1000.0)
        
        new_predictions.extend(sample_preds)
        new_scores.extend(sample_scores)
    
    return new_predictions, new_scores


def get_topk_results(predictions, scores, targets, k, all_items=None):
    """
    与非 CoT 版本一致：把候选 SID 与 groundtruth 做对比，得到 0/1 序列并计算指标。

    这里的 k 通常是 10（经过 `process_unique_top10_candidates` 后固定为 10）。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`get_topk_results(predictions, scores, targets, k, all_items)`

    典型调用路径
    ----------
    - `run_evaluation()` -> `process_unique_top10_candidates(...)` -> `get_topk_results(...)`
      -> `get_metrics_results(...)` -> `hit_k/ndcg_k`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:run_evaluation()`

    调用了谁
    --------
    - `extract_sid_from_text(...)`
    - Python：`sorted(...)`
    """
    results = []
    B = len(targets)
    predictions = [_.split("</think>")[-1] for _ in predictions]
    predictions = [_.strip().replace(" ", "") for _ in predictions]
    
    # 只保留 SID，去掉 prompt/think 等其它文本，保证比较的是“同一语义对象”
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
        
        # target 同样只抽取 SID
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
    hit@k：Top-k 里命中一次即为命中。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`hit_k(topk_results, k)`

    被谁调用
    --------
    - `get_metrics_results(...)`
    """
    hit = 0.0
    for row in topk_results:
        if len(row) >= k and max(row[:k]) == 1:
            hit += 1
    return hit / len(topk_results)


def ndcg_k(topk_results, k):
    """
    ndcg@k：考虑排名位置的 hit 指标，命中越靠前得分越高。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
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
    批量计算 metrics 列表中的指标（hit@K / ndcg@K）。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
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


def run_evaluation(args):
    """
    CoT 评测主流程（按阶段记忆）：

    1) 初始化：seed + logger + 打印配置
    2) 模型：load_merged_model（上 GPU）
    3) 数据：ParquetTestDataset（按 offset/num 切片）
    4) 约束：加载 exact trie -> prefix_allowed_tokens_fn
    5) 循环每个 batch：
       - Stage 1：一次性 generate B*N 条 think（采样）
       - Stage 2：对每个样本的每条 think，beam 生成 SID（受 trie 约束）
       - 合并为 N*M 候选 -> 去重 Top-10 -> 与 groundtruth 对比 -> 累积指标

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`run_evaluation(args)`

    典型调用路径（项目内“最外层入口”）
    -------------------------------
    - `test/eval_parallel_8gpu_cot.sh` -> `python3 test_model_hitrate_cot.py ...` -> `main()` -> `run_evaluation(args)`
    - 手动运行：`python3 test/test_model_hitrate_cot.py ...` -> `main()` -> `run_evaluation(args)`

    被谁调用
    --------
    - `test/test_model_hitrate_cot.py:main()`

    调用了谁（项目内函数/类）
    ----------------------
    - `set_seed(...)`
    - `setup_logging(...)`
    - `load_merged_model(...)`
    - `ParquetTestDataset(...)` / `ParquetTestDataset.get_prefix_allowed_tokens_fn(...)`
    - `TestCollator(...)`（由 DataLoader 回调）
    - `batch_generate_thinking_optimized(...)`
    - `generate_sid_standard(...)`
    - `process_unique_top10_candidates(...)`
    - `get_topk_results(...)`
    - `get_metrics_results(...)`

    调用了谁（关键外部依赖）
    ----------------------
    - PyTorch：`DataLoader` / `torch.no_grad`
    - Transformers：`model.generate(...)`（Think 采样 + SID 束搜索）
    - tqdm：`tqdm(...)`
    """
    set_seed(args.seed)
    logger = setup_logging(args.log_file)
    logger.info(f"🚀 Starting CoT-Enhanced Model Hit Rate Evaluation [GPU {args.gpu_id}]")

    logger.info("=" * 80)
    logger.info("📋 EVALUATION CONFIGURATION")
    logger.info("=" * 80)

    logger.info("🔧 Model Configuration:")
    logger.info(f"  Merged Model Path: {args.merged_model_path}")
    logger.info(f"  Additional LoRA Path: {args.additional_lora_path or 'None'}")
    logger.info(f"  Test Parquet File: {args.test_parquet_file}")
    logger.info(f"  Global Trie File: {args.global_trie_file}")

    logger.info("📊 Data Configuration:")
    logger.info(f"  Test Batch Size: {args.test_batch_size}")
    logger.info(f"  Sample Number: {args.sample_num}")
    logger.info(f"  Sample Offset: {args.sample_offset}")
    logger.info(f"  GPU ID: {args.gpu_id}")
    logger.info(f"  Metrics: {args.metrics}")

    logger.info("🤔 CoT Reasoning Configuration:")
    logger.info(f"  Thinking Samples per Input: {args.num_thinking_samples}")
    logger.info(f"  Beams per Thinking Sample: {args.num_beams_per_sample}")
    logger.info(f"  Total Initial Candidates: {args.num_thinking_samples * args.num_beams_per_sample}")
    logger.info(f"  Final Unique Top-K: 10")

    logger.info("⚙️ Generation Parameters:")
    logger.info(f"  Think Max Tokens: {args.think_max_tokens}")
    logger.info(f"  SID Max Tokens: {args.sid_max_tokens}")
    logger.info(f"  Think Temperature: {args.think_temperature}")
    logger.info(f"  Think Top-p: {args.think_top_p}")
    logger.info(f"  SID Temperature: {args.sid_temperature}")
    logger.info(f"  SID Top-p: {args.sid_top_p}")

    logger.info("🔍 Other Configuration:")
    logger.info(f"  Print Generations: {args.print_generations}")
    logger.info(f"  Random Seed: {args.seed}")
    logger.info(f"  Log File: {args.log_file}")

    logger.info("=" * 80)
    
    # 1) 加载模型（merged）与 tokenizer
    logger.info("=" * 60)
    logger.info("Loading merged model...")
    final_model, tokenizer = load_merged_model(
        args.merged_model_path,
        args.additional_lora_path,
        logger
    )
    final_model.eval()

    logger.info("📊 Loading test dataset...")
    if not os.path.exists(args.test_parquet_file):
        raise FileNotFoundError(f"Parquet file not found: {args.test_parquet_file}")
    
    test_dataset = ParquetTestDataset(args.test_parquet_file, args.sample_num, args.sample_offset, logger)
    prefix_allowed_tokens_fn = test_dataset.get_prefix_allowed_tokens_fn(tokenizer, args.global_trie_file)
    logger.info(f"Using parquet file: {args.test_parquet_file}")
    if args.global_trie_file:
        logger.info(f"✅ Global trie file: {args.global_trie_file}")
    logger.info("✅ CoT-Enhanced + SID constrained generation enabled")
    
    collator = TestCollator(args, tokenizer)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        collate_fn=collator,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    logger.info(f"📈 Test data size: {len(test_dataset)}")
    
    # 3) 开始评测主循环
    metrics = args.metrics.split(",")
    all_topk_results = []
    total = 0
    
    logger.info("🚀 Starting CoT-Enhanced evaluation...")
    
    import time
    start_time = time.time()
    
    with torch.no_grad():
        progress_bar = tqdm(test_loader, desc="CoT Testing")
        for step, batch in enumerate(progress_bar):
            user_contents = batch["user_contents"]
            targets = batch["targets"]
            bs = len(targets)
            
            # 计算进度信息：用于长时间评测的 ETA 估算
            current_step = step + 1
            total_steps = len(test_loader)
            elapsed = time.time() - start_time
            if current_step > 0:
                avg_time = elapsed / current_step
                remaining_time = avg_time * (total_steps - current_step)
                
                # 时间格式化：mm:ss
                elapsed_str = f"{int(elapsed//60):02d}:{int(elapsed%60):02d}"
                remaining_str = f"{int(remaining_time//60):02d}:{int(remaining_time%60):02d}"
                
                # 纯文本进度条（写入日志，便于离线查看）
                progress_pct = current_step / total_steps
                bar_length = 10
                filled = int(progress_pct * bar_length)
                bar = '█' * filled + '░' * (bar_length - filled)
                
                progress_info = f"CoT-Enhanced Testing: {progress_pct*100:3.0f}%|{bar}| {current_step}/{total_steps} [{elapsed_str}<{remaining_str}, {avg_time:.2f}s/it]"
                logger.info(progress_info)

            # =========================
            # 阶段 1：Think（批量采样）
            # =========================
            # 输入：bs 条 user_contents
            # 输出：all_thinking_contents 形状为 [bs][num_thinking_samples]
            #
            # 直观理解：每条样本得到 N 条不同“思考草稿”，后续每条草稿都会驱动一次 SID 生成。
            all_thinking_contents = batch_generate_thinking_optimized(
                final_model, tokenizer, user_contents, args, logger
            )

            logger.info(f"🎯 Stage 2: Direct SID generation after </think> for all thinking samples...")

            # ===========================
            # 阶段 2：SID（beam + trie）
            # ===========================
            # 对每条样本的每条 think：
            #   - 构造 SID prompt（把 think 填回 <think> 块）
            #   - 使用 prefix_allowed_tokens_fn 做 exact trie 约束
            #   - 使用 beam search 生成 num_beams_per_sample 条候选
            #
            # 重要提醒：generate_sid_standard 当前采用“纯 beam”：
            # - 未显式启用 do_sample
            # - sid_temperature/sid_top_p 在当前实现里不会影响结果（保留参数主要为了可扩展）
            all_decoded = []
            all_scores = []
            
            for sample_idx in range(bs):
                sample_decoded = []
                sample_scores = []
                
                for thinking_idx in range(args.num_thinking_samples):
                    thinking_content = all_thinking_contents[sample_idx][thinking_idx]

                    output, num_beams = generate_sid_standard(
                        final_model, tokenizer,
                        user_contents[sample_idx], thinking_content,
                        prefix_allowed_tokens_fn, args, logger
                    )
                    
                    # 解码：把 token 序列还原为字符串（保留特殊 token，便于解析 `</think>` 与 SID）
                    output_ids = output["sequences"]
                    scores = output.get("sequences_scores", None)
                    decoded_batch = tokenizer.batch_decode(output_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    
                    if thinking_idx == 0 and sample_idx == 0 and len(decoded_batch) > 0:
                        logger.info(f"🔍 DEBUG: First decoded sample (length={len(decoded_batch[0])})")
                        logger.info(f"🔍 DEBUG: First 500 chars: {decoded_batch[0][:500]}")
                    
                    # 分数：beam 的对数概率（越大越好）
                    if scores is not None:
                        if hasattr(scores, 'detach'):
                            scores_batch = [float(s) for s in scores.detach().cpu().tolist()]
                        else:
                            scores_batch = [float(s) for s in scores]
                    else:
                        scores_batch = [0.0] * len(decoded_batch)
                    
                    sample_decoded.extend(decoded_batch)
                    sample_scores.extend(scores_batch)
                
                all_decoded.extend(sample_decoded)
                all_scores.extend(sample_scores)
            
            # 走到这里，all_decoded/all_scores 是“平铺结构”：
            # - 每个样本占一段连续区域
            # - 每个样本内部先按 thinking_idx，再按 beam candidate 展开
            #
            # 总长度 = bs * num_thinking_samples * num_beams_per_sample
            total_candidates = bs * args.num_thinking_samples * args.num_beams_per_sample
            logger.info(f"✅ Stage 2 completed: Generated {total_candidates} total candidates")
            
            # 为了评测与后续函数的输入约定一致，我们把“平铺的 decoded/scores”
            # 当作每个样本有 effective_num_beams 条候选来处理。
            decoded = all_decoded
            scores_list = all_scores
            effective_num_beams = args.num_thinking_samples * args.num_beams_per_sample

            logger.info(f"🔄 Applying unique deduplication and Top-10 selection...")
            decoded, scores_list = process_unique_top10_candidates(
                decoded, scores_list, effective_num_beams
            )
            effective_num_beams = 10
            logger.info(f"✅ After deduplication: {len(decoded)} total candidates (10 per sample)")
            
            # 可选：打印部分思考样本 + Top-10 候选 SID（建议仅在小样本调试时开启）
            if args.print_generations:
                for i in range(bs):
                    start = i * effective_num_beams
                    end = start + effective_num_beams
                    cands = decoded[start:end]
                    cand_scores = scores_list[start:end]
                    
                    logger.info(f"----- CoT-ENHANCED SAMPLE {step*bs + i} -----")
                    logger.info(f"USER INPUT COMPLETE:")
                    logger.info(f"{user_contents[i]}")
                    logger.info(f"")

                    display_thinking_count = min(5, args.num_thinking_samples)
                    for thinking_idx in range(display_thinking_count):
                        logger.info(f"THINKING {thinking_idx+1}/{args.num_thinking_samples}:")
                        logger.info(f"{all_thinking_contents[i][thinking_idx]}")
                        logger.info(f"")
                    
                    if args.num_thinking_samples > 5:
                        logger.info(f"... (and {args.num_thinking_samples - 5} more thinking samples)")
                        logger.info(f"")
                    
                    logger.info("UNIQUE TOP-10 SID_CANDIDATES:")
                    for j, (c, sc) in enumerate(zip(cands, cand_scores)):
                        sid_result = extract_sid_from_text(c.split("</think>")[-1])
                        logger.info(f"  Rank {j+1}: score={sc:.4f} → {sid_result}")
                    logger.info(f"")
                    logger.info(f"TARGET:")
                    logger.info(f"{targets[i]}")
                    logger.info("-" * 80)
            
            # 计算 top-k 命中序列（0/1），用于后续 hit/ndcg
            topk_res = get_topk_results(
                decoded, scores_list, 
                targets, effective_num_beams,
                all_items=None
            )
            
            # 累积结果：后面统一计算最终指标
            all_topk_results.extend(topk_res)
            total += bs
            
            # 每 20 step 打一次阶段性指标，便于观察是否正常推进
            if (step + 1) % 20 == 0:
                temp_metrics_results = get_metrics_results(all_topk_results, metrics)
                logger.info("=" * 50)
                logger.info(f"📊 CoT-ENHANCED PROGRESS REPORT - Step {step+1}/{len(test_loader)}")
                logger.info(f"💾 Processed samples: {total}")
                logger.info("📈 Current Metrics:")
                for metric, value in temp_metrics_results.items():
                    logger.info(f"  {metric:>10}: {value:.4f}")
                logger.info("=" * 50)
    
    # 4) 最终指标：在全量累积结果上统一计算
    final_metrics_results = get_metrics_results(all_topk_results, metrics)
    
    logger.info("=" * 60)
    logger.info("🎯 Final CoT Hit Rate Results:")
    logger.info("=" * 60)
    for metric, value in final_metrics_results.items():
        logger.info(f"{metric:>10}: {value:.4f}")
    logger.info("=" * 60)
    
    # 5) 评测摘要
    logger.info("\n📊 CoT-Enhanced Test Summary:")
    logger.info(f"Merged model: {args.merged_model_path}")
    if args.additional_lora_path:
        logger.info(f"Additional LoRA: {args.additional_lora_path}")
    logger.info(f"Test data: {args.test_parquet_file}")
    logger.info(f"Total samples: {total}")
    logger.info(f"Batch size: {args.test_batch_size}")
    logger.info(f"Beam size: {args.num_beams}")
    logger.info(f"SID max tokens: {args.sid_max_tokens}")
    
    logger.info("\n✅ CoT-Enhanced Evaluation completed successfully!")
    
    return final_metrics_results


def main():
    """
    脚本入口函数（main）。

    所在位置
    --------
    - 路径：`test/test_model_hitrate_cot.py`
    - 函数：`main()`

    被谁调用
    --------
    - Python 解释器：当执行 `python3 test/test_model_hitrate_cot.py ...` 时进入
    - `test/eval_parallel_8gpu_cot.sh`：通过命令行启动该脚本，从而间接触发 main

    调用了谁
    --------
    - `parse_args()`
    - `run_evaluation(args)`

    关键作用
    --------
    - 把“命令行参数解析”与“评测主流程”串起来，并把异常打印出来方便定位问题。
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
