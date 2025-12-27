#!/usr/bin/env python3

"""
为基础模型扩展 SID 专用词表并保存到新目录。

该脚本在训练前使用：
  - 为 SID 推荐格式添加领域专用特殊 token。
  - 重新调整模型词嵌入矩阵大小以容纳新词表。
  - 将更新后的 model + tokenizer + config 保存到新文件夹。

典型用法：
  1) 下载基础模型到 basemodel/Qwen3-1-7B
  2) 运行：python basemodel/expand_vocab.py
  3) 新模型将保存到 basemodel/Qwen3-1-7B-expand

注意：
  - 新增 token 的嵌入向量是随机初始化的。
  - 最终 vocab size 会向上取整为 256 的倍数，便于硬件对齐。
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def get_special_tokens(max_range: int = 256) -> list[str]:
    """
    构造 SID 相关的特殊 token 列表。

    Token 规则：
      - 边界标记：<|sid_begin|> 和 <|sid_end|>
      - 四个 SID 通道前缀：s_a, s_b, s_c, s_d
      - 每个通道都有编号：<s_a_0> ... <s_a_{max_range-1}>

    Args:
        max_range: 每个前缀的编号数量（默认 256）。

    Returns:
        需要按顺序加入 tokenizer 的 token 字符串列表。

    路径：
        basemodel/expand_vocab.py: get_special_tokens

    关键作用：
        生成 SID 训练/推理所需的“边界 token + 四通道编号 token”全集。

    调用关系（项目内）：
        - 被调用：basemodel/expand_vocab.py: expand_vocabulary()
        - 调用：无（仅在本函数内构造列表）
        - 备注：train/scripts/ 下也有同名函数，但互不调用、逻辑独立

    示例：
        >>> get_special_tokens(3)
        ['<|sid_begin|>', '<|sid_end|>', '<s_a_0>', '<s_a_1>', '<s_a_2>',
         '<s_b_0>', '<s_b_1>', '<s_b_2>', '<s_c_0>', '<s_c_1>', '<s_c_2>',
         '<s_d_0>', '<s_d_1>', '<s_d_2>']
    """
    special_tokens: list[str] = []

    # 先加入边界 token，确保它们排在列表最前面。
    special_tokens.append("<|sid_begin|>")
    special_tokens.append("<|sid_end|>")

    # 依次加入 4 组 SID token，每组编号范围 [0, max_range)。
    for prefix in ["s_a", "s_b", "s_c", "s_d"]:
        for idx in range(max_range):
            special_tokens.append(f"<{prefix}_{idx}>")

    return special_tokens


def round_up_to_multiple(value: int, multiple: int) -> int:
    """
    将 value 向上取整到最近的 multiple 倍数。

    这里用于将 vocab size 对齐到 256 的倍数，
    这是某些硬件/内核优化对 embedding 矩阵的常见要求。

    Args:
        value: 原始整数。
        multiple: 要对齐的正整数倍数。

    Returns:
        满足 >= value 且能被 multiple 整除的最小整数。

    Raises:
        ValueError: multiple <= 0 时抛出。

    路径：
        basemodel/expand_vocab.py: round_up_to_multiple

    关键作用：
        将新 vocab size 对齐到指定倍数（默认 256），便于硬件优化。

    调用关系（项目内）：
        - 被调用：basemodel/expand_vocab.py: expand_vocabulary()
        - 调用：无（纯数学计算）
    """
    if multiple <= 0:
        raise ValueError("multiple must be a positive integer")
    return ((value + multiple - 1) // multiple) * multiple


def expand_vocabulary(
    base_model_dir: Path,
    save_dir: Path,
) -> None:
    """
    加载基础模型，添加新特殊 token，调整 embedding，再保存。

    Args:
        base_model_dir: 基础模型所在目录（包含 config/weights/tokenizer）。
        save_dir: 输出目录（保存扩展后的 model/tokenizer/config）。

    Side effects:
        - 会在 save_dir 写入完整模型快照。
        - 会打印进度信息和一次简单的分词自检。

    路径：
        basemodel/expand_vocab.py: expand_vocabulary

    关键作用：
        将 SID 专用 token 合并进 tokenizer，并同步调整模型 embedding，
        生成一个“可被训练/推理直接使用”的扩词版本模型。

    调用关系（项目内）：
        - 被调用：basemodel/expand_vocab.py: main() -> expand_vocabulary()
        - 调用：
          - basemodel/expand_vocab.py: get_special_tokens()
          - basemodel/expand_vocab.py: round_up_to_multiple()
          - transformers.AutoConfig.from_pretrained(...)
          - transformers.AutoModelForCausalLM.from_pretrained(...)
          - transformers.AutoTokenizer.from_pretrained(...)
          - tokenizer.add_special_tokens(...)
          - model.resize_token_embeddings(...)
          - tokenizer.save_pretrained(...), model.save_pretrained(...), config.save_pretrained(...)
          - tokenizer.encode(...)  # 自检

    示例：
        >>> expand_vocabulary(Path("Qwen3-1-7B"), Path("Qwen3-1-7B-expand"))
        # （会写入 Qwen3-1-7B-expand 目录）
    """
    # 读取模型配置（用于后续更新 vocab_size）。
    print(f"Loading model config from: {base_model_dir}")
    config = AutoConfig.from_pretrained(base_model_dir)

    # 加载模型权重（体积较大，可能需要较长时间）。
    print("Loading model weights...")
    model = AutoModelForCausalLM.from_pretrained(base_model_dir)

    # 选择运行设备（若有 CUDA 则用 GPU）。
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Inference device: {device}")
    if device == "cuda":
        model = model.to("cuda")
    device_for_encoding = device

    # 加载 tokenizer，用于添加新 token。
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir)

    # 生成完整的 SID token 列表。
    new_tokens = get_special_tokens(max_range=256)
    print(f"Preparing to add {len(new_tokens)} special tokens.")

    # 添加 token，且不替换已有的 additional_special_tokens。
    tokens_added = tokenizer.add_special_tokens(
        {"additional_special_tokens": new_tokens}, replace_additional_special_tokens=False
    )
    print(f"Successfully added {tokens_added} tokens.")

    # 计算新 vocab size，并向上对齐到 256 的倍数。
    updated_vocab_size = len(tokenizer)
    target_vocab_size = round_up_to_multiple(updated_vocab_size, 256)

    print(
        f"Current vocab size: {updated_vocab_size}, adjusting to: {target_vocab_size} (nearest 256 multiple)."
    )
    # 调整 embedding 矩阵大小到目标 vocab size。
    # 新增的行会随机初始化。
    model.resize_token_embeddings(target_vocab_size)

    # 同步更新配置中的 vocab_size。
    config.vocab_size = target_vocab_size

    # 保存扩展后的模型/分词器/配置，供后续训练使用。
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving expanded model to: {save_dir}")
    tokenizer.save_pretrained(save_dir)
    model.save_pretrained(save_dir)
    config.save_pretrained(save_dir)

    # 简单自检：编码一段典型 SID token 序列。
    sample_text = "<|sid_begin|><s_a_0><s_b_0><s_c_0><s_d_0><|sid_end|>"
    sample_ids = tokenizer.encode(sample_text, return_tensors="pt").to(device_for_encoding)
    print(f"Sample tokens encoded shape: {sample_ids.shape}")


def main() -> None:
    """
    脚本入口函数：定位目录并触发扩词流程。

    路径：
        basemodel/expand_vocab.py: main

    关键作用：
        统一组织输入/输出路径，确保扩词流程使用固定目录结构。

    调用关系（项目内）：
        - 被调用：basemodel/expand_vocab.py: if __name__ == "__main__"
        - 调用：basemodel/expand_vocab.py: expand_vocabulary()
    """
    # 相对脚本路径构造目录，保证可移植性。
    base_dir = Path(__file__).resolve().parent
    base_model_dir = base_dir / "Qwen3-1-7B"
    save_dir = base_dir / "Qwen3-1-7B-expand"

    # 如果基础模型目录不存在，直接报错。
    if not base_model_dir.exists():
        raise FileNotFoundError(f"Base model directory not found: {base_model_dir}")

    # 执行扩词并保存。
    expand_vocabulary(
        base_model_dir=base_model_dir,
        save_dir=save_dir,
    )


if __name__ == "__main__":
    main()
