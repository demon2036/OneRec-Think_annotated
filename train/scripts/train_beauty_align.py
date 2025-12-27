#!/usr/bin/env python3
"""
阶段 1：SID 特殊 token 对齐训练主程序。

核心目标：
  - 只训练 SID 特殊 token 的 embedding（使用 PEFT TrainableTokensConfig）。
  - 让模型在后续推荐/RA 阶段能正确理解 SID 格式。

项目调用路径（脚本级）：
  - 被调用：train/run_training_stage1.sh（通过 deepspeed 启动）
  - 可直接运行：python train/scripts/train_beauty_align.py --model_dir ...

关键输入/输出：
  - 输入：training_align_data_train.parquet + training_align_data_val.parquet
  - 输出：TrainingArguments.output_dir 下的 checkpoint 目录

注意：
  - BeautyScriptArguments 默认路径可被 shell 脚本参数覆盖。
  - run_training_stage1.sh 实际传入 training_align_data_*.parquet。
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from datasets import Dataset
from peft import TrainableTokensConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
)


@dataclass
class BeautyScriptArguments:
    """
    脚本自定义参数（对齐阶段专用）。

    路径：
        train/scripts/train_beauty_align.py: BeautyScriptArguments

    关键作用：
        指定基础模型目录与训练/验证数据路径。

    调用关系（项目内）：
        - 被调用：__main__ 中的 HfArgumentParser 解析
        - 调用：无（仅保存参数）
    """
    model_dir: str = "../basemodel/Qwen3-1-7B-expand"
    train_data_path: str = "../data/training_data_train.parquet"
    val_data_path: str = "../data/training_data_val.parquet"


def prepare_dataset(data_path, sample_size=None, local_rank=0):
    """
    读取 parquet 并转换为 Hugging Face Dataset。

    路径：
        train/scripts/train_beauty_align.py: prepare_dataset

    关键作用：
        提取 description 列作为训练文本，包装成 {"text": [...]} 结构。

    调用关系（项目内）：
        - 被调用：__main__ 中加载训练/验证集
        - 调用：pandas.read_parquet, datasets.Dataset.from_dict

    最小示例（伪输入 -> 伪输出）：
        parquet:
            description
            ----------
            "u bought A then B"
            "u bought C then D"
        Dataset:
            {"text": ["u bought A then B", "u bought C then D"]}
    """
    if local_rank == 0:
        print(f"Loading parquet file: {data_path}")
    data_pq = pd.read_parquet(data_path)
    if local_rank == 0:
        print(f"Data shape: {data_pq.shape}")
        print(f"Columns: {list(data_pq.columns)}")

    if sample_size is not None and len(data_pq) > sample_size:
        if local_rank == 0:
            print(f"Sampling {sample_size} samples from {len(data_pq)} total samples")
        data_pq = data_pq.head(sample_size)

    # 对齐数据只需要 description 字段作为训练文本
    texts = data_pq['description'].tolist()
    if local_rank == 0:
        print(f"Total texts: {len(texts)}")

        print("\nFirst 3 text examples (full text):")
        for i, text in enumerate(texts[:3]):
            print(f"  [{i}]: {text}")
    
    dataset_dict = {
        'text': texts
    }
    return Dataset.from_dict(dataset_dict)

def tokenize_function(examples, tokenizer):
    """
    对 batch 文本进行分词与截断。

    路径：
        train/scripts/train_beauty_align.py: tokenize_function

    关键作用：
        将 {"text": [...]} 转换为 input_ids/attention_mask，
        便于 Trainer 直接使用。

    调用关系（项目内）：
        - 被调用：Dataset.map(..., batched=True)
        - 调用：tokenizer(...)
    """
    tokenized = tokenizer(
        examples['text'],
        padding='longest',
        truncation=True,
        max_length=4096,
        add_special_tokens=True,
        return_attention_mask=True,
    )
    return tokenized

def get_special_tokens():
    """
    构造完整 SID 特殊 token 列表。

    路径：
        train/scripts/train_beauty_align.py: get_special_tokens

    关键作用：
        为“可训练 token id”筛选提供候选集合。

    调用关系（项目内）：
        - 被调用：__main__ 中计算 valid_special_token_ids
        - 调用：无
    """
    special_tokens = []

    special_tokens.append('<|sid_begin|>')
    special_tokens.append('<|sid_end|>')

    max_range = 256
    for prefix in ['s_a', 's_b', 's_c', 's_d']:
        for i in range(max_range):
            special_tokens.append(f'<{prefix}_{i}>')
    
    return special_tokens

if __name__ == "__main__":
    # ---------------------------
    # 脚本入口（__main__）
    # 说明：该入口仅在直接运行脚本时触发
    # ---------------------------
    # 解析脚本参数 + 训练参数（Transformers 标准模式）
    parser = HfArgumentParser((BeautyScriptArguments, TrainingArguments))
    script_args, training_args = parser.parse_args_into_dataclasses()
    training_args.label_names = ["labels"]

    # 解析并规范化路径，提前失败（避免训练跑到一半才发现路径问题）
    model_dir = Path(script_args.model_dir).resolve()
    train_data_path = Path(script_args.train_data_path).resolve()
    val_data_path = Path(script_args.val_data_path).resolve()

    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    if not train_data_path.exists():
        raise FileNotFoundError(f"Training data not found: {train_data_path}")
    if not val_data_path.exists():
        raise FileNotFoundError(f"Validation data not found: {val_data_path}")

    if training_args.local_rank == 0:
        print(f"Debug: eval_strategy = {training_args.eval_strategy}")
        print(f"Debug: save_strategy = {training_args.save_strategy}")
        print(f"Debug: metric_for_best_model = {training_args.metric_for_best_model}")
        print(f"Debug: greater_is_better = {training_args.greater_is_better}")
        print(f"Debug: load_best_model_at_end = {training_args.load_best_model_at_end}")
        print(f"Debug: early stopping patience = 2")
        print(f"Using model_dir: {model_dir}")
        print(f"Training data path: {train_data_path}")
        print(f"Validation data path: {val_data_path}")

    print(f"Loading model from: {model_dir}")

    # 加载基础模型与 tokenizer（用于后续分词与训练）
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Model loaded successfully")
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    # 构造 SID 特殊 token 列表，并筛选出“真实存在于 tokenizer”中的 token id
    special_tokens = get_special_tokens()
    print(f"Total special tokens: {len(special_tokens)}")

    tokenized_special_tokens = tokenizer.convert_tokens_to_ids(special_tokens)

    valid_special_token_ids = []
    valid_special_tokens = []
    for i, token_id in enumerate(tokenized_special_tokens):
        if token_id != tokenizer.unk_token_id:
            valid_special_token_ids.append(token_id)
            valid_special_tokens.append(special_tokens[i])
    
    print(f"Valid special tokens: {len(valid_special_token_ids)}")
    print(f"First 10 valid special tokens: {valid_special_tokens[:10]}")
    print(f"Training token IDs range: {min(valid_special_token_ids)} to {max(valid_special_token_ids)}")

    # 仅训练 SID 特殊 token 对应的 embedding（其他参数冻结）
    lora_config = TrainableTokensConfig(
        token_indices=valid_special_token_ids,
        target_modules=["embed_tokens"],
        init_weights=True
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if training_args.local_rank == 0:
        print("\\nTrainable parameters:")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"  {name}: {param.shape}")

    if training_args.local_rank == 0:
        print("\\nLoading training dataset...")

    train_dataset = prepare_dataset(train_data_path, local_rank=training_args.local_rank)
    if training_args.local_rank == 0:
        print(f"Loaded raw train dataset, total samples: {len(train_dataset)}")

    if training_args.local_rank == 0:
        print("\\nLoading validation dataset...")
    val_dataset = prepare_dataset(val_data_path, local_rank=training_args.local_rank)
    if training_args.local_rank == 0:
        print(f"Loaded raw validation dataset, total samples: {len(val_dataset)}")

    if training_args.local_rank == 0:
        print("Tokenizing training dataset...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names,
        desc="Tokenizing training data"
    )
    if training_args.local_rank == 0:
        print(f"Tokenized train dataset, total samples: {len(train_dataset)}")

    if training_args.local_rank == 0:
        print("Tokenizing validation dataset...")
    val_dataset = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=val_dataset.column_names,
        desc="Tokenizing validation data"
    )
    if training_args.local_rank == 0:
        print(f"Tokenized validation dataset, total samples: {len(val_dataset)}")

    # 标准 LM collator（因是 causal LM，不做 MLM mask）
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    if training_args.local_rank == 0:
        print(f"\\nTrainer eval_strategy: {trainer.args.eval_strategy}")
        print(f"Trainer has eval_dataset: {trainer.eval_dataset is not None}")
        print(f"Eval dataset size: {len(trainer.eval_dataset) if trainer.eval_dataset else 0}")
    
    if training_args.local_rank == 0:
        print("\\nStarting training...")
    trainer.train()

    if training_args.local_rank == 0:
        print("\\nFinal evaluation...")
    result = trainer.evaluate()
    if training_args.local_rank == 0:
        print("Final evaluation result:")
        print(result)

    if training_args.local_rank == 0:
        print("\\nSaving model...")
    output_dir = training_args.output_dir
    trainer.save_model(output_dir)
    if training_args.local_rank == 0:
        print(f"Model saved to: {output_dir}")
        print("Training completed!")
