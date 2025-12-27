#!/usr/bin/env python3
"""
RA（Reasoning Activation）训练阶段主程序。

该脚本在 RA 数据上微调模型：每条样本包含历史描述与目标 SID，
并可选包含 groundtruth 的 title/categories，用于生成带 <think> 的推理提示。
训练使用 ChatML 格式构造样本，并通过自定义 collator 将 loss
只计算在 <|im_start|>user 之后（与 SID-only 阶段一致）。

项目调用路径（脚本级）：
- 被调用：train/scripts/run_training_RA.sh（deepspeed 启动）
- 间接调用：train/run_training_stage2.sh -> run_training_RA.sh
- 可直接运行：python train/scripts/train_beauty_RA.py ...

关键输入/输出：
- 输入：training_RA_train.parquet（验证集固定为 training_RA_val.parquet）
- 输出：TrainingArguments.output_dir 下的 checkpoint
"""

from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling, HfArgumentParser, EarlyStoppingCallback
import pandas as pd
from datasets import Dataset
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
import random
import os
import torch
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

@dataclass
class ModelArguments:
    """
    RA 训练的模型/数据相关 CLI 参数。

    路径：
        train/scripts/train_beauty_RA.py: ModelArguments

    关键作用：
        指定初始模型路径、训练数据路径，以及 LoRA 相关超参。

    调用关系（项目内）：
        - 被调用：__main__ 中 HfArgumentParser 解析
        - 调用：无（仅保存参数）
    """
    model_name_or_path: Optional[str] = field(
        default="./results/beauty_sid_rec/checkpoint-8388",
        metadata={"help": "Path to pretrained model"}
    )
    data_path: Optional[str] = field(
        default="../data/training_RA_train.parquet",
        metadata={"help": "Path to training data"}
    )
    use_lora: bool = field(default=False, metadata={"help": "Whether to use LoRA"})
    lora_r: int = field(default=64, metadata={"help": "LoRA rank"})
    lora_alpha: int = field(default=64, metadata={"help": "LoRA alpha"})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout"})
    lora_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        metadata={"help": "LoRA target modules"}
    )

def prepare_chat_dataset(data_path, sample_size=None, local_rank=0):
    """
    将 RA parquet 行转换为 ChatML 训练文本。

    路径：
        train/scripts/train_beauty_RA.py: prepare_chat_dataset

    关键作用：
        拼接 system/user/assistant 三段文本。
        如果存在 title/categories，则在 <think> 中加入推理提示。

    调用关系（项目内）：
        - 被调用：__main__ 中构建训练/验证集
        - 调用：pandas.read_parquet, datasets.Dataset.from_dict

    依赖字段：
        - description：用户历史/上下文
        - groundtruth：目标 SID
        - title/categories：可选，用于构造 reasoning 提示

    最小示例（伪输入 -> 伪输出）：
        输入行：
            description="u history ..."
            title="Book X"
            categories="Books"
            groundtruth="<|sid_begin|>...<|sid_end|>"
        输出 assistant_content（简化）：
            <think>The user is likely to buy items in Books category</think>
            <SID>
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

    texts = []
    
    # 固定 system prompt，用于约束推荐任务行为
    system_message = "You are a professional recommendation expert who needs to recommend the next possible purchase for users based on their purchase history. Please predict the most likely next product that the user will purchase based on the user's historical purchase information."
    
    for _, row in data_pq.iterrows():
        # 若 title/categories 存在，在 <think> 中加入推理提示
        if('title' in row.keys() and row['title'] is not None):
            title = row['title']
            categories = row['categories']
            assistant_content = f"<think>\nThe user is likely to buy items in {categories} category\n</think>\n{row['groundtruth']}"
        else:
            assistant_content = f"<think>\n\n</think>\n{row['groundtruth']}"
        formatted_text = f"""<|im_start|>system
{system_message}<|im_end|>
<|im_start|>user
{row['description']}<|im_end|>
<|im_start|>assistant
{assistant_content}<|im_end|>
"""
        texts.append(formatted_text)
    
    if local_rank == 0:
        print(f"Total texts: {len(texts)}")

        print(f"\\nFirst 3 text examples:")
        for i, text in enumerate(texts[:3]):
            print(f"  [{i}] Length: {len(text)} chars")
            print(f"  [{i}] Text: {text[:1000]}...")
            print(f"      (Note: Loss calculated from <|im_start|>user onwards)")
            print()
    
    dataset_dict = {
        'text': texts
    }
    return Dataset.from_dict(dataset_dict)


def tokenize_function(examples, tokenizer):
    """
    对一批 ChatML 样本做分词。

    路径：
        train/scripts/train_beauty_RA.py: tokenize_function

    关键作用：
        将 {"text": [...]} 转为 input_ids/attention_mask。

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
    返回完整的 SID 特殊 token 列表。

    路径：
        train/scripts/train_beauty_RA.py: get_special_tokens

    关键作用：
        用于筛选 tokenizer 中存在的 SID token id。

    调用关系（项目内）：
        - 被调用：__main__ 中用于计算可训练 token ID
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

class CustomDataCollator:
    """
    自定义数据整理器（构建 labels 并做 loss mask）。

    路径：
        train/scripts/train_beauty_RA.py: CustomDataCollator

    关键作用：
        - batch 内动态 padding
        - labels = input_ids
        - 将 <|im_start|>user 之前位置置为 -100

    调用关系（项目内）：
        - 被调用：Trainer(data_collator=CustomDataCollator(...))
        - 调用：tokenizer.decode / tokenizer.encode
    """
    def __init__(self, tokenizer, mlm=False):
        self.tokenizer = tokenizer
        self.mlm = mlm
        
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        构造 batch 张量并进行 label masking。

        关键行为：
        - 将 input_ids/attention_mask pad 到 batch 最大长度
        - labels 先拷贝 input_ids
        - 将 "<|im_start|>user" 之前的位置置为 -100
          使 loss 只覆盖 user+assistant 区域

        路径：
            train/scripts/train_beauty_RA.py: CustomDataCollator.__call__

        调用关系（项目内）：
            - 被调用：Trainer 在每个 batch 组装时调用
            - 调用：tokenizer.decode / tokenizer.encode
        """
        input_ids = [feature["input_ids"] for feature in features]
        attention_mask = [feature["attention_mask"] for feature in features]

        max_length = max(len(ids) for ids in input_ids)

        padded_input_ids = []
        padded_attention_mask = []
        labels = []

        for i, (ids, mask) in enumerate(zip(input_ids, attention_mask)):
            padding_length = max_length - len(ids)
            padded_ids = ids + [self.tokenizer.pad_token_id] * padding_length
            padded_mask = mask + [0] * padding_length

            label = padded_ids.copy()

            # 解码以定位 "<|im_start|>user" 的 token 位置
            text = self.tokenizer.decode(ids, skip_special_tokens=False)
            user_start_pos = text.find("<|im_start|>user")

            if user_start_pos != -1:
                user_start_tokens = self.tokenizer.encode("<|im_start|>user", add_special_tokens=False)

                for j in range(len(ids) - len(user_start_tokens) + 1):
                    if ids[j:j+len(user_start_tokens)] == user_start_tokens:
                        # mask 掉 user 之前的所有 token
                        for k in range(j):
                            label[k] = -100
                        break
                else:
                    # 若找不到 user 标记，则全部 mask
                    for k in range(len(label)):
                        label[k] = -100
            else:
                # decoded 文本中不存在 user 标记，则全部 mask
                for k in range(len(label)):
                    label[k] = -100

            padded_input_ids.append(padded_ids)
            padded_attention_mask.append(padded_mask)
            labels.append(label)
        
        return {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


if __name__ == "__main__":
    # ---------------------------
    # 脚本入口（__main__）
    # ---------------------------
    # 解析 CLI 参数
    parser = HfArgumentParser((ModelArguments, TrainingArguments))
    model_args, training_args = parser.parse_args_into_dataclasses()
    training_args.label_names = ["labels"]

    if training_args.local_rank == 0:
        print(f"Debug: eval_strategy = {training_args.eval_strategy}")
        print(f"Debug: save_strategy = {training_args.save_strategy}")
        print(f"Debug: metric_for_best_model = {training_args.metric_for_best_model}")
        print(f"Debug: greater_is_better = {training_args.greater_is_better}")
        print(f"Debug: load_best_model_at_end = {training_args.load_best_model_at_end}")
        print(f"Debug: early stopping patience = 2")

    # model_dir 可能是推荐训练的某个 checkpoint
    model_dir = model_args.model_name_or_path
    
    if training_args.local_rank == 0:
        print(f"Loading model from: {model_dir}")

    # 加载模型与 tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer.pad_token = tokenizer.eos_token
    
    if training_args.local_rank == 0:
        print(f"Model loaded successfully")
        print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    # 计算可用的 SID token ID（过滤 unk）
    special_tokens = get_special_tokens()
    if training_args.local_rank == 0:
        print(f"Total special tokens: {len(special_tokens)}")

    tokenized_special_tokens = tokenizer.convert_tokens_to_ids(special_tokens)

    valid_special_token_ids = []
    valid_special_tokens = []
    for i, token_id in enumerate(tokenized_special_tokens):
        if token_id != tokenizer.unk_token_id:
            valid_special_token_ids.append(token_id)
            valid_special_tokens.append(special_tokens[i])
    
    if training_args.local_rank == 0:
        print(f"Valid special tokens: {len(valid_special_token_ids)}")
        print(f"First 10 valid special tokens: {valid_special_tokens[:10]}")
        print(f"Training token IDs range: {min(valid_special_token_ids)} to {max(valid_special_token_ids)}")

    if model_args.use_lora:
        target_modules = model_args.lora_target_modules.split(",")
        lora_config = LoraConfig(
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            # 同时允许训练 SID token 的 embedding
            trainable_token_indices={
                'embed_tokens': valid_special_token_ids,
            }
        )
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        if training_args.local_rank == 0:
            print(f"\\nTrainable parameters:")
            for name, param in model.named_parameters():
                if param.requires_grad:
                    print(f"  {name}: {param.shape}")
    else:
        if training_args.local_rank == 0:
            print("Using full parameter training")
            print(f"Special token embeddings will be trained for {len(valid_special_token_ids)} tokens")

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        if training_args.local_rank == 0:
            print(f"Total parameters: {total_params:,}")
            print(f"Trainable parameters: {trainable_params:,}")
            print(f"Trainable percentage: {100 * trainable_params / total_params:.2f}%")
    
    if training_args.local_rank == 0:
        print(f"\\nLoading training dataset...")

    # 训练集路径由 CLI 提供（run_training_RA.sh 传入）
    print(f"Loading training dataset from: {model_args.data_path}")
    train_dataset = prepare_chat_dataset(model_args.data_path, local_rank=training_args.local_rank)
    if training_args.local_rank == 0:
        print(f"Loaded raw train dataset, total samples: {len(train_dataset)}")

    if training_args.local_rank == 0:
        print(f"\\nLoading validation dataset...")
    # 验证集路径在代码内固定（非 CLI 传入）
    val_data_path = '../data/training_RA_val.parquet'
    val_dataset = prepare_chat_dataset(val_data_path, local_rank=training_args.local_rank)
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

    # 自定义 collator：mask 掉 user 之前的 token
    data_collator = CustomDataCollator(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    if training_args.local_rank == 0:
        print(f"\\nTrainer eval_strategy: {trainer.args.eval_strategy}")
        print(f"Trainer has eval_dataset: {trainer.eval_dataset is not None}")
        print(f"Eval dataset size: {len(trainer.eval_dataset) if trainer.eval_dataset else 0}")
    
    if training_args.local_rank == 0:
        print(f"\\nStarting training...")
    trainer.train()

    if training_args.local_rank == 0:
        print(f"\\nFinal evaluation...")
    result = trainer.evaluate()
    if training_args.local_rank == 0:
        print("Final evaluation result:")
        print(result)

    if training_args.local_rank == 0:
        print(f"\\nSaving model...")
    output_dir = training_args.output_dir
    trainer.save_model(output_dir)
    if training_args.local_rank == 0:
        print(f"Model saved to: {output_dir}")
        print("Training completed!")
