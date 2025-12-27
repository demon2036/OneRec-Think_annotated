    #!/usr/bin/env python3

"""
将基础模型与 LoRA 适配器合并，并保存为可直接推理的完整模型。

该脚本是模型“打包”的最后一步：
  - 加载已扩词的基础模型（包含 SID 专用 token）。
  - 加载 LoRA 训练得到的 checkpoint（若存在）。
  - 将 LoRA 权重合并回基础模型（PEFT merge）。
  - 保存为单一目录中的完整模型。
  - 重新加载保存结果进行验证。

典型流程：
  1) basemodel/download_basemodel.py
  2) basemodel/expand_vocab.py
  3) train/...（生成 LoRA checkpoint）
  4) basemodel/merge_model.py  <-- 本脚本

路径说明：
  - 默认路径都是相对于 basemodel/ 目录的。
  - 如果你从其他工作目录运行，请改成绝对路径或自行调整。
"""

import os
import shutil

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

def merge_and_save_models():
    """
    将 LoRA 适配器（若存在）合并到基础模型并保存。

    Returns:
        合并后模型的输出目录路径。

    行为约定：
        - 如果 LoRA checkpoint 不存在，则直接保存基础模型（不做合并）。
        - 如果过程中抛出异常，会删除已经写入的输出目录，避免残留半成品。

    路径：
        basemodel/merge_model.py: merge_and_save_models

    关键作用：
        把 LoRA 适配器权重“烘焙”进基础模型权重，产出一个无需 PEFT 的完整模型目录。

    调用关系（项目内）：
        - 被调用：basemodel/merge_model.py: if __name__ == "__main__"
        - 调用：
          - transformers.AutoModelForCausalLM.from_pretrained(...)
          - transformers.AutoTokenizer.from_pretrained(...)
          - peft.PeftModel.from_pretrained(...)
          - peft.PeftModel.merge_and_unload(...)
          - model.save_pretrained(...), tokenizer.save_pretrained(...)
          - os.path.exists(...), os.listdir(...), os.makedirs(...)
          - shutil.rmtree(...)
          - torch.cuda.empty_cache(...)
    """
    # 基础模型默认使用“已扩词”的版本。
    base_model_path = './Qwen3-1-7B-expand'
    # LoRA checkpoint：来自训练阶段（如 stage2 对齐/推荐）。
    lora_model_path = '../train/results/beauty_align/checkpoint-5250'
    # 合并后模型的输出目录。
    output_path = './merged_beauty_model_1-1'
    
    print("="*80)
    print("MERGING TWO MODELS INTO SINGLE DIRECTORY")
    print("="*80)
    
    # 确保输出目录干净：如果存在则删除再创建。
    if os.path.exists(output_path):
        print(f"Removing existing output directory: {output_path}")
        shutil.rmtree(output_path)
    os.makedirs(output_path)
    
    try:
        # Step 1：加载基础模型和 tokenizer。
        print(f"\n1. Loading base model from: {base_model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(base_model_path)
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        # 设定 pad_token = eos_token，避免 padding 相关警告。
        tokenizer.pad_token = tokenizer.eos_token
        print(f"   Base model loaded successfully")
        print(f"   Tokenizer vocab size: {tokenizer.vocab_size}")
        
        # Step 2：如果 LoRA 存在，则加载并合并。
        if os.path.exists(lora_model_path):
            print(f"\n2. Loading and merging stage 2 model from: {lora_model_path}")
            stage2_model = PeftModel.from_pretrained(base_model, lora_model_path)
            # merge_and_unload 会把 LoRA 权重折叠进 base 权重，返回普通模型。
            final_merged_model = stage2_model.merge_and_unload()
            print(f"   Stage 2 model merged successfully")
            
            # 释放中间对象，降低 GPU/CPU 内存占用。
            del base_model, stage2_model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        else:
            print(f"\n2. Stage 2 model path does not exist, using base model")
            final_merged_model = base_model
        
        # Step 3：保存合并后的模型和 tokenizer。
        print(f"\n3. Saving final merged model to: {output_path}")
        final_merged_model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        
        print(f"   ✓ Model saved successfully!")
        
        # Step 4：验证保存结果是否可被重新加载。
        print(f"\n4. Verifying saved model...")
        saved_files = os.listdir(output_path)
        print(f"   Saved files: {saved_files}")
        
        test_model = AutoModelForCausalLM.from_pretrained(output_path)
        test_tokenizer = AutoTokenizer.from_pretrained(output_path)
        print(f"   ✓ Model verification successful!")
        print(f"   ✓ Model parameters: {test_model.num_parameters():,}")
        print(f"   ✓ Tokenizer vocab size: {test_tokenizer.vocab_size}")
        
        # 清理验证阶段对象，释放显存/内存。
        del test_model, test_tokenizer, final_merged_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        print(f"\n" + "="*80)
        print(f"MODEL MERGE COMPLETED SUCCESSFULLY!")
        print(f"Merged model saved to: {output_path}")
        print("="*80)
        
        return output_path
        
    except Exception as e:
        # 如有异常，清理输出目录，避免残留半成品。
        print(f"\nError during model merging: {e}")
        if os.path.exists(output_path):
            shutil.rmtree(output_path)
        raise

if __name__ == "__main__":
    merge_and_save_models()
