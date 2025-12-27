#!/usr/bin/env python3

"""
下载基础模型到本地 basemodel/ 目录下（可重复执行，具备缓存能力）。

本脚本是整个训练/扩词/合并流程的第一步：
  1) 从 Hugging Face Hub 拉取指定模型（默认 Qwen/Qwen3-1.7B）。
  2) 将模型快照保存到本目录的子文件夹中（默认 Qwen3-1-7B）。

为什么要单独保存一份完整快照？
  - snapshot_download 会把权重与配置完整复制到目标目录，
    后续脚本只需要读取本地文件，不依赖网络。
  - local_dir_use_symlinks=False 明确要求“真实文件拷贝”，
    这样目录可以直接打包/迁移，避免软链接断裂。

典型用法：
  python basemodel/download_basemodel.py

依赖：
  - huggingface_hub
  - 有权限访问模型（可能需要先 `huggingface-cli login`）

注意：
  - 该脚本不改变任何模型参数，仅做下载。
  - 下载会占用较大磁盘空间（通常为几 GB 级别）。
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download


def download_qwen3_1_7b(
    repo_id: str = "Qwen/Qwen3-1.7B", target_subdir: str = "Qwen3-1-7B"
) -> Path:
    """
    从 Hugging Face Hub 下载指定仓库的完整快照到本地目录。

    Args:
        repo_id: Hugging Face 上的模型仓库标识，例如 "Qwen/Qwen3-1.7B"。
        target_subdir: 保存到 basemodel/ 下的子目录名。

    Returns:
        实际保存路径（本地目录 Path）。

    路径：
        basemodel/download_basemodel.py: download_qwen3_1_7b

    关键作用：
        将远程模型仓库完整复制到本地目录，作为后续扩词/合并的基础输入。

    调用关系（项目内）：
        - 被调用：basemodel/download_basemodel.py: main() -> download_qwen3_1_7b()
        - 调用：huggingface_hub.snapshot_download(...)  # 外部依赖

    示例：
        >>> download_qwen3_1_7b("Qwen/Qwen3-1.7B", "Qwen3-1-7B")
        PosixPath('.../basemodel/Qwen3-1-7B')
    """
    # 脚本所在目录：basemodel/
    base_dir = Path(__file__).resolve().parent
    # 目标目录：basemodel/<target_subdir>
    target_dir = base_dir / target_subdir
    # 若目录存在则保持（幂等），不存在则创建
    target_dir.mkdir(parents=True, exist_ok=True)

    # snapshot_download 会：
    #  - 解析 repo 的最新快照（或在 cache 中复用）
    #  - 下载所有模型文件到指定目录
    #  - 在 local_dir_use_symlinks=False 时使用真实文件拷贝
    snapshot_download(
        repo_id=repo_id,
        local_dir=target_dir,
        local_dir_use_symlinks=False,
    )
    # 返回本地路径，供后续脚本使用
    return target_dir


def main() -> None:
    """
    脚本入口函数：用默认参数触发模型下载。

    路径：
        basemodel/download_basemodel.py: main

    关键作用：
        作为 CLI 入口，封装默认下载逻辑，便于直接运行脚本。

    调用关系（项目内）：
        - 被调用：basemodel/download_basemodel.py: if __name__ == "__main__"
        - 调用：basemodel/download_basemodel.py: download_qwen3_1_7b()
    """
    # 使用默认参数下载 Qwen/Qwen3-1.7B 到 basemodel/Qwen3-1-7B
    download_qwen3_1_7b()


if __name__ == "__main__":
    main()
