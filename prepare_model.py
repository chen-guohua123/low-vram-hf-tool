# -*- coding: utf-8 -*-
"""
prepare_model.py —— 一键下载生图所需的 ChilloutMix 模型（约 2GB）

用法（两种方式任选）：
    1) 命令行：python prepare_model.py
    2) 也可在 bat 里调用本脚本（见下方说明）

目录约定（全部相对本脚本所在文件夹，换电脑不用改路径）：
    ./models/ChilloutMix-ni-fp16.safetensors   模型权重（本脚本下载到这里，约 2GB）

特性：
    - 用 huggingface-cli 命令行下载，天然支持断点续传
    - 已存在且完整则跳过，不重复下载
    - 支持 HF_ENDPOINT 镜像加速（国内可设 https://hf-mirror.com）
    - 下载完校验文件大小，给出清晰提示

素材来源：
    AnonPerson/ChilloutMix（Hugging Face），fp16 单文件 safetensors。
"""

import os
import sys
import shutil
import subprocess

# ========== 路径配置（相对脚本所在目录，勿改） ==========
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_NAME = "ChilloutMix-ni-fp16.safetensors"
MODEL_PATH = os.path.join(MODELS_DIR, MODEL_NAME)
REPO_ID    = "AnonPerson/ChilloutMix"

# 期望的最小字节数（约 2GB，实测 2.13GB）；仅用于粗略判断是否下载完整
MIN_SIZE = 1_800_000_000
# ========================================================


def check_cli():
    """1. 检查 huggingface-cli 是否可用，不可用就给出安装指引"""
    if shutil.which("huggingface-cli"):
        return True
    print("[错误] 找不到 huggingface-cli 命令。")
    print("请先安装：pip install -U huggingface_hub")
    print("装好后重新运行本脚本即可~")
    return False


def download_model():
    """2. 调用 huggingface-cli 下载模型到 models 文件夹（命令行封装，支持断点续传）"""
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 命令写成列表而非字符串，避免路径含空格时被拆错
    cmd = [
        "huggingface-cli", "download",
        REPO_ID, MODEL_NAME,
        "--local-dir", MODELS_DIR,
    ]

    print("[1/2] 开始下载模型（约 2GB，视网速几分钟到几十分钟）~")
    print("      命令：" + " ".join(cmd))
    # 镜像提示：设置 HF_ENDPOINT 即可，命令本身不用改
    if os.environ.get("HF_ENDPOINT"):
        print("      使用镜像：" + os.environ["HF_ENDPOINT"])

    # 用 returncode 判断结果；下载中断会返回非 0，交给上层提示重试
    ret = subprocess.run(cmd).returncode
    return ret == 0


def verify_model():
    """3. 校验模型是否落地且大小正常，打印最终路径"""
    if not os.path.isfile(MODEL_PATH):
        print("[错误] 下载后仍找不到模型：" + MODEL_PATH)
        return False

    size = os.path.getsize(MODEL_PATH)
    if size < MIN_SIZE:
        # 粗略校验：偏小多半是没下完，重跑一次会断点续传补齐
        print(f"[警告] 文件偏小（{size / 1e9:.2f}GB），可能没下完整，建议重跑本脚本~")
        return False

    print(f"[2/2] 模型就绪：{MODEL_PATH}（{size / 1e9:.2f}GB）~")
    return True


def main():
    print("=" * 52)
    print(" ChilloutMix 模型下载工具")
    print("=" * 52)

    # 0. 已下载且完整就跳过，不浪费流量
    if os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) >= MIN_SIZE:
        print("模型已存在且完整，无需重复下载~")
        verify_model()
        return
    if os.path.isfile(MODEL_PATH):
        # 文件在但太小，可能是上次没下完，继续走下载流程补
        print("检测到模型文件但大小异常，继续下载补齐~")

    # 1. 先确认命令行工具在不在
    if not check_cli():
        sys.exit(1)

    # 2. 下载
    if not download_model():
        print("[错误] 下载命令执行失败，请检查网络/代理后重试。")
        print("国内网络可先设镜像：set HF_ENDPOINT=https://hf-mirror.com")
        sys.exit(1)

    # 3. 校验
    if not verify_model():
        sys.exit(1)

    print("全部完成！现在可以双击「双击生图.bat」开始出图~")


if __name__ == "__main__":
    main()
