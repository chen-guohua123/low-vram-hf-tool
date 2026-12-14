# -*- coding: utf-8 -*-
"""
quick_gen.py —— 输入一句提示词，立刻生成一张图片

用法（两种方式任选）：
    1) 双击「双击生图.bat」，按提示输入提示词后回车
    2) 命令行：python quick_gen.py "a cat sitting on a chair"

目录约定（全部相对本脚本所在文件夹，换电脑不用改路径）：
    ./models/ChilloutMix-ni-fp16.safetensors   模型权重（需自行放入，约 2GB）
    ./config/                                  SD1.5 离线配置（已随代码提供）
    ./output/                                  生成的图片（自动创建）

特性：
    - 完全离线：配置在本地，出图不联网
    - 模型只加载一次，可连续输入多句提示词连续出图
    - 4GB 显存友好：fp16 + 注意力切片，显存不足自动退回 CPU offload

English:
    quick_gen.py — Type one prompt and instantly generate one image.

    Usage (either way):
        1) Double-click "双击生图.bat", then enter a prompt and press Enter.
        2) Command line: python quick_gen.py "a cat sitting on a chair"

    Directory layout (all paths relative to this script's folder — no need to change
    them when moving to another computer):
        ./models/ChilloutMix-ni-fp16.safetensors   Model weights (add yourself, ~2 GB)
        ./config/                                  SD1.5 offline configs (included)
        ./output/                                  Generated images (auto-created)

    Features:
        - Fully offline: configs are local; no network access during generation.
        - The model is loaded only once; type prompts continuously to generate in a row.
        - 4 GB VRAM friendly: fp16 + attention slicing, auto fallback to CPU offload on OOM.
"""

import os
import sys
import time

# ========== 路径配置（相对脚本所在目录，勿改） ==========
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "ChilloutMix-ni-fp16.safetensors")
CONFIG_DIR = os.path.join(BASE_DIR, "config")
OUT_DIR    = os.path.join(BASE_DIR, "output")
MODEL_URL  = "https://huggingface.co/AnonPerson/ChilloutMix/resolve/main/ChilloutMix-ni-fp16.safetensors"
# ========================================================

# ========== 出图参数（按需修改） ==========
WIDTH, HEIGHT = 512, 512      # 出图尺寸，4GB 显存建议不超过 512×512
STEPS         = 25            # 迭代步数，越大越精细也越慢
CFG           = 7.0           # 提示词遵循强度
SEED          = -1            # -1 = 每次随机；填固定数字 = 每次生成一样的图

NEGATIVE = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, "
    "extra digit, fewer digits, cropped, worst quality, low quality, "
    "normal quality, jpeg artifacts, signature, watermark, username, blurry"
)
# ========================================


def check_model():
    """检查模型是否就位，给出清晰的补救指引"""
    if os.path.isfile(MODEL_PATH):
        return True
    print("[错误] 找不到模型文件：")
    print("       " + MODEL_PATH)
    print("请把 ChilloutMix-ni-fp16.safetensors（约 2GB）放到 models 文件夹里。")
    print("下载地址：" + MODEL_URL)
    print("或命令行下载：huggingface-cli download AnonPerson/ChilloutMix "
          "ChilloutMix-ni-fp16.safetensors --local-dir models")
    return False


def build_pipe():
    """1. 离线加载模型，GPU 优先，显存不足自动退回 CPU offload"""
    import torch
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

    print("[1/2] 正在加载模型（约 2GB，十几秒）...", flush=True)
    pipe = StableDiffusionPipeline.from_single_file(
        MODEL_PATH,
        config=CONFIG_DIR,            # 用本地配置，全程离线
        local_files_only=True,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    mode = "GPU"
    try:
        pipe = pipe.to("cuda")
        pipe.enable_attention_slicing()
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
        mode = "CPU-offload"
    print(f"[1/2] 模型就绪，运行模式：{mode}", flush=True)
    return pipe, torch, mode


def generate(pipe, torch, mode, prompt):
    """2. 根据提示词生成一张图并保存，打印路径/耗时/种子"""
    os.makedirs(OUT_DIR, exist_ok=True)

    seed = torch.randint(0, 2**31 - 1, (1,)).item() if SEED == -1 else SEED
    device = "cuda" if mode == "GPU" else "cpu"
    gen = torch.Generator(device=device).manual_seed(seed)

    t0 = time.time()
    img = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=STEPS,
        guidance_scale=CFG,
        generator=gen,
    ).images[0]

    name = time.strftime("img_%Y%m%d_%H%M%S") + ".png"
    path = os.path.join(OUT_DIR, name)
    img.save(path)
    print(f"[2/2] 已保存：{path}", flush=True)
    print(f"       耗时 {time.time() - t0:.1f}s | 种子 {seed} | 提示词：{prompt}\n", flush=True)
    return path


def main():
    # 强制离线，避免代理波动影响
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if not check_model():
        sys.exit(1)

    pipe, torch, mode = build_pipe()

    # 命令行传参：生成一张就退出
    if len(sys.argv) > 1:
        generate(pipe, torch, mode, " ".join(sys.argv[1:]))
        return

    # 交互模式：模型只加载一次，可连续生成多张
    print("\n输入提示词后回车即开始生成；输入 q / quit / 退出 结束。")
    print(f"图片会保存到：{OUT_DIR}\n")
    while True:
        try:
            prompt = input("\n提示词> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not prompt:
            continue
        if prompt.lower() in ("q", "quit", "exit", "退出"):
            print("已退出。")
            break
        generate(pipe, torch, mode, prompt)


if __name__ == "__main__":
    main()
