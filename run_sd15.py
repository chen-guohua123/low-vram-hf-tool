# -*- coding: utf-8 -*-
"""
run_sd15.py —— 用 ChilloutMix(SD1.5) 单文件批量出图（内置 3 条示例提示词）

用法：
    python run_sd15.py                 # 用下面 PROMPTS 里的提示词批量出图
    python run_sd15.py "your prompt"   # 临时指定一句提示词，出一张

目录约定（全部相对本脚本所在文件夹，换电脑不用改路径）：
    ./models/ChilloutMix-ni-fp16.safetensors   模型权重（需自行放入，约 2GB）
    ./config/                                  SD1.5 离线配置（已随代码提供）
    ./output/                                  生成的图片（自动创建）

要点：
    1. from_single_file 直接吃 .safetensors 单文件，不需要 diffusers 目录结构
    2. fp16 + 注意力切片，4GB 显存刚好够（512x512）
    3. 显存吃紧时自动退回 CPU offload（慢一些但不会 OOM）

English:
    run_sd15.py — Batch image generation from a single-file ChilloutMix (SD1.5) model,
    with 3 built-in example prompts.

    Usage:
        python run_sd15.py                 # Batch-generate using the prompts in PROMPTS below
        python run_sd15.py "your prompt"   # Supply a one-off prompt and generate one image

    Directory layout (all paths relative to this script's folder — no need to change
    them when moving to another computer):
        ./models/ChilloutMix-ni-fp16.safetensors   Model weights (add yourself, ~2 GB)
        ./config/                                  SD1.5 offline configs (included)
        ./output/                                  Generated images (auto-created)

    Key points:
        1. from_single_file consumes a single .safetensors file directly — no diffusers
           directory structure required.
        2. fp16 + attention slicing fits comfortably in 4 GB VRAM (512x512).
        3. Automatically falls back to CPU offload when VRAM is tight (slower, but no OOM).
"""

import os
import sys
import time

# 强制离线：模型与配置均已落地，出图过程不访问网络
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ========== 路径配置（相对脚本所在目录，勿改） ==========
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "ChilloutMix-ni-fp16.safetensors")
CONFIG_DIR = os.path.join(BASE_DIR, "config")
OUT_DIR    = os.path.join(BASE_DIR, "output")
MODEL_URL  = "https://huggingface.co/AnonPerson/ChilloutMix/resolve/main/ChilloutMix-ni-fp16.safetensors"
# ========================================================

# ---------- 出图参数 ----------
WIDTH, HEIGHT = 512, 512
STEPS      = 25
CFG        = 7.0
SEED       = 20261213

NEGATIVE = ("lowres, bad anatomy, bad hands, text, error, missing fingers, "
            "extra digit, fewer digits, cropped, worst quality, low quality, "
            "normal quality, jpeg artifacts, signature, watermark, username, blurry")

# 想改提示词就改这里：文件名 -> 正向提示词
PROMPTS = {
    "01_portrait": "photo of a 25 year old woman, natural light, 85mm lens, "
                   "shallow depth of field, detailed skin texture, film grain, RAW photo",
    "02_street": "street photography of a rainy tokyo alley at night, neon signs, "
                 "reflections on wet asphalt, cinematic color grading, 35mm",
    "03_product": "product shot of a ceramic coffee cup on a wooden table, "
                  "soft window light, minimal background, high detail",
}
# ----------------------------


def check_model():
    """检查模型是否就位，给出清晰的补救指引"""
    if os.path.isfile(MODEL_PATH):
        return True
    print("[错误] 找不到模型文件：")
    print("       " + MODEL_PATH)
    print("请把 ChilloutMix-ni-fp16.safetensors（约 2GB）放到 models 文件夹里。")
    print("下载地址：" + MODEL_URL)
    return False


def main():
    prompt_arg = sys.argv[1] if len(sys.argv) > 1 else None

    if not check_model():
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)

    import torch
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

    print("[1/4] 加载模型（约 2GB，十几秒）...")
    t0 = time.time()
    pipe = StableDiffusionPipeline.from_single_file(
        MODEL_PATH,
        config=CONFIG_DIR,            # 用本地 config，全程离线
        local_files_only=True,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,          # 关闭 NSFW 检查器，省显存也省时间
        requires_safety_checker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # 4GB 显存策略：先整卡上 GPU，OOM 再退 CPU offload
    mode = "GPU"
    try:
        pipe = pipe.to("cuda")
        pipe.enable_attention_slicing()
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
        # 试跑一张 8 步的图探测显存，失败就走 offload
        _ = pipe("test", num_inference_steps=8, width=WIDTH, height=HEIGHT,
                 guidance_scale=CFG, output_type="latent")
        del _
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        print("[WARN] 显存不足，切换到 CPU offload 模式（会慢 2~3 倍）")
        torch.cuda.empty_cache()
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
        mode = "CPU-offload"
    print(f"[2/4] 模型就绪，用时 {time.time()-t0:.1f}s，运行模式：{mode}")

    gen = torch.Generator(device="cuda" if mode == "GPU" else "cpu").manual_seed(SEED)

    tasks = {f"custom_{SEED}": prompt_arg} if prompt_arg else PROMPTS
    print(f"[3/4] 开始出图，共 {len(tasks)} 张：{WIDTH}x{HEIGHT} / {STEPS} steps / cfg {CFG}")

    for name, prompt in tasks.items():
        t1 = time.time()
        img = pipe(prompt=prompt, negative_prompt=NEGATIVE,
                   width=WIDTH, height=HEIGHT, num_inference_steps=STEPS,
                   guidance_scale=CFG, generator=gen).images[0]
        path = os.path.join(OUT_DIR, f"{name}.png")
        img.save(path)
        print(f"  [OK] {path}  ({time.time()-t1:.1f}s)")
        print(f"       提示词: {prompt}")

    print("[4/4] 完成，输出目录：", OUT_DIR)
    print("想换提示词：直接改脚本里的 PROMPTS，或 python run_sd15.py \"一句话描述\"")


if __name__ == "__main__":
    main()
