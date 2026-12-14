# 离线文生图工具包（ChilloutMix / SD1.5）

一个开箱即用的本地生图小工具：代码、配置全在这里，**只需自备一个约 2GB 的模型文件**，双击 bat 即可出图，全程离线。适配 4GB 显存的消费级显卡（本机 RTX 3050 Laptop 实测）。

> 本仓库只放脚本、配置与文档。**不含模型权重**（约 2GB，不适合放进 Git 仓库），需自行下载后放到 `models` 文件夹。

> **定位说明**：本工具与模型仅供个人学习与娱乐使用，非生产级方案。受 4GB 显存与单一 SD1.5 模型（ChilloutMix）限制，出图分辨率、细节与可控性均有限，**不适合商业用途**；模型权重遵循原作者许可证（ChilloutMix 明确禁止商用）。

## 目录结构

```
low-vram-hf-tool/
├── README.md                  本文件
├── requirements.txt           Python 依赖清单
├── .gitignore                 排除模型权重与生成的图片
├── 双击生图.bat                【推荐】交互式：输入提示词连续出图
├── 双击批量生图.bat            批量示例：一次出 3 张示例图
├── quick_gen.py                交互式生图主脚本
├── run_sd15.py                 批量生图脚本
├── prepare_model.py            一键下载模型（调用 huggingface-cli）
├── models/                     ★ 把模型文件放到这里（见下方步骤 2）
│   ├── README.md               模型目录说明
│   └── ChilloutMix-ni-fp16.safetensors   （需自行下载，约 2GB）
├── config/                     SD1.5 离线配置（已随代码提供，勿删勿改）
└── output/                     生成的图片（运行后自动创建）
```

所有路径都**相对脚本所在文件夹**，整个文件夹拷到任何位置、任何电脑都能用，无需改代码里的路径。

## 三步上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

CUDA 版 torch 请按本机 CUDA 版本到 [PyTorch 官网](https://pytorch.org/) 选择对应命令安装。

### 2. 放入模型

下载 `AnonPerson/ChilloutMix` 的 `ChilloutMix-ni-fp16.safetensors`（约 2GB），放到 `models` 文件夹里：

```
models\ChilloutMix-ni-fp16.safetensors
```

下载方式任选其一：

- **一键下载（推荐）**：`python prepare_model.py`，自动下载并校验（底层调用 `huggingface-cli`，需先 `pip install -U huggingface_hub`）。
- 命令行（需先装 `huggingface-cli`）：
  ```
  huggingface-cli download AnonPerson/ChilloutMix ChilloutMix-ni-fp16.safetensors --local-dir models
  ```
- 或浏览器打开下载地址手动下载后拖进 `models` 文件夹：
  `https://huggingface.co/AnonPerson/ChilloutMix/resolve/main/ChilloutMix-ni-fp16.safetensors`

> 国内网络慢可先设镜像：`set HF_ENDPOINT=https://hf-mirror.com`，三种方式都适用。详见 `models/README.md`。

> 注意：另一个常见的 `swl-models/chilloutmix` 文件是坏的（权重被缩小，只能出噪声），**不要用**。

### 3. 出图

- **方式 A（推荐）**：双击 `双击生图.bat` → 输入英文提示词回车 → 图片存到 `output` 文件夹。可连续输入多句，输入 `q` 退出。
- **方式 B**：双击 `双击批量生图.bat`，一次生成 3 张示例图。
- **方式 C**：命令行指定提示词，生成一张：
  ```
  python quick_gen.py "a golden retriever puppy sitting on grass, photorealistic"
  ```

## 可调参数

在 `quick_gen.py` / `run_sd15.py` 顶部的「出图参数」区修改：

| 参数 | 含义 | 建议 |
|------|------|------|
| `WIDTH, HEIGHT` | 出图尺寸 | 4GB 显存保持 512×512 |
| `STEPS` | 迭代步数 | 25 够用；调大更精细但更慢 |
| `CFG` | 提示词遵循强度 | 7.0 |
| `SEED` | 随机种子 | `-1` 每次随机；填固定数字可复现同一张图 |
| `NEGATIVE` | 负向提示词 | 已过滤低质量/畸形手/水印等 |

批量脚本的示例提示词在 `PROMPTS` 字典里，按「文件名 → 提示词」格式，随时增删。

## 常见问题

- **提示找不到模型**：确认模型文件名为 `ChilloutMix-ni-fp16.safetensors` 且确实在 `models` 文件夹内。
- **显存不足报错**：脚本会自动切到 CPU offload 模式，不会崩，只是慢 2~3 倍；也可把尺寸降到 512×512 以下。
- **出的图是噪声**：多半用了坏的 `swl-models/chilloutmix` 文件，换成本文指定的模型。
- **换电脑后 bat 闪退**：确认已用 `pip install -r requirements.txt` 装好依赖，且 python 在 PATH 中。

## 参考项目

本工具的思路借鉴了社区已有的方案，在此致谢。若你需要功能更全的图形界面，可优先考虑它们：

- [diffusers 官方文档 · Single file loading](https://huggingface.co/docs/diffusers/api/loaders/single_file)：`from_single_file()` 加载单文件 safetensors 的官方方案，本工具的核心加载方式即源于此。
- [AUTOMATIC1111/stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui)：功能最全的本地 SD 网页界面，支持 4~6GB 显存的 `--medvram` / `--lowvram` 模式，生态与插件最丰富。
- [lllyasviel/Fooocus](https://github.com/lllyasviel/Fooocus)：主打"只填提示词"的极简出图，4GB 显存可跑，内置提示词增强；开箱即用程度更高，但体量更大、首次需下载约 7GB 模型。
- [robjsliwa/mlx-sd-single-file-models](https://github.com/robjsliwa/mlx-sd-single-file-models)：苹果 MLX 平台的单文件模型加载示例，`txt2image.py` / `image2image.py` 的结构与本工具类似。

**本工具的定位**：不做大而全的界面，只保留两个脚本 + 两个 bat，全部路径相对化、拷到任意目录即可运行，专为 4GB 显存和单个 SD1.5 模型调好参数（fp16 + 注意力切片 + OOM 自动 CPU offload），适合作为轻量、可移植、便于教学的出图小工具。

## License

脚本仅供学习交流使用。模型权重版权归原作者所有，请遵守对应模型的许可证。

---

# English

A ready-to-use local text-to-image toolkit: scripts, configs and docs are all here — you only need to bring one ~2 GB model file. Double-click a `.bat` and you are generating images, fully offline. Tuned for consumer GPUs with 4 GB of VRAM (tested on an RTX 3050 Laptop).

> This repo contains only scripts, configs and docs. **No model weights included** (~2 GB, not suitable for a Git repo). Download the model yourself and place it in the `models` folder.

> **Scope & limitations**: For personal study and entertainment only — not a production-grade solution. Constrained by 4 GB VRAM and a single SD1.5 model (ChilloutMix), output resolution, detail and controllability are limited. **Not for commercial use**; the model remains subject to the original author's license (ChilloutMix explicitly prohibits commercial use).

## Directory Structure

```
low-vram-hf-tool/
├── README.md                   This file (Chinese + English)
├── requirements.txt            Python dependencies
├── .gitignore                  Excludes model weights and generated images
├── 双击生图.bat                 [Recommended] Interactive: type prompts to generate continuously
├── 双击批量生图.bat             Batch example: generate 3 sample images at once
├── quick_gen.py                Interactive image-generation script
├── run_sd15.py                 Batch image-generation script
├── prepare_model.py            One-click model download (wraps huggingface-cli)
├── models/                     ★ Put the model file here (see Step 2)
│   ├── README.md               Notes about the model folder
│   └── ChilloutMix-ni-fp16.safetensors   (download yourself, ~2 GB)
├── config/                     SD1.5 offline configs (included, do not delete or modify)
└── output/                     Generated images (created automatically on first run)
```

All paths are **relative to the script's own folder** — copy this folder anywhere, on any computer, and it works without editing any paths in the code.

## Quick Start (3 Steps)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Install the CUDA build of torch according to your local CUDA version — pick the right command on the [PyTorch website](https://pytorch.org/).

### 2. Add the model

Download `ChilloutMix-ni-fp16.safetensors` (about 2 GB) from `AnonPerson/ChilloutMix` and place it in `models`:

```
models\ChilloutMix-ni-fp16.safetensors
```

Either download method works:

- **One-click (recommended)**: `python prepare_model.py` — downloads and verifies automatically (wraps `huggingface-cli`; install first with `pip install -U huggingface_hub`).
- Command line (requires `huggingface-cli` installed):
  ```
  huggingface-cli download AnonPerson/ChilloutMix ChilloutMix-ni-fp16.safetensors --local-dir models
  ```
- Or open the URL in a browser, download the file manually and drop it into `models`:
  `https://huggingface.co/AnonPerson/ChilloutMix/resolve/main/ChilloutMix-ni-fp16.safetensors`

> On slow networks, set a mirror first: `set HF_ENDPOINT=https://hf-mirror.com` — works for all three methods. See `models/README.md` for details.

> Note: the other common variant `swl-models/chilloutmix` is broken (weights are downscaled and produce only noise). **Do not use it.**

### 3. Generate images

- **Option A (recommended)**: double-click `双击生图.bat` → type an English prompt and press Enter → the image is saved to `output`. You can type multiple prompts in a row; enter `q` to quit.
- **Option B**: double-click `双击批量生图.bat` to generate 3 sample images in one run.
- **Option C**: pass a prompt on the command line to generate a single image:
  ```
  python quick_gen.py "a golden retriever puppy sitting on grass, photorealistic"
  ```

## Tunable Parameters

Edit the "generation parameters" block at the top of `quick_gen.py` / `run_sd15.py`:

| Parameter | Meaning | Suggestion |
|-----------|---------|------------|
| `WIDTH, HEIGHT` | Output resolution | Keep 512×512 on 4 GB VRAM |
| `STEPS` | Inference steps | 25 is plenty; higher = finer but slower |
| `CFG` | Prompt adherence | 7.0 |
| `SEED` | Random seed | `-1` = random each time; a fixed number = reproducible output |
| `NEGATIVE` | Negative prompt | Already filters low quality / malformed hands / watermarks, etc. |

Sample prompts in the batch script live in the `PROMPTS` dict, in `filename → prompt` form — add or remove freely.

## FAQ

- **"Model not found"**: make sure the file is named `ChilloutMix-ni-fp16.safetensors` and actually sits inside `models`.
- **Out-of-memory error**: the script automatically falls back to CPU offload — it won't crash, just 2–3× slower. You can also lower the resolution below 512×512.
- **Output is just noise**: most likely you used the broken `swl-models/chilloutmix` file. Switch to the model specified above.
- **`.bat` flashes and closes on another PC**: confirm you ran `pip install -r requirements.txt` and that `python` is on PATH.

## References

The design of this tool draws on existing community solutions — thanks to them. If you need a fuller graphical interface, consider these first:

- [Diffusers docs · Single file loading](https://huggingface.co/docs/diffusers/api/loaders/single_file): official `from_single_file()` approach for loading single-file safetensors — the core loading method of this tool comes from here.
- [AUTOMATIC1111/stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui): the most full-featured local SD web UI, with `--medvram` / `--lowvram` modes for 4–6 GB VRAM and the richest ecosystem.
- [lllyasviel/Fooocus](https://github.com/lllyasviel/Fooocus): a minimal "just type a prompt" experience that runs on 4 GB VRAM with built-in prompt enhancement — more ready-to-use, but heavier and requires ~7 GB of models on first download.
- [robjsliwa/mlx-sd-single-file-models](https://github.com/robjsliwa/mlx-sd-single-file-models): single-file model loading examples for Apple MLX; the structure of `txt2image.py` / `image2image.py` is similar to this tool.

**Positioning of this tool**: no big all-in-one UI — just two scripts and two `.bat` files, all paths relative, runnable from any directory. Pre-tuned for 4 GB VRAM and a single SD1.5 model (fp16 + attention slicing + automatic OOM→CPU-offload), making it a lightweight, portable, teaching-friendly image-generation utility.

## License

The scripts are for study and exchange only. Model weights remain the copyright of their original authors — please comply with the corresponding model license.
