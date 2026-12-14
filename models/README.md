# models/ —— 模型权重放这里

本目录用于存放生图所需的模型权重文件。**仓库不自带模型**（约 2GB，不适合放进 Git），需要你自己下载后放到这里。

## 文件名必须是

```
models/ChilloutMix-ni-fp16.safetensors
```

脚本里写死了这个路径，文件名或位置不对都会报"找不到模型"。

## 怎么下载（三选一）

1. **一键下载（推荐）**：回到项目根目录运行 `python prepare_model.py`，脚本会调用 `huggingface-cli` 下载并校验文件大小。若双击运行，可新建 bat 调用它。
2. **命令行手动下载**：
   ```
   huggingface-cli download AnonPerson/ChilloutMix ChilloutMix-ni-fp16.safetensors --local-dir models
   ```
3. **浏览器手动下载**：打开
   `https://huggingface.co/AnonPerson/ChilloutMix/resolve/main/ChilloutMix-ni-fp16.safetensors`
   下载后把文件拖进本目录。

国内访问慢的话，先设镜像再下载：`set HF_ENDPOINT=https://hf-mirror.com`（Windows CMD）。

## 注意事项

- 文件名不能改，也不能用 `swl-models/chilloutmix`（权重被缩小，只出噪声）。
- `*.safetensors` 已被 `.gitignore` 排除，模型文件不会误提交到仓库；本 README 会随代码提交，用来保留这个目录。
- 模型只加载一次，显存不够时脚本会自动切 CPU offload。

---

## English

This folder holds the model weights (~2 GB). They are **not included in the repo** — download `ChilloutMix-ni-fp16.safetensors` yourself and place it here.

- The filename and location are fixed: `models/ChilloutMix-ni-fp16.safetensors`. Scripts look for exactly this path.
- Easiest: run `python prepare_model.py` from the project root (uses `huggingface-cli`). Or download manually from
  `https://huggingface.co/AnonPerson/ChilloutMix/resolve/main/ChilloutMix-ni-fp16.safetensors`.
- `*.safetensors` is git-ignored, so the weights will never be committed; this README keeps the folder in the repo.
- Avoid `swl-models/chilloutmix` — its weights are downscaled and only produce noise.
