# 在 Mac 上应用调优方案

1. 在[模型库](https://model2metal.dev/zh-cn/models/?utm_source=github&utm_medium=docs)选择机型和模型，找到对应的实测记录，点「应用」。
2. 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 并登录。用 AI 助手时，把 MCP 配置粘贴到客户端的私有设置，重启服务后只发送单独的指令。没有 AI 助手时，选「终端」，复制一条命令运行，按提示输入密钥。不要把密钥或配置发到聊天里。
3. 核对系统要求、可用磁盘和下载量。确认后再下载和启动，收到有效回复或看到能打开的样片才算完成。

<details><summary>没有 MCP 客户端？用终端启动</summary>

登录后按向导提示输入密钥。先预览，再将 `--dry-run` 换成 `--start`。确认下载后可选择启动并验证首次输出。视频解码需要 ffmpeg。

```bash
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart --cn --dry-run
```

## 四大主力引擎 macOS 安装与避坑速查

### ① `Splash`（24 GB 档 LLM 绝对主力，自带 DFlash 2 与自动拉取量化权重）

```bash
brew install incoai/tap/splash
```

- **自动拉取权重 + 镜像说明**：`Splash` 支持直接传入 `--model unsloth/...:UD-IQ3_XXS`，**首次启动时自动拉取**所需量化分片和草稿头（**无需**提前下载 36 GB 完整仓库）。大陆无代理环境可加 `HF_ENDPOINT=https://hf-mirror.com`（也支持自定义 `HF_ENDPOINT`，实际下载速度受运营商与镜像回源影响）。
- **macOS 与芯片硬门槛**：`Splash v1.8.0`（Metal 4 MPP）原生硬要求 **macOS 26.4+ / 27+** 且 **Apple M3 及以上芯片**（不支持 M1/M2）；停留在 **macOS 26.3.x** 可升级系统或按 [`model2metal/patches/splash_macos26_3_build.patch`](../model2metal/patches/splash_macos26_3_build.patch) 源码编译。**macOS 14/15 或 M1/M2 用户**运行 `m2m recommend` / MCP 会自动匹配零换页 `llama.cpp`（`macOS 14+`）或 `oMLX`（`macOS 15+`）兼容方案。
- **24 GB 零换页启动示例（`Qwen4-35B-A3B` 32K 上下文）**：
  ```bash
  HF_ENDPOINT=https://hf-mirror.com splash serve \
    --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS \
    --draft-model incoai/Qwen4-35B-A3B-DFlash2 \
    --language-only --max-context 32768 --kv-format nvfp4 \
    --max-memory 18G --host 127.0.0.1 --port 8000
  ```

### ② `oMLX`（24 GB `Gemma-4-26B` 与 256 GB 全栈旗舰引擎）

```bash
# 常规模型（Gemma-4-26B / Qwen4 / Qwen3.6 / Qwen3.8 / Inkling）
pip install "omlx==0.8.6rc1"

# DeepSeek-V4.1-Flash 与 GLM-5.3-Flash 请锁定 0.8.3（规避 0.8.6rc1 回归）
pip install "omlx==0.8.3"
```

- **系统要求**：`oMLX` 要求 **macOS 15.0+（Sequoia）**，支持全系 Apple Silicon（M1+）。运行 `m2m deploy gemma-4-26b-a4b --cn` 会自动生成 `m2m_omlx_settings.json`、`m2m_omlx_recipe.txt` 和 `run_m2m_optimized.sh`，自动挂载 `omlx_kv_roll_fix` 2 行长上下文补丁，并自动写入 Q4 草稿量化 + TurboQuant KV 参数。

### ③ `Draw Things CLI`（24 GB 最快本地生图：`FLUX.2-klein-4B` `20.1s`、`Z-Image-Turbo` `49.8s`）

```bash
brew install drawthingsai/draw-things/draw-things-cli
```

- **系统要求**：`Draw Things CLI` 要求 **macOS 15.0+（Sequoia）**（Apple Silicon M1+）。引擎使用硬件加速的 `i8x` `.ckpt` 权重（首次启动自动拉取，或直接复用 Draw Things macOS App 的 Models 目录），无需下载几十 GB 的 PyTorch Diffusers BF16 权重。
- 示例：
  ```bash
  draw-things-cli generate --model flux_2_klein_4b_i8x.ckpt \
    --prompt "A cinematic studio photo of a sleek silver Mac mini on oak desk" \
    --steps 4 --width 1024 --height 1024 --seed 42 --output out.png && open out.png
  ```

### ④ `mflux` + Model2Metal 两阶段零换页生图（`FLUX.2-klein-9B`、`Qwen-Image-2.1`、无损 BF16）

```bash
pip install "mflux==0.24.0" "mlx>=0.32.5"
```

- **系统要求**：`mflux`（`MLX >= 0.32.5`）与 `llama.cpp` 均支持 **macOS 14.0+（Sonoma）** 全系 Apple Silicon（M1–M6）。直接运行包内集成的两阶段运行器（先编码 Prompt 后彻底释放 Text Encoder，再加载 DiT，彻底解决 `mflux #832` 24GB 换页卡死）：
  ```bash
  python3 -m model2metal.runners.dit_2stage \
    --arch flux2-9b --model-dir ~/Models/flux2-klein-9b \
    --quantize 4 --steps 4 --width 1024 --height 1024 \
    --prompt "A tranquil Japanese courtyard in autumn" --out-png out.png && open out.png
  ```

---

## 启动后：连接聊天客户端 & 10 秒本机验速

当 `Splash` 或 `oMLX` 在 `http://127.0.0.1:8000` 启动后，你会获得一个标准的 **OpenAI 兼容本地接口**：

1. **Cherry Studio / Chatbox / Open WebUI 配置**：
   - 模型提供商选择 **OpenAI 兼容（OpenAI Compatible）**
   - API 地址（Base URL）填写：`http://127.0.0.1:8000/v1`
   - API Key 任意填写（例如 `m2m`）
   - 点击「获取模型列表」即可直接开始本地满速对话。
2. **一行命令 10 秒验速（亲眼核对你的 Mac 提速倍数）**：
   ```bash
   m2m verify qwen4-35b-a3b --url http://127.0.0.1:8000/v1
   ```
   终端会自动测出本机首字延迟（TTFT）与生成流速（`tok/s`），并直接对比开箱基线（Ollama / llama.cpp）与 Pomavia Lab 同机型实测标杆！

</details>
