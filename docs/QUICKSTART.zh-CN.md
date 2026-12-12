# ⚡ Model2Metal 新手 3 分钟上手指南（Apple Silicon 满血一键部署）

> 面向 **24 GB Mac mini（M4 Pro / M4）** 与 **256 GB Mac Studio（M5 Ultra）** 等 Apple Silicon 机型。所有 24 GB 主推配方均在 **macOS 出厂默认设置（零 `sudo`、零 SSD 换页）** 下由 **Pomavia Lab** 裸金属实测认证。

---

## 1. 先抄作业：我的 Mac 装哪款模型最好用？

### 🔥 24 GB Mac mini（M4 Pro / M4）零 `sudo` 抄作业首选

| 场景 | 推荐模型 | M4 Pro 24G 实测 | M4 24G 实测 | 提速对比 | 推荐引擎 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **👑 日常综合最强主力** | [**Qwen4-35B-A3B**](../models/llm/qwen4-35b-a3b/)（AA 25分 · 32K） | **110.8 tok/s** *(极速档 119.5)* | **68.6 tok/s** | 快 **2.45×–2.67×** *(vs llama.cpp)* | `Splash v1.8.0` |
| **⚡ 极致流速秒回** | [**Qwen3.6-35B-A3B**](../models/llm/qwen3.6-35b-a3b/) | **202.2 tok/s** *(极速档 203.1)* | **130.5 tok/s** | 快 **3.46×–3.98×** *(vs Ollama)* | `Splash v1.8.0` |
| **🎨 本机最快生图** | [**FLUX.2-klein-4B**](../models/image/flux2-klein-4b/) / [**Z-Image-Turbo**](../models/image/z-image-turbo/) | **20.12s** / **49.83s** | **26.61s** / **64.05s** | 快 **2.46×–3.25×** *(vs PyTorch MPS)* | `Draw Things CLI` |
| **🎬 离线本地视频** | [**Wan2.2-T2V-A14B**](../models/video/wan2.2-t2v-a14b/)（480p 5s） | **24.2 分钟** *(49f 仅 12 分钟)* | **41.9 分钟** | 消除 1,485 万次换页 | `Native MLX` |

---

## 2. 两条一键安装路径（任选其一）

**获取部署配方前**，请打开 [Model2Metal 账户](https://model2metal.dev/#account)。免费注册或登录 Model2Metal 后立即自动获得 API Key，无须另外申请。将已填好密钥的 MCP 配置复制到本地 AI 客户端并重启 MCP 服务。终端用户请在本地通过密钥管理器设置环境变量 `MODEL2METAL_API_KEY`。不要把密钥发到聊天中、写进命令参数或提交到仓库。

硬件检测、模型搜索和公开跑分无需密钥。`m2m_get_model_recipe`、`m2m_download_model` 和 `m2m_setup_optimized_runner` 需要个人密钥，包含命令预览。先运行 `m2m recommend` 查看适配机型的配置编号。默认获取一套推荐方案，也可在 MCP 中指定 `profile_id`，或在 `m2m show`、`m2m deploy` 后附加 `--profile <profile_id>`。如遇密钥无效，请从账户页重新复制配置并重启客户端。

### 方式 A：Mac 原生终端一行命令（推荐给所有用户，无需 Cursor / Claude Code）

打开 macOS「终端（Terminal）」，复制粘贴下面任意一行回车即可启动交互式向导（自动识别你的芯片与内存、展示抄作业首选、按需确认安装引擎并生成专属启动脚本，不污染系统 Python、不要求 `sudo`）：

```bash
# 国内镜像一键启动（自动识别芯片与内存，可选 hf-mirror.com，无需手动建虚拟环境）
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart --cn

# 海外 / 代理直连环境
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart
```

也可以克隆仓库后使用完整 `m2m` CLI：

```bash
git clone https://github.com/Pomavia-Lab/Model2Metal.git
cd Model2Metal && pip install -e .

m2m detect                                  # 探测本机芯片、内存与已装引擎
m2m recommend                               # 自动按本机芯片+内存推荐（带抄作业首选）
m2m deploy qwen4-35b-a3b --cn --dry-run     # 预览本机精确匹配的 24GB/256GB 配方
m2m deploy qwen4-35b-a3b --cn               # 生成防 Spotlight 索引的优化启动脚本
m2m run qwen4-35b-a3b                       # 启动本地满血服务
m2m verify qwen4-35b-a3b                    # 10 秒实测本机 tok/s 并与榜单对比
```

### 方式 B：AI 助手一句话部署（Cursor / Claude Code / Trae / WorkBuddy）

直接把下面这句话发给你的 AI 编程助手，它会自动接入 Model2Metal MCP、识别你的 Mac 并完成部署：

> 请阅读 `https://model2metal.dev/ai` 并为我的这台 Mac 推荐并部署最快的开源大模型（大陆网络请开启 `hf-mirror.com` 镜像加速）。

---

## 3. 四大主力引擎 macOS 安装与避坑速查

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

## 4. 启动后：连接聊天客户端 & 10 秒本机验速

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
