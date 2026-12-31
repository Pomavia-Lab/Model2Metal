# Model2Metal

查看你的 Mac 跑本地 AI 有多快，复现实测，或用自己的结果挑战纪录。

**[查我的 Mac](https://model2metal.dev/zh-cn/?utm_source=github&utm_medium=readme_hero#picker)　·　[查模型](https://model2metal.dev/zh-cn/models/?utm_source=github&utm_medium=readme_hero)　·　[购机顾问](https://model2metal.dev/zh-cn/mac/?utm_source=github&utm_medium=readme_hero)　·　[实测研究](https://model2metal.dev/zh-cn/guides/?utm_source=github&utm_medium=readme_hero)　·　[快速上手](https://model2metal.dev/zh-cn/mcp/?utm_source=github&utm_medium=readme_hero)**

用 **Star** 收藏最新模型实测、引擎提速与购机建议。要接收新版通知，在 **Watch → Custom** 中勾选 **Releases**。

[English](README.md) · 简体中文

<!-- M2M:WHATS_NEW:START -->
### Qwen4-35B-A3B

| Mac | 解码速度 | 口径 | 测试日期 |
| --- | ---: | --- | --- |
| M4 · 16 GB | [55.7 tok/s](https://model2metal.dev/zh-cn/models/qwen4-35b-a3b/?utm_source=github&utm_medium=readme_table#result-8382462133851edfb797e702) | v1.1 多任务均速 | 2026-12-11 |
| M4 · 24 GB | [68.6 tok/s](https://model2metal.dev/zh-cn/models/qwen4-35b-a3b/?utm_source=github&utm_medium=readme_table#result-cab0ded98cfff5705379073b) | v1.0 历史峰值 | 2026-12-09 |
| M5 Ultra · 256 GB | [345.4 tok/s](https://model2metal.dev/zh-cn/models/qwen4-35b-a3b/?utm_source=github&utm_medium=readme_table#result-45bc4b92a32b446c1d523698) | v1.0 历史峰值 | 2026-12-08 |

峰值与均速不能直接比较。点击速度查看对应实测。

### 最近三次实测

- **`2026-12-30` · Apple M5 Ultra · 96 GB**（*14 款模型 / 50 套实测配置*）：[**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-96g-splash-mlx-4bit-noane-256k.yaml) **676.9 tok/s** v2.0 (1.82×) 等共 14 款模型
- **`2026-12-24` · Apple M6 · 24 GB**（*12 款模型 / 31 套实测配置*）：[**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/profiles/m6-24g-splash-mlx-4bit-noane-32k.yaml) **122.5 tok/s** v2.0 (2.04×) 等共 12 款模型
- **`2026-12-23` · Apple M4 Max · 128 GB**（*15 款模型 / 39 套实测配置*）：[**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/profiles/m4-max-128g-splash-mlx-4bit-ane-64k.yaml) **349.3 tok/s** v2.0 (3.64×) 等共 15 款模型

> 以上动态由 `m2m leaderboard` 自动从 `models/*/*/profiles/*.yaml` 提取更新 · 查看完整历史请访问 **[全机型矩阵 MATRIX.md](MATRIX.md)** · **[全量榜单 LEADERBOARD.md](LEADERBOARD.md)** · **[永久贡献者账本 CONTRIBUTORS.md](CONTRIBUTORS.md)**。
<!-- M2M:WHATS_NEW:END -->

## 在 Mac 上应用调优方案

1. 在[模型库](https://model2metal.dev/zh-cn/models/?utm_source=github&utm_medium=readme_apply)选择机型和模型，找到对应的实测记录，点「应用」。
2. 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 并登录。用 AI 助手时，把 MCP 配置粘贴到客户端的私有设置，重启服务后只发送单独的指令。没有 AI 助手时，选「终端」，复制一条命令运行，按提示输入密钥。不要把密钥或配置发到聊天里。
3. 核对系统要求、可用磁盘和下载量。确认后再下载和启动，收到有效回复或看到能打开的样片才算完成。

[终端与安装帮助](docs/QUICKSTART.zh-CN.md) · [Matrix](MATRIX.md) · [Leaderboard](LEADERBOARD.md)

[提交实测](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=submit-benchmark.yml) · [申请测试机型](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=request-mac-hardware.yml) · [申请测试模型](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=request-model.yml) · [挑战纪录](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=beat-this-speed.yml)

社区自报结果先标为待复验。Pomavia Lab 真机复验通过后，成绩和署名进入[永久账本](CONTRIBUTORS.md)。

## 实测研究与选型指南

<!-- M2M:GUIDES:START -->
基于 **13 款已核验 Apple Silicon 真机**、**18 款模型**与 **391 套实测配置**沉淀的专题研究 —— 完整目录见 **[Model2Metal 实测研究](https://model2metal.dev/zh-cn/guides/?utm_source=github&utm_medium=readme_guides)**：

- **[Mac 本地大模型内存配置指南（16 GB–256 GB）](https://model2metal.dev/zh-cn/guides/mac-local-llm-guide/?utm_source=github&utm_medium=readme_guides)** — 覆盖 16 GB 至 256 GB 已测机型的统一内存选型、零换页边界、带宽缩放规律与量化取舍。
- **[Apple Silicon 本地 AI 推理引擎横评](https://model2metal.dev/zh-cn/guides/mac-llm-engines-comparison/?utm_source=github&utm_medium=readme_guides)** — 同机冷缓存对比 oMLX、Splash、llama.cpp、mlx-lm、Ollama、LM Studio、mflux 与 Draw Things 的实测表现与适用边界。
- **[Apple Silicon 本地大模型调优指南](https://model2metal.dev/zh-cn/guides/apple-silicon-llm-tuning/?utm_source=github&utm_medium=readme_guides)** — 系统拆解内存带宽屋顶线、Wired 显存上限、KV Cache 量化、质量门禁与投机解码原理。
- **[Mac 跑本地 AI 购机指南](https://model2metal.dev/zh-cn/guides/mac-m4-m4-pro-buying-guide/?utm_source=github&utm_medium=readme_guides)** — 基于实测数据对比 16 GB 与 24 GB、M4 / M4 Pro / M4 Max / M6、M1/M2 Max 及 M5 Ultra 各档位投入产出边界。
<!-- M2M:GUIDES:END -->

<!-- M2M:BADGES:START -->
[![Website](https://img.shields.io/badge/官网交互榜单-model2metal.dev-0ea5e9.svg)](https://model2metal.dev/zh-cn/?utm_source=github&utm_medium=readme_hero)
[![CI](https://github.com/Pomavia-Lab/Model2Metal/actions/workflows/ci.yml/badge.svg)](https://github.com/Pomavia-Lab/Model2Metal/actions/workflows/ci.yml)
[![Verification Lab](https://img.shields.io/badge/官方真机测试方-Pomavia_Lab-10b981.svg)](https://pomavia.com)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Apple_Silicon_(M1--M6)-black.svg?logo=apple)](docs/laws/01-system-baseline.md)
[![Models](https://img.shields.io/badge/前沿模型-18_款已收录-brightgreen.svg)](LEADERBOARD.md)
[![Profiles](https://img.shields.io/badge/Pomavia_真机核验-391_套配置-orange.svg)](CONTRIBUTORS.md)
[![Hardware](https://img.shields.io/badge/已点亮真机-13_款_Mac_机型-8b5cf6.svg)](MATRIX.md)
[![PRs Welcome](https://img.shields.io/badge/欢迎社区共建-PR_Welcome-ff69b4.svg)](CONTRIBUTING.md)
<!-- M2M:BADGES:END -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/hero-attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/hero-attribution-waterfall-light.svg" />
    <img alt="Model2Metal 阶梯归因瀑布图与 Apple Silicon 物理屋脊线遥测" src="docs/charts/hero-attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/hero-silicon-scaling-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/hero-silicon-scaling-light.svg" />
    <img alt="Qwen4-35B-A3B 跨 8 档已核验 Apple Silicon 真机效率缩放矩阵" src="docs/charts/hero-silicon-scaling-light.svg" width="100%" />
  </picture>
</p>

> ### 🛠️ **有更快的 Metal / GGUF / MLX 调优配方？一次提交 → Pomavia Lab 免费 8+ 档真机裸金属复现与永久署名工程图卡**
>
> 手头只有 **1 台自用 Mac**？只需提交可复现的引擎参数配方、量化配置、Python 运行时 Hook、权重手术脚本或 Metal/C++ `.patch` —— **[Pomavia Lab](https://pomavia.com)** 免费在 **8+ 档物理 Apple Silicon 真机集群**（`M4 16GB` → `M6 16GB` → `M4 / M4 Pro 24GB` → `M2 Max 32GB` → `M4 Max 36GB` → `M1 Max 64GB` → `M5 Ultra 256GB`）执行冷缓存、零换页 `m2m bench` 标准复现：
> - **5 分钟低门槛准入与同赛道公平守擂**：本机跑完 `m2m bench ... --mode quick` + `m2m certify --profile` 即可提交，严格按 **`(chip_family, ram_gb, precision_tier, requires_sudo)` 四维同赛道**公平评比。
> - **实验室盖章工程图卡与永久署名**：复现通过即授予 `verified_by: Pomavia Lab`、自动生成专属矢量遥测图纸，并将你的 `@contributor` 永久写入 **[CONTRIBUTORS.md](CONTRIBUTORS.md)**、**[LEADERBOARD.md](LEADERBOARD.md)** 与 **[model2metal.dev](https://model2metal.dev/zh-cn/?utm_source=github&utm_medium=readme_hero)**。
> - 👉 **[提交调优配方与代码补丁（`CONTRIBUTING.md`）](CONTRIBUTING.md)** · **[阅读 `M2M-OCP` v2 五重准入认证规范（`docs/OPTIMIZATION_AND_CERTIFICATION.md`）](docs/OPTIMIZATION_AND_CERTIFICATION.md)**

---

## 为什么做 Model2Metal？

Apple Silicon 的模型优化经验长期散落在 Reddit、Discord、GitHub Issue 和过时的 M1–M3 博客里，更致命的是许多旧经验在 **M4 / M5 上会反向拖慢速度**（例如 M5 上开双 ANE 比纯 GPU `Q4A8` 慢 **57%**；MLA/GDN 架构盲目开 KV 量化反而掉速 **10%–38%**；`pi-H3 1.5` 直接跑 macOS MPS 会撞 `MPSGraph INT_MAX` 崩溃或出灰格噪点）。

**Model2Metal** 是一个**可执行、可校验、以模型为一级目录**的开源优化库：
- **每个模型一个独立目录**（`models/<llm|image|video>/<model-slug>/`）：包含避坑指南 `README.md`、结构化元数据 `meta.yaml`、按芯片/内存分档的 `profiles/*.yaml`（附可一键复现的 `omlx-recipe`、`Splash` / `Draw Things` / `llama-server` / `mflux` 启动命令与脚本）。
- **真代码补丁直接可用**（`model2metal/patches/`）：开源我们实测验证的 `SolH3SwiGLU` 16K 分块补丁（修 `MPSGraph INT_MAX`）、95 KB 实时 AdaLN 低秩折叠（省 **26 GB** 显存）、`Wan2.2` `lightx2v` 4 步融合断言 + BF16 VAE 瘦身（省 **18 GB**）与 `kv_roll.py` 2 行 64K 暴跌修复（**+71.6%**）。
- **统一 `m2m` CLI**：自动识别本机芯片与内存、推荐能满血运行的配方、生成安全 `wired_limit_mb` 调优命令、一键校验并自动同步全库榜单与双语 README。

---

## 项目运作模式：用户提交 + Pomavia Lab 真机复现测试

为了杜绝无法复现的“截图跑分”与残次量化幻觉，Model2Metal 严格执行 **「社区用户提交 + Pomavia Lab 真机复现」** 双阶段验收机制：

1. **用户提交（Community Submission）**：任何开发者均可通过 PR 或 Issue（`m2m challenge`）提交引擎参数配方、量化配置或 4 级代码/算子补丁（`Engine Recipe` · `python-hook` · `weight-surgery` · `metal-kernel / git-diff`）。即使手头没有 256GB / 512GB 大内存真机，也可直接提交优化方案申请实验室测试。
2. **Pomavia Lab 真机复现（Bare-Metal Lab Verification）**：**[Pomavia Lab](https://pomavia.com)** 作为 Model2Metal 官方硬件测试方，在标准化物理 Apple Silicon 真机集群上对候选提交执行冷缓存复现（核验 `iogpu.wired_limit_mb`、`vm_stat` 峰值 Wired 内存、`iostat` NVMe 零隐性换页，以及强制 `3/3` 确定性推理/视觉质量门禁）。
3. **测试结果与 Contributor 永久记录（Permanent Ledger）**：凡通过 **Pomavia Lab** 真机复现的配置（标注 `verified_by: Pomavia Lab`）及提交者 GitHub ID（`contributor`），均将**永久写入**开源库 [`CONTRIBUTORS.md`](CONTRIBUTORS.md)、[`LEADERBOARD.md`](LEADERBOARD.md)、`models/*/*/profiles/*.yaml` 与官网 [model2metal.dev](https://model2metal.dev/zh-cn/?utm_source=github&utm_medium=readme_hero)。即便后续被更新的极速记录超越，历史突破与贡献者署名依然永久留档。

---

## 核心真机实测战绩（Pomavia Lab 裸金属核验）

<!-- M2M:HEADLINES:START -->
### 1. 大众主力 24 GB 机型（Apple M4 Pro · 24 GB vs Apple M4 · 24 GB —— 9 款前沿模型零换页全解锁，50 套实测）

#### 1.1 24 GB 前沿大语言模型（零 `sudo` · 零 NVMe 换页）

| 模型 | 24GB 零换页最优引擎与方案 | M4 Pro · 24 GB (273 GB/s) | M4 · 24 GB (120 GB/s) | 最高提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `3-bit` · Splash v1.8.0 · `GGUF UD-IQ3_XXS + DFlash2` | [**202.2 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-pro-24g-splash-ud-iq3-xxs.yaml) *(B4: 228)* | [**130.5 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-24g-splash-ud-q2-k-xl-bf16state.yaml) *(B4: 140)* | **3.98×** | 16.4–17.6 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `3-bit` · Splash v1.8.0 · `GGUF UD-IQ3_XXS + incoai/Qwen…` | [**110.8 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4.yaml) *(B4: 179)* | [**68.6 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-24g-splash-ud-iq3-xxs-ctx16k.yaml) *(B4: 107)* | **2.46×** | 18.6–18.7 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `3-bit` · Splash v1.8.0 · `GGUF UD-Q3_K_XL + DFlash2` | [**92.3 tok/s**](models/llm/inkling-2-mini/profiles/m4-pro-24g-splash-ud-q3-k-xl.yaml) *(B4: 124)* | [**56.1 tok/s**](models/llm/inkling-2-mini/profiles/m4-24g-splash-ud-q3-k-xl.yaml) *(B4: 73)* | **4.71×** | 18.8–18.9 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `3-bit` · Splash v1.8.0 · `GGUF UD-Q3_K_XL + DFlash2` | [**40.0 tok/s**](models/llm/qwen3.8-27b/profiles/m4-pro-24g-splash-ud-q3-k-xl-no-ane.yaml) *(B4: 50)* | [**25.4 tok/s**](models/llm/qwen3.8-27b/profiles/m4-24g-splash-ud-q3-k-xl-ane-bf16state.yaml) *(B4: 29)* | **4.03×** | 19.0–19.1 GB |

#### 1.2 24 GB 文生图与视频生成（全量零换页 + 视觉验收）

| 模型 | 模态 | 24GB 零换页最优引擎与方案 | M4 Pro · 24 GB | M4 · 24 GB | 最高提速倍数 | 峰值显存 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | [**20.12s**](models/image/flux2-klein-4b/profiles/m4-pro-24g-draw-things-i8x.yaml) | [**26.61s**](models/image/flux2-klein-4b/profiles/m4-24g-draw-things-i8x.yaml) | **2.46×** | 6.0–6.2 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | [**49.83s**](models/image/z-image-turbo/profiles/m4-pro-24g-draw-things-i8x.yaml) | [**64.05s**](models/image/z-image-turbo/profiles/m4-24g-draw-things-i8x.yaml) | **3.25×** | 6.9–7.5 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `4-bit` · mflux 0.24.0 + M2M 2-Stage Component-Evict · `MLX 4-bit (Zero-Swap 2-Stage)` | [**59.11s**](models/image/flux2-klein-9b/profiles/m4-pro-24g-mflux-2stage-4bit.yaml) | [**102.6s**](models/image/flux2-klein-9b/profiles/m4-24g-mflux-2stage-8bit.yaml) | **4.06×** | 6.8–7.5 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `4-bit` · mflux 0.24.0 + M2M 2-Stage TE-Evict · `MLX 4-bit Turbo 8-step` | [**102.3s**](models/image/qwen-image-2.1/profiles/m4-pro-24g-mflux-2stage-turbo-4bit.yaml) | [**174.1s**](models/image/qwen-image-2.1/profiles/m4-24g-mflux-2stage-turbo-8bit.yaml) | **1.11×** | 12.8–16.2 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `4-bit` · Native MLX 0.32.5 · `MLX 4-bit Fused Dual-LoRA DiT` | [**730.2s**](models/video/wan2.2-t2v-a14b/profiles/m4-pro-24g-mlx4-seq-480p-49f.yaml) | [**1268.5s**](models/video/wan2.2-t2v-a14b/profiles/m4-24g-mlx4-seq-480p-49f.yaml) | **2.60×** | 11.3–13.4 GB |

### 2. 旗舰工作站（Apple M5 Ultra · 256 GB —— 纯内存极限与 >256 GB SSD 混推，35 套实测）

#### 2.1 256 GB 前沿大语言模型（含 552B / 753B / 816B 超大参数）

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · oMLX 0.8.6rc1 · `MLX 4-bit` | **11,041.1** (@4K) | [**449.7 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-256g-4bit-q4a8-dflash.yaml) *(+1)* | 64K: `332.1` | **2.75× vs Stock** · `+70% Pure Opt` | 31.5 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · oMLX 0.8.6rc1 · `oQ4e-MTP` | **10,744.1** (@4K) | [**345.4 tok/s**](models/llm/qwen4-35b-a3b/profiles/m5-ultra-256g-oq4e-dflash2.yaml) *(+2)* | 64K: `274.8` | **1.74× vs Stock** · `+27% Pure Opt` | 42.8 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · oMLX 0.8.6rc1 · `oQ4e-MTP (4-bit)` | **6,189.4** (@4K) | [**171.8 tok/s**](models/llm/inkling-2-mini/profiles/m5-ultra-256g-oq4e-mtp.yaml) | 64K: `141.8` | **3.69× vs Stock** · `+67% Pure Opt` | 30.8 GB |
| [**GLM-5.3-Flash**](models/llm/glm-5.3-flash/) | `4-bit` · oMLX 0.8.3 · `MLX 4-bit + MTP` | **2,374.0** (@4K) | [**168.1 tok/s**](models/llm/glm-5.3-flash/profiles/m5-ultra-256g-4bit-mtp.yaml) | 128K: `155.9` | **2.36× vs Stock** · `+41% Pure Opt` | 195.9 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · oMLX 0.8.6rc1 · `MLX 4-bit` | **2,788.3** (@4K) | [**154.5 tok/s**](models/llm/qwen3.8-27b/profiles/m5-ultra-256g-4bit-q4a8-dflash2.yaml) *(+1)* | 64K: `124.1` | **3.04× vs Stock** · `+197% Pure Opt` | 31.7 GB |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | `8-bit` · oMLX 0.8.6rc1 · `oQ8e-MTP (8-bit gs=64)` | **5,069.0** (@4K) | [**145.5 tok/s**](models/llm/qwen3.8-flash-next/profiles/m5-ultra-256g-oq8e-mtp.yaml) | 128K: `92.3` | **3.48× vs Stock** · `+9% Pure Opt` | 209.8 GB |
| [**DeepSeek-V4.1-Flash**](models/llm/deepseek-v4.1-flash/) | `2-bit` · oMLX 0.8.3 · `oQ2.5e-MTP (~2.5-bit)` | **1,547.0** (@4K) | [**108.2 tok/s**](models/llm/deepseek-v4.1-flash/profiles/m5-ultra-256g-oq25e-mtp.yaml) *(+1)* | — | **1.97× vs Stock** · `+28% Pure Opt` | 223.0 GB |
| [**Hy4-Flash (224B MoE + Engram)**](models/llm/hy4-flash/) | `4-bit` · oMLX 0.8.6rc1 · `oQ4h-MTP (4-bit)` | **2,503.0** (@4K) | [**78.2 tok/s**](models/llm/hy4-flash/profiles/m5-ultra-256g-oq4h-mtp.yaml) | 128K: `66.3` | **1.69× vs Stock** · `+1% Pure Opt` | 143.5 GB |
| [**GLM-5.3 (753B MoE)**](models/llm/glm-5.3/) | `2-bit` · llama.cpp b13056 · `GGUF UD-IQ2_M` | **318.9** (@4K) | [**46.8 tok/s**](models/llm/glm-5.3/profiles/m5-ultra-256g-ud-iq2-m-mtp-llamacpp.yaml) | 32K: `22.9` | **31.2× vs Stock** · `+69% Pure Opt` | 252.8 GB |
| [**Muse-Spark-Open-816B-A42B**](models/llm/muse-spark-open-816b/) | `2-bit` · llama.cpp b12991 · `GGUF UD-IQ2_XXS (2.06 bpw)` | **711.9** (@4K) | [**30.5 tok/s**](models/llm/muse-spark-open-816b/profiles/m5-ultra-256g-ud-iq2-xxs-llamacpp.yaml) | 80K: `24.1` | **1.33× vs Stock** · `+3% Pure Opt` | 226.0 GB |

#### 2.2 256 GB 文生图与音画视频生成（含 128 GB 跨档卸载解锁）

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `8-bit` · mflux 0.24.0 Resident Warm · `MLX 8-bit` | `1024x1024` (4-step) | [**2.04s**](models/image/flux2-klein-4b/profiles/m5-ultra-256g-mflux-warm-8bit.yaml) | **1.18× vs Stock** · `+1% Pure Opt` | 25.0 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `8-bit` · mflux 0.24.0 Resident Warm · `MLX 8-bit` | `1024x1024` (4-step) | [**3.66s**](models/image/flux2-klein-9b/profiles/m5-ultra-256g-mflux-8bit.yaml) *(+1)* | **2.46× vs Stock** · `+56% Pure Opt` | 30.0 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `8-bit` · mflux 0.24.0 Resident Warm · `MLX 8-bit (Turbo 8-step)` | `1024x1024` (8-step) | [**5.00s**](models/image/qwen-image-2.1/profiles/m5-ultra-256g-turbo-8bit.yaml) *(+1)* | **5.32× vs Stock** · `+224% Pure Opt` | 39.0 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `8-bit` · mflux 0.24.0 · `MLX 8-bit` | `1024x1024` (8-step) | [**5.44s**](models/image/z-image-turbo/profiles/m5-ultra-256g-mflux-warm-8bit.yaml) *(+1)* | **1.64× vs Stock** · `+6% Pure Opt` | 46.0 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | 文生图 | `BF16/FP16` · diffusers 0.43.0 + torch 2.15.0 · `BF16` | `2048x2048` (6-step) | [**13.18s**](models/image/minimax-h3-image/profiles/m5-ultra-256g-mps-bf16-2k.yaml) *(+1)* | **1.19× vs Stock** · `+11% Pure Opt` | 145.7 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `BF16/FP16` · diffusers 0.43.0 + torch 2.15.0 · `BF16 DiT + BF16 VAE + lightx2v 4-…` | `832x480` · 5.06s (4-step) | [**82.50s**](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-256g-lightning4-480p-bf16vae.yaml) *(+5)* | **21.4× vs Stock** · `+923% Pure Opt` | 90.0 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | 视频 | `BF16/FP16` · diffusers 0.43.0 + LakonLab + Model2Metal MPS patches · `BF16 + Online Rank-8 AdaLN Fold +…` | `1344x768` · 5.17s (4-step) | [**162.2s**](models/video/minimax-h3/profiles/m5-ultra-256g-pih3-4step-dwd-5s.yaml) *(+4)* | **13.8× vs Stock** · `+21% Pure Opt` | 147.5 GB |

### 3. 新增真机档位（Apple M4 Max · 128 GB，39 套实测）

#### 3.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **2,453.2** (@4K) | [**349.3 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-max-128g-splash-mlx-4bit-ane-64k.yaml) *(+2)* | 64K: `187.9` | **3.64× vs Stock** · `+37% Pure Opt` | 29.0 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash 1.9.1 · `GGUF UD-IQ4_XS + incoai DFlash2` | **2,034.4** (@4K) | [**214.3 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-max-128g-splash-ud-iq4-xs-bf16-64k.yaml) *(+3)* | 64K: `267.0` | **2.77× vs Stock** · `+33% Pure Opt` | 30.3 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `8-bit` · oMLX 0.8.8 · `MLX 8-bit + Native Online Q8 DFla…` | **1,440.9** (@4K) | [**124.7 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m4-max-128g-omlx-8bit-dflash-q8-bf16-64k.yaml) *(+1)* | 64K: `63.7` | **1.37× vs Stock** · `+9% Pure Opt` | 36.1 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · oMLX 0.8.8 · `oQ4e-MTP + incoai DFlash2 Q8` | **1,083.7** (@4K) | [**119.6 tok/s**](models/llm/inkling-2-mini/profiles/m4-max-128g-omlx-oq4e-dflash2-bf16-64k.yaml) *(+1)* | 64K: `87.3` | **6.27× vs Stock** · `+58% Pure Opt` | 30.0 GB |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | `4-bit` · Splash 1.9.1 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **985.8** (@4K) | [**109.3 tok/s**](models/llm/qwen3.8-flash-next/profiles/m4-max-128g-splash-ud-q4-k-xl-bf16-64k.yaml) | 64K: `138.2` | **2.56× vs Stock** · `+22% Pure Opt` | 94.7 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **540.6** (@4K) | [**85.4 tok/s**](models/llm/qwen3.8-27b/profiles/m4-max-128g-splash-mlx-4bit-ane-64k.yaml) *(+2)* | 64K: `73.4` | **3.72× vs Stock** · `+11% Pure Opt` | 35.2 GB |
| [**Hy4-Flash (224B MoE + Engram)**](models/llm/hy4-flash/) | `4-bit` · llama.cpp + AngelSlim HY4 Metal Patch · `GGUF Q4_K_M + Built-in MTP K=2` | **313.5** (@4K) | [**44.8 tok/s**](models/llm/hy4-flash/profiles/m4-max-128g-llamacpp-q4-k-m-mtp2-64k.yaml) | 64K: `48.2` | **1.62× vs Stock** · `+58% Pure Opt` | 108.9 GB |
| [**GLM-5.3-Flash**](models/llm/glm-5.3-flash/) | `2-bit` · llama.cpp b13597 · `GGUF UD-Q2_K_XL + Built-in MTP` | **195.8** (@4K) | [**29.0 tok/s**](models/llm/glm-5.3-flash/profiles/m4-max-128g-llamacpp-ud-q2-k-xl-mtp-32k.yaml) | 32K: `33.2` | **1.09× vs Stock** · `-1% Pure Opt` | 114.2 GB |

#### 3.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `BF16/FP16` · mflux 0.25.0 · `BF16 100% Lossless (Resident)` | `1024x1024` (4-step) | [**11.31s**](models/image/flux2-klein-4b/profiles/m4-max-128g-mflux-bf16.yaml) *(+1)* | **1.01× vs Stock** · `+40% Pure Opt` | 18.5 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `BF16/FP16` · mflux 0.25.0 · `BF16 100% Lossless (Resident)` | `1024x1024` (4-step) | [**22.90s**](models/image/flux2-klein-9b/profiles/m4-max-128g-mflux-bf16.yaml) *(+1)* | **1.02× vs Stock** · `+5% Pure Opt` | 26.9 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**26.52s**](models/image/z-image-turbo/profiles/m4-max-128g-draw-things-i8x.yaml) *(+1)* | **1.47× vs Stock** · `+37% Pure Opt` | 9.6 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**30.59s**](models/image/qwen-image-2.1/profiles/m4-max-128g-draw-things-i8x.yaml) *(+1)* | **1.35× vs Stock** · `+25% Pure Opt` | 18.4 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `1024x1024` (6-step) | [**32.13s**](models/image/minimax-h3-image/profiles/m4-max-128g-draw-things-i8x-1k.yaml) *(+3)* | **6.48× vs Stock** | 19.5 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | 视频 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.04s (8-step) | [**189.5s**](models/video/minimax-h3/profiles/m4-max-128g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **11.8× vs Stock** | 17.0 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**228.1s**](models/video/wan2.2-t2v-a14b/profiles/m4-max-128g-draw-things-i8x-448p-49f.yaml) *(+7)* | **1.54× vs Stock** · `+33% Pure Opt` | 12.9 GB |

### 4. 新增真机档位（Apple M5 Ultra · 96 GB，50 套实测）

#### 4.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **20,034.1** (@4K) | [**676.9 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-96g-splash-mlx-4bit-noane-256k.yaml) *(+2)* | 128K: `404.8` | **1.82× vs Stock** · `+39% Pure Opt` | 42.7 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash 1.9.1 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **11,288.5** (@4K) | [**393.1 tok/s**](models/llm/qwen4-35b-a3b/profiles/m5-ultra-96g-splash-ud-q4-k-xl-bf16-1m.yaml) *(+3)* | 128K: `410.6` | **1.81× vs Stock** · `+28% Pure Opt` | 79.9 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `6-bit` · oMLX 0.8.8 · `MLX 6-bit + z-lab DFlash Q4` | **8,311.0** (@4K) | [**242.8 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m5-ultra-96g-omlx-mlx6-dflash-q4-256k.yaml) *(+3)* | 128K: `73.4` | **1.80× vs Stock** · `+11% Pure Opt` | 45.5 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · Splash 1.9.1 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **8,578.6** (@4K) | [**233.4 tok/s**](models/llm/inkling-2-mini/profiles/m5-ultra-96g-splash-ud-q4-k-xl-bf16-512k.yaml) *(+2)* | 128K: `259.9` | **1.28× vs Stock** | 69.2 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **3,561.9** (@4K) | [**226.8 tok/s**](models/llm/qwen3.8-27b/profiles/m5-ultra-96g-splash-mlx-4bit-noane-256k.yaml) *(+2)* | 128K: `283.5` | **2.15× vs Stock** | 66.2 GB |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | `4-bit` · Splash 1.9.1 · `GGUF UD-IQ4_XS + incoai DFlash2` | **5,551.0** (@4K) | [**218.8 tok/s**](models/llm/qwen3.8-flash-next/profiles/m5-ultra-96g-splash-ud-iq4-xs-bf16-128k.yaml) *(+3)* | 128K: `401.2` | **3.29× vs Stock** · `+186% Pure Opt` | 83.7 GB |
| [**Hy4-Flash (224B MoE + Engram)**](models/llm/hy4-flash/) | `2-bit` · llama.cpp + AngelSlim HY4 Metal Patch · `GGUF IQ2_AH + Built-in MTP K=2` | **945.6** (@4K) | [**64.6 tok/s**](models/llm/hy4-flash/profiles/m5-ultra-96g-llamacpp-iq2-ah-mtp2-128k.yaml) *(+1)* | 128K: `63.8` | **1.53× vs Stock** · `+50% Pure Opt` | 84.9 GB |

#### 4.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `BF16/FP16` · mflux 0.25.0 · `BF16 100% Lossless (Resident)` | `1024x1024` (4-step) | [**2.06s**](models/image/flux2-klein-4b/profiles/m5-ultra-96g-mflux-bf16.yaml) *(+2)* | **2.34× vs Stock** | 30.1 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (4-step) | [**3.22s**](models/image/flux2-klein-9b/profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) *(+2)* | **2.12× vs Stock** · `+14% Pure Opt` | 42.4 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `8-bit` · mflux 0.25.0 · `MLX 8-bit Turbo` | `1024x1024` (8-step) | [**4.57s**](models/image/qwen-image-2.1/profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) *(+2)* | **2.01× vs Stock** · `+15% Pure Opt` | 74.6 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (9-step) | [**4.87s**](models/image/z-image-turbo/profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) *(+2)* | **1.51× vs Stock** · `+13% Pure Opt` | 46.0 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `2048x2048` (6-step) | [**20.78s**](models/image/minimax-h3-image/profiles/m5-ultra-96g-draw-things-i8x-2k.yaml) *(+3)* | **6.19× vs Stock** · `+197% Pure Opt` | 38.5 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**37.55s**](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-96g-draw-things-i8x-448p-49f.yaml) *(+6)* | **1.59× vs Stock** · `+36% Pure Opt` | 36.0 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | 视频 | `BF16/FP16` · PyTorch 2.16.0 MPS + LakonLab pi-H3 1.5 · `BF16 100% Lossless + 95KB Rank-8…` | `1344x768` · 5.17s (2-step) | [**130.8s**](models/video/minimax-h3/profiles/m5-ultra-96g-pih3-2step-2stage-768p-5s.yaml) *(+3)* | **17.1× vs Stock** · `+61% Pure Opt` | 78.9 GB |

### 5. 新增真机档位（Apple M1 Max · 64 GB，31 套实测）

#### 5.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · oMLX 0.8.6rc2 · `MLX 4-bit` | **874.0** (@4K) | [**101.2 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m1-max-64g-4bit-fp16-dflash2.yaml) *(+1)* | 32K: `60.3` | **1.98× vs Stock** · `+9% Pure Opt` | 29.3 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · oMLX 0.8.6rc2 · `oQ4h-mtp Trellis v2` | **694.0** (@4K) | [**66.1 tok/s**](models/llm/qwen4-35b-a3b/profiles/m1-max-64g-oq4h-fp16-ple-dflash2.yaml) *(+2)* | 64K: `45.8` | **1.75× vs Stock** · `+19% Pure Opt` | 29.8 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `8-bit` · oMLX 0.8.6rc2 · `MLX 8-bit` | **529.9** (@4K) | [**48.9 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m1-max-64g-8bit-tq4-64k-m1fix.yaml) *(+1)* | 64K: `35.4` | **0.99× vs Stock** · `+7% Pure Opt` | 37.0 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · oMLX 0.8.6rc2 · `oQ4e-mtp` | **447.9** (@4K) | [**45.6 tok/s**](models/llm/inkling-2-mini/profiles/m1-max-64g-oq4e-fp16-dflash2.yaml) *(+2)* | 32K: `32.1` | **4.26× vs Stock** · `+13% Pure Opt` | 26.9 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · oMLX 0.8.6rc2 · `MLX 4-bit` | **124.8** (@4K) | [**24.7 tok/s**](models/llm/qwen3.8-27b/profiles/m1-max-64g-4bit-fp16-dflash2.yaml) *(+1)* | 32K: `29.1` | **2.35× vs Stock** · `+31% Pure Opt` | 26.7 GB |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | `2-bit` · llama.cpp b13171 · `GGUF UD-Q2_K_XL` | **226.0** (@4K) | [**24.4 tok/s**](models/llm/qwen3.8-flash-next/profiles/m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2.yaml) *(+3)* | 32K: `30.0` | **1.08× vs Stock** · `+8% Pure Opt` | 56.2 GB |

#### 5.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (4-step) | [**23.99s**](models/image/flux2-klein-4b/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) *(+1)* | **1.80× vs Stock** · `+3% Pure Opt` | 11.5 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (4-step) | [**50.80s**](models/image/flux2-klein-9b/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) | **1.91× vs Stock** · `+3% Pure Opt` | 10.6 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | 文生图 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `1024x1024` (6-step) | [**56.51s**](models/image/minimax-h3-image/profiles/m1-max-64g-draw-things-i4x-1k.yaml) *(+3)* | **1.08× vs Stock** | 12.0 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (8-step) | [**70.77s**](models/image/z-image-turbo/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) | **1.94× vs Stock** · `+8% Pure Opt` | 9.5 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (8-step) | [**83.53s**](models/image/qwen-image-2.1/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) | **1.53× vs Stock** · `+3% Pure Opt` | 18.8 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**587.5s**](models/video/wan2.2-t2v-a14b/profiles/m1-max-64g-draw-things-i8x-448p-49f.yaml) *(+3)* | **2.45× vs Stock** · `+16% Pure Opt` | 7.9 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | 视频 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.05s (8-step) | [**619.1s**](models/video/minimax-h3/profiles/m1-max-64g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **3.61× vs Stock** | 10.0 GB |

### 6. 新增真机档位（Apple M4 Max · 36 GB，32 套实测）

#### 6.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash v1.8.0 · `GGUF UD-Q4_K_XL + DFlash2` | **1,919.8** (@4K) | [**202.8 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) *(+4)* | 32K: `152.6` | **2.61× vs Stock** · `+32% Pure Opt` | 28.5 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash v1.8.0 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **1,533.2** (@4K) | [**135.9 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-27800m.yaml) *(+2)* | 16K: `118.3` | **2.19× vs Stock** · `+35% Pure Opt` | 30.9 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `6-bit` · oMLX 0.8.6rc1 · `MLX 6-bit + DFlash Q4` | **1,202.3** (@4K) | [**100.2 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m4-max-36g-6bit-dflash-q4-b5-bf16kv.yaml) | 16K: `74.8` | **1.31× vs Stock** · `+17% Pure Opt` | 31.6 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · Splash v1.8.0 · `GGUF UD-Q4_K_XL + DFlash2` | **995.4** (@4K) | [**88.8 tok/s**](models/llm/inkling-2-mini/profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) *(+2)* | 32K: `84.4` | **2.60× vs Stock** · `+20% Pure Opt` | 25.2 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · Splash v1.8.0 · `GGUF UD-Q4_K_XL + DFlash2 + ANE F…` | **469.2** (@4K) | [**53.6 tok/s**](models/llm/qwen3.8-27b/profiles/m4-max-36g-splash-ud-q4-k-xl-ane.yaml) *(+5)* | 32K: `51.8` | **2.87× vs Stock** · `+29% Pure Opt` | 27.8 GB |

#### 6.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**12.02s**](models/image/flux2-klein-4b/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | **1.22× vs Stock** · `+18% Pure Opt` | 8.1 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**20.76s**](models/image/flux2-klein-9b/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | **8.13× vs Stock** · `+38% Pure Opt` | 10.2 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**25.89s**](models/image/z-image-turbo/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | **2.42× vs Stock** · `+60% Pure Opt` | 10.1 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**30.97s**](models/image/qwen-image-2.1/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | **1.69× vs Stock** · `+67% Pure Opt` | 11.6 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | 文生图 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `2048x2048` (6-step) | [**84.16s**](models/image/minimax-h3-image/profiles/m4-max-36g-draw-things-i4x-2k.yaml) | **1.03× vs Stock** | 13.2 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x512` · 3.06s (4-step) | [**292.2s**](models/video/wan2.2-t2v-a14b/profiles/m4-max-36g-draw-things-i8x-512p-49f.yaml) *(+4)* | **2.21× vs Stock** · `+30% Pure Opt` | 11.6 GB |

### 7. 新增真机档位（Apple M2 Max · 32 GB，28 套实测）

#### 7.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · oMLX 0.8.6rc2 · `MLX 4-bit` | **1,084.2** (@4K) | [**134.7 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m2-max-32g-4bit-fp16-dflash2-q8.yaml) *(+2)* | 64K: `77.1` | **2.30× vs Stock** · `+31% Pure Opt` | 27.7 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · oMLX 0.8.6rc2 · `oQ4e-mtp` | **562.5** (@4K) | [**74.3 tok/s**](models/llm/inkling-2-mini/profiles/m2-max-32g-oq4e-fp16-dflash2-q8.yaml) *(+2)* | 32K: `48.6` | **5.94× vs Stock** · `+39% Pure Opt` | 26.8 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `4-bit` · llama.cpp b13304 · `GGUF UD-Q4_K_XL (FP16 KV, -np 4)` | **664.1** (@4K) | [**64.2 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m2-max-32g-llamacpp-ud-q4-k-xl-c4.yaml) *(+1)* | — | **1.06× vs Stock** · `+29% Pure Opt` | 21.9 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · oMLX 0.8.6rc2 · `oQ4h-mtp Trellis v2` | **532.3** (@4K) | [**63.2 tok/s**](models/llm/qwen4-35b-a3b/profiles/m2-max-32g-oq4h-bf16-ple-ss.yaml) *(+2)* | 32K: `52.7` | **1.23× vs Stock** · `+5% Pure Opt` | 28.3 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · oMLX 0.8.6rc2 · `MLX 4-bit` | **159.2** (@4K) | [**31.6 tok/s**](models/llm/qwen3.8-27b/profiles/m2-max-32g-4bit-fp16-dflash2-fixed.yaml) *(+2)* | 32K: `30.6` | **2.27× vs Stock** · `+52% Pure Opt` | 26.8 GB |

#### 7.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (4-step) | [**18.06s**](models/image/flux2-klein-4b/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) *(+1)* | **1.80× vs Stock** · `+7% Pure Opt` | 11.8 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (4-step) | [**36.74s**](models/image/flux2-klein-9b/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) | **4.45× vs Stock** · `+7% Pure Opt` | 10.0 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (8-step) | [**53.14s**](models/image/z-image-turbo/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) | **4.13× vs Stock** · `+8% Pure Opt` | 7.9 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (8-step) | [**64.74s**](models/image/qwen-image-2.1/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) *(+1)* | **1.48× vs Stock** · `+4% Pure Opt` | 19.6 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | 文生图 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `1024x1024` (6-step) | [**64.91s**](models/image/minimax-h3-image/profiles/m2-max-32g-draw-things-i4x-1k.yaml) *(+1)* | **1.00× vs Stock** · `+7% Pure Opt` | 10.9 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**433.6s**](models/video/wan2.2-t2v-a14b/profiles/m2-max-32g-draw-things-i8x-448p-49f.yaml) *(+3)* | **3.17× vs Stock** · `+16% Pure Opt` | 9.0 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | 视频 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.05s (8-step) | [**466.3s**](models/video/minimax-h3/profiles/m2-max-32g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **4.79× vs Stock** | 11.3 GB |

### 8. 新增真机档位（Apple M6 · 32 GB，33 套实测）

#### 8.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash 1.9.0 · `MLX 4-bit + incoai DFlash2` | **3,968.0** (@4K) | [**167.7 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m6-32g-splash-mlx-4bit-noane-64k.yaml) *(+3)* | 64K: `125.3` | **3.69× vs Stock** · `+52% Pure Opt` | 26.1 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash 1.9.0 · `GGUF UD-IQ4_XS + incoai DFlash2` | **1,922.8** (@4K) | [**118.6 tok/s**](models/llm/qwen4-35b-a3b/profiles/m6-32g-splash-ud-iq4-xs-int8-64k.yaml) *(+3)* | 64K: `105.1` | **2.73× vs Stock** · `+17% Pure Opt` | 27.1 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · Splash 1.9.0 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **1,388.7** (@4K) | [**63.9 tok/s**](models/llm/inkling-2-mini/profiles/m6-32g-splash-ud-q4-k-xl-ane-64k.yaml) *(+1)* | 64K: `82.3` | **4.79× vs Stock** · `+32% Pure Opt` | 27.3 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `4-bit` · llama.cpp b13559 · `GGUF UD-Q4_K_XL + MTP Draft (32K)` | **1,009.4** (@4K) | [**50.0 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m6-32g-llamacpp-ud-q4-k-xl-mtp.yaml) *(+1)* | 32K: `26.0` | **1.32× vs Stock** | 21.2 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · Splash 1.9.0 · `MLX 4-bit + incoai DFlash2` | **564.3** (@4K) | [**39.5 tok/s**](models/llm/qwen3.8-27b/profiles/m6-32g-splash-mlx-4bit-ane-64k.yaml) *(+2)* | 64K: `48.0` | **4.96× vs Stock** · `+33% Pure Opt` | 27.4 GB |

#### 8.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `BF16/FP16` · mflux 0.25.0 · `BF16 Lossless (2-Stage TE Evict)` | `1024x1024` (4-step) | [**12.44s**](models/image/flux2-klein-4b/profiles/m6-32g-mflux-2stage-bf16.yaml) *(+1)* | **0.88× vs Stock** · `+43% Pure Opt` | 9.8 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (4-step) | [**20.43s**](models/image/flux2-klein-9b/profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) *(+1)* | **8.10× vs Stock** · `+55% Pure Opt` | 9.7 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (9-step) | [**28.79s**](models/image/z-image-turbo/profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) *(+1)* | **2.20× vs Stock** · `+43% Pure Opt` | 7.8 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `8-bit` · mflux 0.25.0 · `MLX 8-bit Turbo` | `1024x1024` (8-step) | [**33.93s**](models/image/qwen-image-2.1/profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) *(+2)* | **1.24× vs Stock** · `+3% Pure Opt` | 11.7 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | 文生图 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `1024x1024` (6-step) | [**45.93s**](models/image/minimax-h3-image/profiles/m6-32g-draw-things-i4x-1k.yaml) *(+1)* | **1.00× vs Stock** | 11.9 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**261.3s**](models/video/wan2.2-t2v-a14b/profiles/m6-32g-draw-things-i8x-448p-49f.yaml) *(+4)* | **1.51× vs Stock** · `+33% Pure Opt` | 7.7 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | 视频 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.04s (8-step) | [**293.2s**](models/video/minimax-h3/profiles/m6-32g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **7.61× vs Stock** | 12.4 GB |

### 9. 新增真机档位（Apple M6 · 24 GB，31 套实测）

#### 9.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **2,499.6** (@4K) | [**122.5 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m6-24g-splash-mlx-4bit-noane-32k.yaml) *(+2)* | 32K: `114.2` | **2.04× vs Stock** · `+12% Pure Opt` | 19.4 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash 1.9.1 · `GGUF UD-IQ4_XS + incoai DFlash2` | **1,576.3** (@4K) | [**95.8 tok/s**](models/llm/qwen4-35b-a3b/profiles/m6-24g-splash-ud-iq4-xs-nvfp4-64k.yaml) *(+2)* | 64K: `107.6` | **2.18× vs Stock** · `+5% Pure Opt` | 19.1 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · Splash 1.9.1 · `GGUF UD-IQ4_XS + incoai DFlash2` | **1,145.8** (@4K) | [**60.1 tok/s**](models/llm/inkling-2-mini/profiles/m6-24g-splash-ud-iq4-xs-ane-64k.yaml) *(+1)* | 64K: `63.5` | **4.25× vs Stock** · `+14% Pure Opt` | 19.0 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `4-bit` · llama.cpp b13597 · `GGUF UD-IQ4_NL + MTP Draft` | **992.3** (@4K) | [**55.8 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m6-24g-llamacpp-ud-iq4-nl-mtp-16k.yaml) | 16K: `45.8` | **1.45× vs Stock** | 17.1 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `3-bit` · Splash 1.9.1 · `GGUF UD-IQ3_XXS + incoai DFlash2` | **604.8** (@4K) | [**44.6 tok/s**](models/llm/qwen3.8-27b/profiles/m6-24g-splash-ud-iq3-xxs-ane-32k.yaml) *(+2)* | 32K: `43.5` | **3.68× vs Stock** · `+2% Pure Opt` | 19.9 GB |

#### 9.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `BF16/FP16` · mflux 0.25.0 · `BF16 Lossless (2-Stage TE Evict)` | `1024x1024` (4-step) | [**12.13s**](models/image/flux2-klein-4b/profiles/m6-24g-mflux-2stage-bf16.yaml) *(+2)* | **4.15× vs Stock** · `+10% Pure Opt` | 9.5 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (4-step) | [**20.99s**](models/image/flux2-klein-9b/profiles/m6-24g-mflux-2stage-8bit-int8qmm.yaml) *(+1)* | **16.8× vs Stock** · `+35% Pure Opt` | 9.6 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (9-step) | [**25.67s**](models/image/z-image-turbo/profiles/m6-24g-draw-things-i8x.yaml) *(+2)* | **5.30× vs Stock** · `+13% Pure Opt` | 7.9 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**30.56s**](models/image/qwen-image-2.1/profiles/m6-24g-draw-things-i8x.yaml) *(+1)* | **9.07× vs Stock** · `+10% Pure Opt` | 9.8 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | 文生图 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `1024x1024` (6-step) | [**36.04s**](models/image/minimax-h3-image/profiles/m6-24g-draw-things-i4x-1k.yaml) *(+2)* | **1.00× vs Stock** | 3.9 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**224.9s**](models/video/wan2.2-t2v-a14b/profiles/m6-24g-draw-things-i8x-448p-49f.yaml) *(+3)* | **1.71× vs Stock** · `+48% Pure Opt` | 7.2 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | 视频 | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.04s (8-step) | [**237.5s**](models/video/minimax-h3/profiles/m6-24g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **9.40× vs Stock** | 7.2 GB |

### 10. 新增真机档位（Apple M1 Pro · 16 GB，11 套实测）

#### 10.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `2-bit` · llama.cpp b13277 · `GGUF UD-IQ2_XXS` | **399.1** (@4K) | [**39.6 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m1-pro-16g-llamacpp-ud-iq2-xxs.yaml) | — | — | 12.8 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `2-bit` · llama.cpp b13277 + PR #20 mac-16gb-v2 · `GGUF Q2_ENCODE` | **256.8** (@4K) | [**38.2 tok/s**](models/llm/qwen4-35b-a3b/profiles/m1-pro-16g-llamacpp-encode-dflash2.yaml) | 32K: `41.2` | **1.41× vs Stock** · `+38% Pure Opt` | 12.7 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `2-bit` · llama.cpp b13277 · `GGUF UD-IQ2_XXS` | **312.9** (@4K) | [**29.0 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m1-pro-16g-llamacpp-ud-iq2-xxs-ngram.yaml) | 16K: `15.2` | **1.13× vs Stock** · `+13% Pure Opt` | 12.2 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `2-bit` · llama.cpp b13277 · `GGUF UD-Q2_K_XL` | **61.1** (@4K) | [**8.2 tok/s**](models/llm/inkling-2-mini/profiles/m1-pro-16g-llamacpp-ud-q2-k-xl.yaml) | — | **1.13× vs Stock** · `+13% Pure Opt` | 11.6 GB |

#### 10.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**41.48s**](models/image/flux2-klein-4b/profiles/m1-pro-16g-draw-things-i8x.yaml) *(+1)* | **1.33× vs Stock** · `+5% Pure Opt` | 3.3 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**96.18s**](models/image/flux2-klein-9b/profiles/m1-pro-16g-draw-things-i8x.yaml) | — | 3.7 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**113.4s**](models/image/z-image-turbo/profiles/m1-pro-16g-draw-things-i8x.yaml) *(+1)* | **1.65× vs Stock** · `+16% Pure Opt` | 3.3 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `8-bit` · mflux 0.24.0 · `MLX 8-bit Turbo 8-step` | `1024x1024` (8-step) | [**166.7s**](models/image/qwen-image-2.1/profiles/m1-pro-16g-mflux-lowram-8bit-fp16.yaml) | **1.33× vs Stock** · `+33% Pure Opt` | 9.4 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**942.4s**](models/video/wan2.2-t2v-a14b/profiles/m1-pro-16g-draw-things-i8x-448p-49f.yaml) | — | 6.4 GB |

### 11. 新增真机档位（Apple M4 · 16 GB，22 套实测）

#### 11.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + DFlash2` | **539.4** (@4K) | [**87.2 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-16g-splash-ud-iq2-xxs-bf16state.yaml) *(+2)* | 16K: `92.8` | **2.11× vs Stock** · `+13% Pure Opt` | 11.9 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + incoai DFlash2` | **465.4** (@4K) | [**55.7 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-16g-splash-ud-iq2-xxs-ple256-ctx16k.yaml) *(+4)* | — | **1.74× vs Stock** · `+54% Pure Opt` | 11.7 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + DFlash2` | **306.6** (@4K) | [**47.5 tok/s**](models/llm/inkling-2-mini/profiles/m4-16g-splash-ud-iq2-xxs-ctx32k.yaml) *(+2)* | 16K: `52.7` | **2.81× vs Stock** · `+22% Pure Opt` | 12.2 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `2-bit` · llama.cpp b13067 · `GGUF UD-IQ2_XXS` | **331.0** (@4K) | [**35.2 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m4-16g-llamacpp-ud-iq2-xxs-ngram.yaml) *(+1)* | — | **1.07× vs Stock** · `+4% Pure Opt` | 12.0 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XS + DFlash2` | **68.6** (@4K) | [**17.1 tok/s**](models/llm/qwen3.8-27b/profiles/m4-16g-splash-ud-iq2-xs-noane.yaml) | — | **2.09× vs Stock** | 12.2 GB |

#### 11.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**27.33s**](models/image/flux2-klein-4b/profiles/m4-16g-draw-things-i8x.yaml) *(+1)* | **4.50× vs Stock** · `+70% Pure Opt` | 4.8 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**74.41s**](models/image/z-image-turbo/profiles/m4-16g-draw-things-i8x.yaml) *(+1)* | **8.78× vs Stock** · `+105% Pure Opt` | 4.7 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `4-bit` · mflux 0.24.0 + M2M 16GB 2-Stage Component-Evict · `MLX 4-bit` | `1024x1024` (4-step) | [**104.0s**](models/image/flux2-klein-9b/profiles/m4-16g-mflux-2stage-4bit.yaml) *(+1)* | **3.74× vs Stock** · `+0% Pure Opt` | 4.9 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `4-bit` · mflux 0.24.0 CLI --low-ram · `MLX 4-bit Turbo 8-step` | `1024x1024` (8-step) | [**194.3s**](models/image/qwen-image-2.1/profiles/m4-16g-mflux-lowram-turbo-4bit.yaml) | **1.00× vs Stock** · `+0% Pure Opt` | 7.3 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `3-bit` · mlx-video + M2M 16GB 4-Stage Isolated Pre-Fused Dual-LoRA · `MLX 3-bit pre-fused 4-step LightX…` | `832x480x49f` (4-step) | [**1252.2s**](models/video/wan2.2-t2v-a14b/profiles/m4-16g-mlx3-4stage-480p-49f.yaml) | **1.03× vs Stock** | 6.1 GB |

### 12. 新增真机档位（Apple M6 · 16 GB，29 套实测）

#### 12.1 大语言模型

| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + DFlash2` | **1,894.0** (@4K) | [**131.4 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) *(+2)* | 16K: `167.7` | **2.12× vs Stock** · `+6% Pure Opt` | 12.3 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + incoai DFlash2` | **1,681.8** (@4K) | [**89.4 tok/s**](models/llm/qwen4-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml) *(+8)* | 16K: `80.4` | **1.87× vs Stock** · `+55% Pure Opt` | 12.2 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + DFlash2` | **1,157.6** (@4K) | [**86.7 tok/s**](models/llm/inkling-2-mini/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) *(+3)* | 16K: `104.3` | **3.10× vs Stock** · `+74% Pure Opt` | 12.7 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `2-bit` · llama.cpp b13170 · `GGUF UD-IQ2_XXS (Q8 KV, ngram-mod)` | **1,011.5** (@4K) | [**56.9 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m6-16g-llamacpp-ud-iq2-xxs-ngram.yaml) *(+2)* | — | **1.12× vs Stock** · `+8% Pure Opt` | 12.7 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XS + DFlash2` | **304.5** (@4K) | [**40.0 tok/s**](models/llm/qwen3.8-27b/profiles/m6-16g-splash-ud-iq2-xs-noane.yaml) *(+2)* | — | **2.78× vs Stock** · `+10% Pure Opt` | 12.7 GB |

#### 12.2 文生图与视频生成

| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | 文生图 | `BF16/FP16` · mflux 0.24.0 + M2M 16GB 2-Stage TE-Evict · `Lossless BF16` | `1024x1024` (4-step) | [**13.96s**](models/image/flux2-klein-4b/profiles/m6-16g-mflux-2stage-bf16.yaml) *(+1)* | **8.08× vs Stock** · `+10% Pure Opt` | 8.4 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | 文生图 | `4-bit` · mflux 0.24.0 + M2M 16GB 2-Stage Component-Evict · `MLX 4-bit` | `1024x1024` (4-step) | [**28.60s**](models/image/flux2-klein-9b/profiles/m6-16g-mflux-2stage-4bit.yaml) | **15.0× vs Stock** · `+3% Pure Opt` | 5.9 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | 文生图 | `4-bit` · mflux 0.24.0 + M2M 16GB 2-Stage Component-Evict · `MLX 4-bit` | `1024x1024` (8-step) | [**38.29s**](models/image/z-image-turbo/profiles/m6-16g-mflux-2stage-4bit.yaml) *(+1)* | **12.5× vs Stock** · `+1% Pure Opt` | 4.9 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | 文生图 | `8-bit` · mflux 0.24.0 CLI --low-ram · `MLX 8-bit Turbo 8-step (Zero-Swap)` | `1024x1024` (8-step) | [**56.71s**](models/image/qwen-image-2.1/profiles/m6-16g-mflux-lowram-turbo-8bit.yaml) | **1.03× vs Stock** | 7.7 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | 视频 | `3-bit` · mlx-video + M2M 16GB 4-Stage Isolated Pre-Fused Dual-LoRA · `MLX 3-bit pre-fused 4-step LightX…` | `832x480x49f` (4-step) | [**378.6s**](models/video/wan2.2-t2v-a14b/profiles/m6-16g-mlx3-4stage-480p-49f.yaml) | **1.04× vs Stock** | 6.6 GB |

> 完整 **391** 套配置（覆盖 **18** 款前沿模型）详情、三点基线标尺与一键复现命令：见 **[LEADERBOARD.md](LEADERBOARD.md)**、二维速查表 **[MATRIX.md](MATRIX.md)** 与在线选机榜单 **[model2metal.dev](https://model2metal.dev/zh-cn/?utm_source=github&utm_medium=readme_table)**。
<!-- M2M:HEADLINES:END -->

---

### 在 Python 中直接导入可复用 MPS 补丁
```python
# 修复 pi-H3 1.5 MPSGraph INT_MAX 崩溃 + 实时低秩折叠节省 26 GB 冗余 AdaLN 权重：
from model2metal.patches.minimax_h3_mps import (
    patch_sol_h3_swiglu_for_mps,
    patch_adaln_online_folding,
)
patch_sol_h3_swiglu_for_mps(chunk_tokens=16384)
patch_adaln_online_folding("/path/to/adaln_affine.safetensors")

# Wan2.2-T2V-A14B 21.4× 极速双 LoRA 断言 + 无损 BF16 VAE：
from model2metal.patches.wan22_mps import apply_wan22_lightx2v_4step, apply_wan22_first_block_cache
```

---

## Apple Silicon 推理五大实证法则

沉淀自 60+ 组受控消融实验的工程规律：
1. **[系统基线与 `wired_limit_mb` 调优](docs/laws/01-system-baseline.md)** — 24 GB 到 512 GB 各内存档位安全上限配置。
2. **[M5 `QxA8` 对决双 ANE](docs/laws/02-m5-qxa8-vs-ane.md)** — 为何在 M5 上 `bits ∈ {4,5,8}` + `group_size=64` 比双 ANE 快 **+38% 至 +63%**。
3. **[KV-Cache 量化与 MTP 深度定律](docs/laws/03-kv-cache-and-mtp.md)** — 何时 TurboQuant 提速（+60%）何时反噬（-38%），以及为何 MTP `depth=5` 最优。
4. **[SSD 混合推理物理墙](docs/laws/04-ssd-hybrid-wall.md)** — 静态查表卸载（`108 tok/s`）vs MoE 专家流式读取（`2.3 tok/s`）vs 原版 FP8 双混推（`31 tok/s`）。
5. **[MLX vs PyTorch MPS 扩散生成权衡](docs/laws/05-mlx-vs-mps-diffusion.md)** — 2K 显存 5× 差距、为何 4-bit MLX 在 M5 上收益微弱，以及视频生成 14×–27× 加速。

---

## 全芯片 × 内存真机点亮矩阵（欢迎社区共建！）

查看自动生成的二维 **芯片 × 内存 × 模型** 速查表与三点基线标尺：**[MATRIX.md](MATRIX.md)**。你的 Mac 正是我们拼图中的下一块——3 分钟提交一份 YAML 配置（见 [CONTRIBUTING.md](CONTRIBUTING.md)），即可永久留名 [LEADERBOARD.md](LEADERBOARD.md) 与 [CONTRIBUTORS.md](CONTRIBUTORS.md)：

<!-- M2M:HW_MATRIX_SUMMARY:START -->
| 芯片与统一内存档位 | LLM 配置 | 文生图配置 | 视频配置 | 点亮状态 |
| :--- | :---: | :---: | :---: | :--- |
| **Apple M5 Ultra · 256 GB** | ✅ 15 套 | ✅ 9 套 | ✅ 11 套 | [**✅ 已核验 35 套配置**](MATRIX.md) |
| **Apple M4 Max · 128 GB** | ✅ 17 套 | ✅ 12 套 | ✅ 10 套 | [**✅ 已核验 39 套配置**](MATRIX.md) |
| **Apple M5 Ultra · 96 GB** | ✅ 23 套 | ✅ 16 套 | ✅ 11 套 | [**✅ 已核验 50 套配置**](MATRIX.md) |
| **Apple M1 Max · 64 GB** | ✅ 16 套 | ✅ 9 套 | ✅ 6 套 | [**✅ 已核验 31 套配置**](MATRIX.md) |
| **Apple M4 Max · 36 GB** | ✅ 18 套 | ✅ 9 套 | ✅ 5 套 | [**✅ 已核验 32 套配置**](MATRIX.md) |
| **Apple M6 · 32 GB** | ✅ 15 套 | ✅ 11 套 | ✅ 7 套 | [**✅ 已核验 33 套配置**](MATRIX.md) |
| **Apple M2 Max · 32 GB** | ✅ 14 套 | ✅ 8 套 | ✅ 6 套 | [**✅ 已核验 28 套配置**](MATRIX.md) |
| **Apple M6 · 24 GB** | ✅ 12 套 | ✅ 13 套 | ✅ 6 套 | [**✅ 已核验 31 套配置**](MATRIX.md) |
| **Apple M4 Pro · 24 GB** | ✅ 17 套 | ✅ 9 套 | ✅ 3 套 | [**✅ 已核验 29 套配置**](MATRIX.md) |
| **Apple M4 · 24 GB** | ✅ 12 套 | ✅ 8 套 | ✅ 1 套 | [**✅ 已核验 21 套配置**](MATRIX.md) |
| **Apple M6 · 16 GB** | ✅ 22 套 | ✅ 6 套 | ✅ 1 套 | [**✅ 已核验 29 套配置**](MATRIX.md) |
| **Apple M4 · 16 GB** | ✅ 14 套 | ✅ 7 套 | ✅ 1 套 | [**✅ 已核验 22 套配置**](MATRIX.md) |
| **Apple M1 Pro · 16 GB** | ✅ 4 套 | ✅ 6 套 | ✅ 1 套 | [**✅ 已核验 11 套配置**](MATRIX.md) |
| **M3 / M5 Ultra · 512 GB** | 🟡 待点亮 | 🟡 待点亮 | 🟡 待点亮 | 待点亮：纯内存满血 4-bit 552B / 753B / 816B |
| **M2 Ultra · 192 GB** | 🟡 待点亮 | 🟡 待点亮 | 🟡 待点亮 | 待点亮：跨代 800 GB/s 带宽与 Hy4-Flash 224B 对照 |
<!-- M2M:HW_MATRIX_SUMMARY:END -->

---

## 仓库目录结构

```text
Model2Metal/
├── models/
│   ├── llm/          # 11 款前沿大语言模型目录（含 4 段式标准战报 README、meta.yaml、profiles/）
│   ├── image/        # 5 款前沿文生图模型目录（FLUX.2-klein-4B/9B、MiniMax H3-Image、Qwen-Image-2.1/Turbo、Z-Image-Turbo）
│   └── video/        # 2 款前沿视频模型目录（MiniMax H3 + pi-H3 1.5、Wan2.2-T2V-A14B）
├── machines/         # 整机 M2M-OCP 100% 三态满贯认证账本（`<chip>-<ram>g.yaml`）
├── model2metal/
│   ├── cli.py        # `m2m` 命令行工具（quickstart、detect、recommend、deploy、bench、certify、charts、leaderboard、challenge）
│   ├── bench/        # 零重依赖全三模态标准压测套件（`llm | image | video`）、vm_stat 零换页与热节流审计
│   ├── certify.py    # M2M-OCP 单配置五重硬门禁与整机满贯账本核验器
│   ├── charts.py     # 纯标准库 Apple Silicon Lab Telemetry Datasheet 矢量 SVG 图纸引擎
│   └── patches/      # 可直接导入的 MPS/MLX 算子与运行时补丁
├── docs/
│   ├── charts/       # 自动生成的明暗自适应 `< 30 KB` 矢量 SVG 工程图纸
│   ├── laws/         # Apple Silicon 推理五大实证法则
│   └── OPTIMIZATION_AND_CERTIFICATION.md  # M2M-OCP v2 物理测量口径与五重准入认证权威规范
├── scripts/          # 榜单/矩阵/贡献者账本与双语 README 自动同步生成器、Schema/AST 安全校验、证据脱敏、SOTA 雷达
├── CONTRIBUTORS.md   # 自动生成的永久贡献者与 Pomavia Lab 真机核验账本
├── MATRIX.md         # 自动生成的二维芯片 × 内存 × 模型速查表与三点基线标尺
├── LEADERBOARD.md    # 自动从 models/*/*/profiles/*.yaml 生成的全量榜单
└── README*.md        # 中英文门面文档（经 CI 守护自动同步徽章、最新突破、双档战绩与机型点亮进度）
```

---

## 协议与致谢

本项目基于 **Apache 2.0** 开源，官方真机复现测试由 **[Pomavia Lab](https://pomavia.com)** 提供硬件与工程支持。首批 M5 Ultra 256 GB 实测数据与原创 MPS/MLX 补丁由 [**@hiddendevj**](https://github.com/hiddendevj) 贡献，完整永久贡献者记录详见 **[CONTRIBUTORS.md](CONTRIBUTORS.md)**。
