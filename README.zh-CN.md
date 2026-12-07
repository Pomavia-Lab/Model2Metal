<div align="center">

<a href="https://model2metal.dev/zh-cn/">
  <img src="docs/assets/og-banner.jpg" alt="Model2Metal — Apple Silicon 真机实测与选机社区" width="840" />
</a>

# ⚡ Model2Metal

### 将前沿大模型、文生图与视频生成压榨到 Apple Silicon 裸金属极限

**采用「用户提交 + [Pomavia Lab](https://pomavia.com) 真机复现测试」模式的 Mac AI 模型优化开源库——所有通过真机测试的结果与贡献者（Contributor）均将被永久记录。**

[![Website](https://img.shields.io/badge/官网交互榜单-model2metal.dev-0ea5e9.svg)](https://model2metal.dev)
[![Verification Lab](https://img.shields.io/badge/官方真机测试方-Pomavia_Lab-10b981.svg)](https://pomavia.com)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Apple_Silicon_(M1--M6)-black.svg?logo=apple)](docs/laws/01-system-baseline.md)
[![Models](https://img.shields.io/badge/Models-18_款前沿模型-brightgreen.svg)](LEADERBOARD.md)
[![Contributors](https://img.shields.io/badge/永久贡献者名录-CONTRIBUTORS.md-orange.svg)](CONTRIBUTORS.md)
[![PRs Welcome](https://img.shields.io/badge/欢迎社区共建-PR_Welcome-ff69b4.svg)](CONTRIBUTING.md)

[**🌐 在线交互式排行榜 (model2metal.dev)**](https://model2metal.dev/zh-cn/) · [English](README.md) · [简体中文](README.zh-CN.md) · [全量榜单 LEADERBOARD](LEADERBOARD.md) · **[全机型矩阵 MATRIX](MATRIX.md)** · [永久贡献者名录 CONTRIBUTORS](CONTRIBUTORS.md) · [Apple Silicon 五大法则](docs/laws/01-system-baseline.md) · [提交配方与补丁](CONTRIBUTING.md)

</div>

---

## 为什么做 Model2Metal？

Apple Silicon 的模型优化经验长期散落在 Reddit、Discord、GitHub Issue 和过时的 M1–M3 博客里，更致命的是许多旧经验在 **M4 / M5 上会反向拖慢速度**（例如 M5 上开双 ANE 比纯 GPU `Q4A8` 慢 **57%**；MLA/GDN 架构盲目开 KV 量化反而掉速 **10%–38%**；`pi-H3 1.5` 直接跑 macOS MPS 会撞 `MPSGraph INT_MAX` 崩溃或出灰格噪点）。

**Model2Metal** 是一个**可执行、可校验、以模型为一级目录**的开源优化库：
- **每个模型一个独立目录**（`models/<llm|image|video>/<model-slug>/`）：包含避坑指南 `README.md`、结构化元数据 `meta.yaml`、按芯片/内存分档的 `profiles/*.yaml`（附可一键导入的 `omlx-recipe` 与启动脚本）。
- **真代码补丁直接可用**（`model2metal/patches/`）：开源我们实测验证的 `SolH3SwiGLU` 16K 分块补丁（修 `MPSGraph INT_MAX`）、95 KB 实时 AdaLN 低秩折叠（省 **26 GB** 显存）、`Wan2.2` `lightx2v` 4 步融合断言 + BF16 VAE 瘦身（省 **18 GB**）与 `TaylorSeer` 正则修复。
- **统一 `m2m` CLI**：自动识别本机芯片与内存、推荐能满血运行的配方、生成安全 `wired_limit_mb` 调优命令、一键校验并自动生成全库榜单。

---

## 核心实测战绩（Apple M5 Ultra 256GB 首发点亮）

### 1. 前沿大语言模型（纯内存极限 + >256GB SSD 混推）

| 模型 | 引擎与最优配方 | Prefill 峰值 | Decode 峰值 | 长上下文 Decode | 峰值 Wired | 模型目录 |
|---|---|---:|---:|---:|---:|---|
| **`Gemma-4-26B-A4B`** *(26B MoE 4-bit)* | oMLX `0.8.5 DFlash(b9)+TQ4` | **7,245 tok/s** | **328.9 tok/s** *(+19.6% vs 0.8.3)* | 64K: `122.3` *(+56%)* | 32.6 GB | [`models/llm/gemma-4-26b-a4b`](models/llm/gemma-4-26b-a4b) |
| **`Qwen4-35B-A3B`** *(35B MoE `oQ4e`/`oQ8h`)* | oMLX `0.8.6rc1 Q4A8(m64)+DFlash2+无损KV` | **12,660 tok/s** *(@16K)* | **308.9 tok/s** *(B4: 494; oQ8h: 236)* | 64K: `245.5` | 44.1 GB | [`models/llm/qwen4-35b-a3b`](models/llm/qwen4-35b-a3b) |
| **`Qwen3.6-35B-A3B`** *(35B MoE 4-bit)* | oMLX `0.8.6rc1 Q4A8(m64)+DFlash+无损KV` | **11,046 tok/s** *(@16K)* | **305.3 tok/s** *(+68.6%; B4: 497)* | 64K: `195.9` | 32.3 GB | [`models/llm/qwen3.6-35b-a3b`](models/llm/qwen3.6-35b-a3b) |
| **`Qwen3.8-Flash-Next`** *(180B 近无损 8-bit)* | oMLX `0.8.6rc1 Q8A8(m64)+TQ8+MTP5` | **6,182 tok/s** *(@32K, 64K +10.7%)* | **133.0 tok/s** *(B4: 157, +28.7%)* | 128K: `92.3` | 210.3 GB | [`models/llm/qwen3.8-flash-next`](models/llm/qwen3.8-flash-next) |
| **`DeepSeek-V4.1-Flash`** *(552B `oQ2.5e-mtp`)* | oMLX `Engram-SSD+Q4A8(m64)+CED+无损KV+MTP5` | **3,252 tok/s** *(+98%)* | **108.2 tok/s** *(+97%)* | 64K: `108.2` | 223.0 GB | [`models/llm/deepseek-v4.1-flash`](models/llm/deepseek-v4.1-flash) |
| **`DeepSeek-V4.1-Flash-1017`** *(510GB 官方原版 FP8)* | oMLX 五重双混推（Engram+MoE 0.70+A8+CED+MTP5） | **1,031 tok/s** | **31.2 tok/s** *(+395%)* | 32K: `26.3` | 220.8 GB | [`models/llm/deepseek-v4.1-flash`](models/llm/deepseek-v4.1-flash) |
| **`GLM-5.3-Flash`** *(320B MoE 4-bit)* | oMLX `纯内存+MTP5+TQ8` | **2,374 tok/s** *(+136%)* | **168.1 tok/s** | 128K: `155.9` | 195.9 GB | [`models/llm/glm-5.3-flash`](models/llm/glm-5.3-flash) |
| **`Muse-Spark-Open-816B`** *(820B `UD-IQ2_XXS`)* | llama.cpp Metal 4 `-b 8192 -ub 8192 -ctk f16 -lm mmap` | **711.9 tok/s** *(+33%)* | **30.5 tok/s** | 80K: `24.1` *(零换页)* | 226.0 GB | [`models/llm/muse-spark-open-816b`](models/llm/muse-spark-open-816b) |

### 2. 前沿文生图与视频生成（全量人工抽检首/中/尾帧与音轨）

| 模型 | 模态 | 最优配方 | 实测耗时 | 加速比 | 峰值显存 | 模型目录 |
|---|---|---|---:|---:|---:|---|
| **`MiniMax H3-Image`** | 文生图 | diffusers MPS BF16（6 步无 CFG） | **3.6s** (1K) · **14.6s** (2K) · **70.8s** (4K) | 原生 6 步 | 145.6 GB | [`models/image/minimax-h3-image`](models/image/minimax-h3-image) |
| **`FLUX.2-klein-9B`** | 文生图 | MPS 热态 / mflux MLX 8-bit | **3.45s** (MPS) · **5.7s** (MLX 冷启) | 2K 下 MLX 省 5× 显存 | **20.0 GB** *(MLX)* | [`models/image/flux2-klein-9b`](models/image/flux2-klein-9b) |
| **`Z-Image-Turbo`** | 文生图 | mflux 8-bit / BF16（8–9 步） | **7.9–8.9s** (1K) · **10.8s** (16:9) | 极速中英写实 | 31.4–36.8 GB | [`models/image/z-image-turbo`](models/image/z-image-turbo) |
| **`Qwen-Image-2.1 / Turbo`** | 文生图 | mflux MLX 8-bit（比 MPS 快 22%） | **21.1s** (标准) · **11.4s / 35.2s** (Turbo) | **3.0×** (2K) | ~33 GB | [`models/image/qwen-image-2.1`](models/image/qwen-image-2.1) |
| **`MiniMax H3 + pi-H3 1.5`** | 音画视频 | **实时 AdaLN 折叠 + 16K 分块 DWD** | **82.8s** (2步) · **162.2s** (4步) · **583.7s** (10秒!) | **13.8× – 27.0×** *(vs 37.2分)* | 147.5 GB | [`models/video/minimax-h3`](models/video/minimax-h3) |
| **`Wan2.2-T2V-A14B`** | 文生视频 | **`lightx2v` 4 步双 LoRA + BF16 VAE** | **82.5s** (480p) · **357.3s** (720p HD) | **21.4×** *(vs 29.4分)* | **90.0 GB** / **109.8 GB** | [`models/video/wan2.2-t2v-a14b`](models/video/wan2.2-t2v-a14b) |

> 按 Mac 芯片与内存档位速查全部 18 款前沿模型实测与三点基线标尺：见 **[MATRIX.md](MATRIX.md)** 与 **[LEADERBOARD.md](LEADERBOARD.md)**。

---

## 快速上手

```bash
git clone https://github.com/Pomavia-Lab/Model2Metal.git
cd Model2Metal
pip install -e .

m2m detect                         # 识别本机芯片、内存与 wired_limit
m2m recommend                      # 自动列出适合你这台 Mac 的最佳模型与配方
m2m show minimax-h3                # 查看完整调优配方与运行命令
m2m sys-tune --ram 256             # 生成对应内存档位的系统级调优命令
```

---

## 项目运作模式：用户提交 + Pomavia Lab 真机复现测试

为了杜绝无法复现的“截图跑分”与残次量化幻觉，Model2Metal 严格执行 **「社区用户提交 + Pomavia Lab 真机复现」** 双阶段验收机制：

1. **用户提交（Community Submission）**：任何开发者均可通过 PR 或 Issue（`m2m challenge`）提交引擎参数配方、量化配置或 4 级代码/算子补丁（`Engine Recipe` · `python-hook` · `weight-surgery` · `metal-kernel / git-diff`）。即使手头没有 256GB / 512GB 大内存真机，也可直接提交优化方案申请实验室测试。
2. **Pomavia Lab 真机复现（Bare-Metal Lab Verification）**：**[Pomavia](https://pomavia.com)** 作为 Model2Metal 官方硬件测试方，在标准化物理 Apple Silicon 真机集群上对候选提交执行冷缓存复现（核验 `iogpu.wired_limit_mb`、`vm_stat` 峰值 Wired 内存、`iostat` NVMe 零隐性换页，以及强制 `3/3` 确定性推理/视觉质量门禁）。
3. **测试结果与 Contributor 永久记录（Permanent Ledger）**：凡通过 **Pomavia Lab** 真机复现的配置（标注 `verified_by: Pomavia Lab`）及提交者 GitHub ID（`contributor`），均将**永久写入**开源库 [`CONTRIBUTORS.md`](CONTRIBUTORS.md)、[`LEADERBOARD.md`](LEADERBOARD.md)、`models/*/*/profiles/*.yaml` 与官网 [model2metal.dev](https://model2metal.dev/zh-cn/)。即便后续被更新的极速记录超越，历史突破与贡献者署名依然永久留档。

---

## 协议与致谢
本项目基于 **Apache 2.0** 开源，真机复现测试由 **[Pomavia Lab](https://pomavia.com)** 提供硬件与工程支持。首批 M5 Ultra 256 GB 实测数据与原创 MPS/MLX 补丁由 [**@hiddendevj**](https://github.com/hiddendevj) 贡献，完整永久记录详见 **[CONTRIBUTORS.md](CONTRIBUTORS.md)**。
