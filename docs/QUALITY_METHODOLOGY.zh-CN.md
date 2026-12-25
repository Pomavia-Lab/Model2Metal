# Model2Metal 离线量化质量评测方法论（`v2.1`）

> **语言版本**：[English](QUALITY_METHODOLOGY.md) · **简体中文**  
> **规范状态**：现行权威 `v2.1` 离线保真标准（`M2M-QSuite v2.1` · `M2M-KLD-16K v2.1` · `M2M-OCP` Gate 2）  
> **冻结清单 SHA-256**：`e57e1dbd2b56138309776d29b5c3a819999f2ced78068fd7398879c998c72de8`  
> **关联文档**：[M2M-OCP 开放认证协议（`OPTIMIZATION_AND_CERTIFICATION.md`）](OPTIMIZATION_AND_CERTIFICATION.md) · [快速上手（`QUICKSTART.zh-CN.md`）](QUICKSTART.zh-CN.md) · [贡献指南（`CONTRIBUTING.md`）](../CONTRIBUTING.md)

---

## 1. 双轨设计哲学：外借绝对天赋 × 自测端侧保真

评估 Apple Silicon 本地大模型与生图/视频部署方案时，必须把两件本质不同的事情解耦：

1. **满血模型绝对天赋（外部权威榜单）**：模型本身的智力上限继续直接引用国际公认的外部基准（文本/多模态采用 **Artificial Analysis Intelligence Index**，生图/视频采用 **Artificial Analysis Image / Video Elo**），避免重复造轮子。
2. **端侧量化与运行时优化保真度（Model2Metal 自测）**：重点填补外部云端榜单从未覆盖的空白——当模型经过**激进文件级量化**（`8-bit` 至 `<2-bit` GGUF `UD-Q*`/`IQ*`、MLX `oQ*`、DiT `i8x`/`i4x`）并叠加 **Apple Silicon 运行时有损压缩**（`NVFP4` / `TurboQuant` / `Q4_0` / `INT8` KV Cache、`Splash --weights auto`、`Apple7/8 BF16 -> FP16` 转换）后，究竟保留了多少真实能力与分布保真度。

### 1.1 为什么淘汰 `v2.0` 轻量抽检

`v2.0` 采用 `36` 题抽检（`HumanEval-16` + `GSM8K-20`）配合较短的纯英文 Wiki/Code 困惑度测试。对全库 18 款模型进行全量审计后，确认了 4 项结构性硬伤：

- **题库过时与天花板撞顶**：2025–2026 旗舰模型在 2021 年基础 Python 与小学应用题上极易打满，`4-bit`、`3-bit`、`2.8-bit` 全员 `100.0%`，完全看不出精度梯度。
- **小样本抖动导致质量倒挂**：仅 `36` 题时错 1 题即波动 `5.0–6.2` 个百分点，抽样噪声彻底淹没真实量化退化，甚至出现物理 KLD 偏移放大近 `9×` 的 `2.1-bit` 在主列反超 `3.6-bit` 的荒谬倒挂。
- **物理指标埋藏、粗粒度混用与代理替代**：单调干净的 KLD 被藏在次级详情里，部分模型缺 KLD，不同真实 GGUF 文件（`UD-Q2_K_XL` / `UD-IQ2_M` / `UD-IQ2_XXS` / `Q2_ENCODE`）曾被合并到粗粒度键名或用内存动态代理替代。
- **运行时有损压缩审计缺口**：`Splash --weights auto`（将非专家 BF16 层与 `lm_head` 动态压为 `Q8_0`）尚未纳入 Layer 2 `runtime_modifiers` 闭环审计。

### 1.2 为什么 `v2.1` 坚决拒绝黑盒综合公式

`v2.1` 坚持 **双轨透明标准**，**绝不用自定义拍脑袋权重把 KLD 揉进恢复率百分比**：

- **轨 A — 满血能力恢复率（`M2M Recovery %`）**：沿用 Red Hat / Neural Magic（vLLM 生态）与 Unsloth 通行的 `Accuracy Recovery` 国际标准定义，在 **4 套国际权威开源基准、共 `841` 道 100% 程序自动判分题**上直接衡量相对满血原版（`100.0%`）的能力保留比例。
- **轨 B — 零方差底层物理分布标尺（`M2M-KLD-16K`）**：在冻结的四域 `16,509` 词元语料上，针对**真实落盘权重文件**精确测量前向 KL 散度（`kld_4domain`）、Top-1 词元决策一致率（`top1_agreement_pct`）及 20 题长生成 6-gram 复读率（`ngram_loop_rate`）。

双轨指标始终并列透明呈现，仅在最终保真评级（`fidelity_grade`）上通过公开可验算的 **木桶降级原则**（[§5](#5-四级木桶降级保真评级fidelity_grade-14--gate-2-fail)）联合把关。

---

## 2. 轨 A — 满血能力恢复率（`M2M Recovery %`）

### 2.1 冻结四大权威基准套件（`M2M-QSuite v2.1`，`N = 841`）

全部题目均采用 **100% 确定性程序判分（零 LLM-as-a-Judge 偏见、零人工评分、固定 `seed = 42` 分层抽样）**：

| 维度键名 | 国际开源权威基准 | 专项暴露的量化退化类型 | 冻结样本量 | 确定性判分机制 |
| :--- | :--- | :--- | ---: | :--- |
| **`code`** | **LiveCodeBench v6**（`release_v6`，`test6.jsonl`，竞赛时间 `2025-01-26` 至 `2025-04-06`） | 低比特算法逻辑断裂、边界条件遗漏、代码语法破损 | **60 题**（`40` Medium + `20` Hard；`30` AtCoder + `30` LeetCode；`30` `stdin` + `30` `functional`） | 隔离非特权无网 Python 沙盒执行全量公开/隐藏单测（`pass@1`，`temp=0.0`） |
| **`tool`** | **BFCL v4**（Berkeley Function Calling Leaderboard 精选分层） | **低比特最先塌陷的 Agent 雷区**：函数错选、嵌套 JSON Schema 破坏、参数名/类型错误、无关题幻觉调用 | **140 题**（`30` Simple / `30` Multiple / `30` Parallel [`15` parallel + `15` parallel_multiple] / `30` Live [`10` simple + `10` multiple + `5` parallel + `5` parallel_multiple] / `20` Irrelevance [`10` 基础 + `10` live]） | 严格 AST 与 JSON Schema 校验（并发多调用顺序无关匹配；无关题严格拒答检验） |
| **`reason`** | **MATH-500（Level 4–5 难档）** + **GPQA Diamond** | 多步符号推理偏移、代数化简出错、研究生级科学推理掉智 | **100 题**（`60` MATH-500 [`30` L4 + `30` L5，覆盖 7 个学科] + `40` GPQA Diamond [`4` 生物、`19` 化学、`17` 物理]） | 括号配平 `\boxed{...}` 提取 + `sympy` 符号等价校验（含纯标准库代数降级）+ 严格末行 `A`/`B`/`C`/`D` 选项提取 |
| **`instruct`** | **Google IFEval**（官方全量） | 多重硬约束叠加下（字数、段落、禁用词、大小写、JSON/Markdown 格式）的指令遗忘与格式漂移 | **541 题**（覆盖全部 `25` 类规范指令、共 `834` 条可验证约束） | 官方 **Prompt-Level Strict Accuracy**（全部 25 个严格校验器） |

**统计精度跃升**：样本量从 `36` 题（`v2.0`）提升至 **`841` 题**（`v2.1`），将 95% Wilson 统计误差半宽从单题跳动 `±5.0–6.2%` 压缩至 **`±1.2%–1.8%`**，彻底根治小样本倒挂，同时在本地并发推理下保持可控耗时。

### 2.2 完整数学公式（零黑盒、完全可复算）

设满血参考基线在维度 $i \in \{\text{code}, \text{tool}, \text{reason}, \text{instruct}\}$ 上的绝对通过率为 $R_i \in [0, 100]$（%），候选量化档 $q$ 的绝对通过率为 $S_{q,i} \in [0, 100]$（%）：

1. **单维截断恢复率（`*_recovery_pct`）**：
   - 常规情形（$R_i \ge 15.0\%$）：
     $$\text{Rec}^{\text{raw}}_{q,i} = \frac{S_{q,i}}{R_i} \times 100, \qquad \text{Rec}_{q,i} = \min\!\left(100.0,\ \max\!\left(0.0,\ \text{Rec}^{\text{raw}}_{q,i}\right)\right)$$
     原始未截断值（`*_recovery_raw_pct`）完整保留供审计，进入总分前截断至 `[0, 100]`，防止随机波动导致页面出现 `>100%` 的误导性数值。
   - **低基线分母保护（$R_i < 15.0\%$）**：当某小模型在极难维度上原版绝对分低于 `15.0%` 时，为避免极小分母把 1 题波动放大成 `20%+` 畸变，该维度自动切换为有界线性差值扣分，并将维度键记录到 `low_baseline_dims`：
     $$\text{Rec}_{q,i} = \max\!\left(0.0,\ \min\!\left(100.0,\ 100.0 - 2.5 \cdot \max\!\left(0.0,\ R_i - S_{q,i}\right)\right)\right)$$
2. **四维等权满血能力恢复率（`recovery_pct`）**：
   $$\text{Recovery}_q = \frac{1}{4}\sum_{i \in \{\text{code},\ \text{tool},\ \text{reason},\ \text{instruct}\}} \text{Rec}_{q,i}$$
3. **短板预警值（`min_dim_recovery_pct`）**：
   $$\text{MinDimRec}_q = \min_{i \in \{\text{code},\ \text{tool},\ \text{reason},\ \text{instruct}\}} \text{Rec}_{q,i}$$
   防止高指令遵循分数遮盖 Agent/代码短板，并作为 Gate 2 硬底线（`min_dim_recovery_pct >= 55.0%`）。
4. **95% Wilson 置信区间半宽（`recovery_ci95_pct`）**：
   对第 $i$ 维（$n_i$ 题中通过 $k_i$ 题，$\hat{p}_i = k_i / n_i$，$z = 1.959964$），单维 Wilson 得分半宽（百分点）为：
   $$h_i = 100 \cdot \frac{z \sqrt{\frac{\hat{p}_i (1 - \hat{p}_i)}{n_i} + \frac{z^2}{4 n_i^2}}}{1 + \frac{z^2}{n_i}}$$
   按参考分母 $R_i$ 传播（$R_i \ge 15.0\%$ 时除以 $R_i / 100$，低基线保护时乘以线性斜率 $2.5$），再对四个独立等权维度合成：
   $$\sigma_{\text{rec},i} = \begin{cases} \dfrac{h_i}{R_i / 100}, & R_i \ge 15.0\% \\ 2.5 \cdot h_i, & R_i < 15.0\% \end{cases}, \qquad \text{CI95}_q = \frac{1}{4}\sqrt{\sum_{i=1}^{4} \sigma_{\text{rec},i}^2}$$

### 2.3 确定性推理、思维链剥离、截断监控与沙盒隔离

- **统一推理参数**：全量采用 `temperature = 0.0`、`seed = 42` 贪心解码；若某模型官方明确要求非零采样才可正常思考，仍冻结 `seed = 42` 并在 `meta.yaml` 记录 `eval_sampling`。
- **思考模型思维链剥离与截断门禁（`truncation_rate_pct <= 2.0%`）**：
  - `runner_api.py` 自动识别接口返回的 `reasoning_content` / `reasoning` 字段以及正文中的 `<think>...</think>`、`<thought>...</thought>`、`<|thought|>...</|thought|>` 区块，判分前统一剥离思维链、只评最终答案区。
  - 默认输出预算为 `tool`/`instruct` `max_tokens = 4096`（Pass-2 重试上限 `8192`）、`code`/`reason` `max_tokens = 8192`（Pass-2 重试上限 `max_tokens_hard = 32768`）。
  - **混合思考模型的分维度思考策略**：对支持思考开关的混合推理模型（如 Qwen3.8/Qwen4），复杂算法与科学推理维度（`code`、`reason`）保持原生思考开启，而直接工具调用与格式遵循维度（`tool`、`instruct`）可在基准与全部候选变体上统一使用 `chat_template_kwargs: {"enable_thinking": false}`（`--disable-thinking-dims tool instruct`），并将精确策略原样写入 `eval_sampling`（例如 `temp=0.0, seed=42, think=code+reason(cap32k), nothink=tool+instruct`），保证全程公平对齐。
  - **深思考双轨截断门禁（`truncation_rate_pct` + `non_thinking_truncation_rate_pct`）**：
    - 凡触发 `finish_reason == "length"` 或出现未闭合思考标签的样本均计入总截断率 `truncation_rate_pct`（其中非思考维度 `tool`/`instruct` 截断单独计入 `non_thinking_truncation_rate_pct`）。
    - 普通非思考评测与全部 Layer 2 运行时修饰器维持严格的 **`truncation_rate_pct <= 2.0%`** 硬上限不变。
    - 对于开启 32K 深度思考的评测（`eval_sampling` 含 `"think="` 或显式记录 `non_thinking_truncation_rate_pct`），实测证实即便无损 8-bit 原版也会在极难 AtCoder 算法题上自然触顶 `32,768` 思考上限（总截断 `1.8%–3.7%`），而非思考维度保持 `< 0.6%`。因此 Gate 2 启用**双轨上限**：**`non_thinking_truncation_rate_pct <= 2.0%` 且 `truncation_rate_pct <= 6.0%`**，在保护无损基准不被误杀的同时精准拦截低比特复读与截断崩塌。
- **逐题 JSONL 断点续跑**：每完成 1 题即原子追加刷新至 JSONL，本地或云端中断后可秒级从下一题接续，零重复请求浪费。
- **LiveCodeBench 隔离沙盒**：候选 Python 代码在独立临时目录中的非特权子进程运行，清空多余环境变量（`PYTHONNOUSERSITE=1`），拦截 `socket`/`urllib` 外网访问，禁止写入沙盒外目录，施加 POSIX `RLIMIT_CPU`（`5s`）/ `RLIMIT_FSIZE` / `RLIMIT_AS`（`1024 MB`，macOS arm64 上安全容错），并在 `10s` 墙钟超时后以独立进程组 `SIGKILL` 彻底清理死循环。

---

## 3. 轨 B — 零方差底层物理分布标尺（`M2M-KLD-16K`）

当两个相邻精细量化档（如 `UD-IQ2_M` 与 `UD-Q2_K_XL`，仅差 `0.2 bpw`）在 841 题上落入彼此 `±1.5%` 的统计置信区间内时，轨 B 在 **~16,500 个词元预测位点** 上提供**零抽样方差的物理裁决标尺**。

### 3.1 冻结四域 `CC0-1.0` 原创语料（`M2M-KLD-16K v2.1`）

专为 Model2Metal `v2.1` 原创编写的 `CC0-1.0` 语料（100% 零版权粘贴、零内部标识、零隐私/凭据）：

| 文件路径 | 覆盖领域 | `o200k_base` 词元数 | `cl100k_base` 词元数 | 字节数 | 内容范围 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `kld_corpus/kld_en.txt` | 英文科技与科学论述 | `4,042` | `4,080` | `22,342` | GPU Roofline、Raft/Paxos、编译器 SSA、混合精度误差传播、CRISPR-Cas、宏观货币传导 |
| `kld_corpus/kld_zh.txt` | 中文技术与长文推理 | `4,203` | `5,890` | `14,025` | LSM-Tree vs B+Tree、现代虚拟内存、低比特通道敏感度、分布式事务、光刻热力学、中文逻辑谬误辨析 |
| `kld_corpus/kld_code.txt` | 多语言真实源码 | `4,204` | `4,193` | `14,139` | Python、Rust、TypeScript、Swift 与 Metal Shading Language（MSL） |
| `kld_corpus/kld_tool.txt` | Agent 工具调用与 Git Diff | `4,060` | `4,066` | `14,066` | 嵌套 OpenAI JSON Schema 函数定义、并发工具调用、报错重试恢复、统一格式 Git Diff |
| **合计** | **四域均衡语料** | **`16,509`** | **`18,229`** | **`64,572`** | 主计数分词器 `tiktoken:o200k_base`（单域标称 `~4,096` tokens） |

### 3.2 核心物理公式

在全部 $N$ 个教师强制（teacher-forced）预测位点 $t \in \{1, \dots, N\}$ 上，设满血参考模型的词表概率分布为 $P_{\text{ref}}(\cdot \mid x_{<t})$，候选量化模型的分布为 $P_{\text{cand}}(\cdot \mid x_{<t})$：

1. **四域前向 KL 散度（`kld_4domain` 及分域 `kld_en`、`kld_zh`、`kld_code`、`kld_tool`）**：
   $$D_{\text{KL}}\!\left(P_{\text{ref}} \,\|\, P_{\text{cand}}\right) = \frac{1}{N}\sum_{t=1}^{N}\sum_{v \in \mathcal{V}} P_{\text{ref}}(v \mid x_{<t}) \log \frac{P_{\text{ref}}(v \mid x_{<t})}{P_{\text{cand}}(v \mid x_{<t})}$$
   `0.0` 表示词元分布与参考原版完全一致；数值越小保真度越高。
2. **Top-1 词元决策一致率（`top1_agreement_pct`）**：
   $$\text{Top1Match} = \frac{1}{N}\sum_{t=1}^{N} \mathbb{I}\!\left[\arg\max_{v \in \mathcal{V}} P_{\text{cand}}(v \mid x_{<t}) = \arg\max_{v \in \mathcal{V}} P_{\text{ref}}(v \mid x_{<t})\right] \times 100\%$$
   衡量量化版与原版在 ~16,500 个预测位点上选出**完全同一个最优词元**的比例（典型参考区间：`8-bit` `>98.5%`、优质 `4-bit` `93%–97%`、`3-bit` `88%–93%`、动态 `2-bit` `80%–88%`）。
3. **20 题长生成复读率（`ngram_loop_rate`）**：
   20 道开放式长文本生成题中触发 6-gram 病态复读的比例，Gate 2 硬上限 **`<= 2.0%`**。

### 3.3 双后端真实文件实测与跨格式对齐

- **严禁内存代理冒充**：每个 `v2.1` 变体必须针对**真实落盘的量化权重文件**实测；`model2metal/schema.py` 与 `model2metal/certify.py` 对 `eval_engine` 含 `"proxy"`（不区分大小写）的 `v2.1` 变体直接硬拦截。
- **GGUF 后端（`llama.cpp` / `Splash`）**：使用 `llama-perplexity`（`--kl-divergence-base` / `--save-all-logits`）对照同模型 `BF16` 或 `Q8_0` GGUF 原版，直接从保存的参考与候选 logits 精确计算 `kld_4domain` 与 `top1_agreement_pct`。
- **MLX 后端（`oMLX` / `mlx-lm`）**：通过 Python MLX 脚本以 2K 滑窗流式前向遍历四域语料，在低内存占用下从 Metal 张量直接算出精确前向 KLD 与 `top1_agreement_pct`。
- **跨格式对齐红线（`< 0.005`）**：当同一模型同时提供 MLX（`oQ8h` / `MLX-8bit`）与 GGUF（`Q8_0`）高精参考权重时，先核验两者互测 KLD **`< 0.005`**，保证 MLX 与 GGUF 两大生态的 KLD 可公平同台对比。

---

## 4. Layer 2 — 运行时有损修饰器增量审计

Model2Metal 严格区分**纯无损系统优化**与**数值有损运行时修饰器**：

- **纯无损优化（零重复测量）**：更换 Apple Silicon 芯片、调整 `iogpu.wired_limit_mb`、静态表 NVMe 流式卸载（`os.preadv`）以及严格无损的投机解码拒绝采样（`DFlash2`、`MTP`、`NextN`）均**不改变目标词元分布**，直接复用 Layer 1 权重质量卡。
- **6 类有损运行时修饰器（强制 Layer 2 Gate 2 增量审计）**：任何会改变激活、KV Cache 或非专家层数值精度的运行时开关，均须在同一权重文件下执行 A/B 对照审计并写入 `meta.yaml -> quant_quality.runtime_modifiers`：

| 修饰器 ID（`V21_MODIFIER_FLOORS`） | 覆盖机制 | 受控 A/B 审计方法 | Gate 2 准入底线 |
| :--- | :--- | :--- | :--- |
| **`splash_weights_auto`** | `Splash --weights auto`（将非专家 BF16 层与 `lm_head` 动态压为 `Q8_0`） | 同 GGUF 对照 `--weights native` vs `--weights auto`：测 Logit KLD 增量 + `BFCL`/`IFEval` 能力差值 | `logit_kld_delta <= 0.05` · 能力降幅 `<= 1.5 pp`（`capability_delta_pp >= -1.5`） |
| **`nvfp4_kv`** | 4-bit NVFP4 E2M1（block-16）KV Cache | 同权重对照 `BF16`/`INT8` KV：测 Logit KLD 增量 + `16K`/`32K` 3-Needle + `16K` 长文 IFEval | `logit_kld_delta <= 0.15` · `16K 3-Needle >= 90.0%` · `32K 3-Needle >= 85.0%` |
| **`tq4_kv`** | `oMLX` TurboQuant 4-bit KV Cache | 同权重对照无损 KV：测 Logit KLD 增量 + `16K`/`32K` 3-Needle + `16K` 长文 IFEval | `logit_kld_delta <= 0.15` · `16K 3-Needle >= 85.0%` · `32K 3-Needle >= 75.0%` |
| **`q4_0_kv`** | `llama.cpp` `Q4_0` KV Cache（`-ctk q4_0 -ctv q4_0`） | 同权重对照 `F16` KV：测 Logit KLD 增量 + `16K`/`32K` 3-Needle 检索率 | `logit_kld_delta <= 0.15` · `16K 3-Needle >= 85.0%` · `32K 3-Needle >= 75.0%` |
| **`int8_kv` / `q8_0_kv` / `tq8_kv`** | 8-bit KV Cache（`INT8` / `Q8_0` / `TurboQuant 8-bit`） | 同权重对照无损 KV：近无损快检 | `logit_kld_delta <= 0.03` · `16K 3-Needle >= 95.0%` · `32K 3-Needle >= 95.0%` |
| **`bf16_to_fp16`** | Apple7/Apple8（`M1*`/`M2*`）原生 `BF16 -> FP16` 权重/激活转换 | 张量数值等价 KLD 增量 + 溢出截断计数 + `16K`/`32K` 3-Needle | `logit_kld_delta <= 0.03` · **`clamped_count == 0`**（零 FP16 溢出截断） |

---

## 5. 四级木桶降级保真评级（`fidelity_grade 1–4` + Gate 2 FAIL）

为避免单一指标漏检退化，`fidelity_grade` 严格遵循 **木桶降级原则（Conservative Bucket-Floor）**：

$$\text{fidelity\_grade} = \max\!\left(\text{grade}(\text{recovery\_pct}),\ \text{grade}(\text{kld\_4domain})\right)$$

只要轨 A 与轨 B 同时存在，即**取更保守（数字更大）的那一档**。例如某变体虽测得 `recovery_pct = 99.0%`（1 级），但 `kld_4domain = 0.120`（3 级），系统会强制判定为 **`3`（`🟡 轻度有损`）**，绝不虚标为 1 级。`model2metal/schema.py` 与 `model2metal/certify.py` 会在 CI 中自动复算并**拒绝任何人工拔高 `fidelity_grade` 的提交**。

### 5.1 LLM / VLM 保真评级与 Gate 2 准入表

| `fidelity_grade` | 状态标签 | `recovery_pct` 条件 | `kld_4domain` 条件（有本地原版时） | 硬门禁与典型场景建议 |
| :---: | :--- | :---: | :---: | :--- |
| **`1`** | 🟢 **近无损**（`Near-Lossless`） | `>= 98.0%` | `<= 0.030` | `8-bit`、`6-bit`、极优 `5/4-bit`；等效满血，全场景主力 |
| **`2`** | 🟢 **高保真**（`High Fidelity`） | `93.0% – 97.9%` | `0.031 – 0.080` | 主流 `4-bit`、优质 `3-bit`；编程、工具调用与深推理稳健主力 |
| **`3`** | 🟡 **轻度有损**（`Moderate Loss`） | `83.0% – 92.9%` | `0.081 – 0.180` | 优质动态 `2-bit`（`UD-Q2_K_XL` / `UD-IQ2_XXS`）；日常对话、摘要、轻度编程可用，复杂 Agent 偶发细节毛刺 |
| **`4`** | 🟠 **明显有损**（`Noticeable Loss`） | `72.0% – 82.9%` | `0.181 – 0.350` | 极窄 `2-bit` / `<2-bit`（`UD-IQ1_M`）；仅适合低内存轻聊尝鲜，不建议严肃编程或严格 JSON 工具链 |
| **`FAIL`** | ❌ **门禁拦截**（`FAIL`） | `< 72.0%` 或 `min_dim_recovery_pct < 55.0%` | `> 0.350` | 触发 `ngram_loop_rate > 2.0%`、非思考 `truncation_rate_pct > 2.0%` 或深思考 `non_thinking_truncation_rate_pct > 2.0%` / `truncation_rate_pct > 6.0%` 亦直接判 FAIL；**CI 硬禁入公开仓** |

### 5.2 特殊场景透明规则（零虚构、零双标）

1. **`kld_fastpass`（高精 8-bit 次高档快通）**：
   - 若某 `8-bit` 权重（`oQ8h` / `MLX-8bit` / `Q8_0`）**本身即该模型的最高本地原版**，必须跑完 `841` 题作为 `100.0%` 分母（`ref_kind: "local_q8"`）。
   - 若某模型同时拥有本地 `BF16` 原版（`ref_kind: "local_bf16"`）与次高 `8-bit` 变体，且该 `8-bit` 实测 **`kld_4domain < 0.005`** 且 **`top1_agreement_pct >= 98.5%`**，允许跳过耗时的 `LiveCodeBench` + `MATH/GPQA` 重跑，仅执行快速的 `BFCL + IFEval` 格式漂移验证，并显式标记 `eval_mode: "kld_fastpass"`；未测维度留空（`null`），**绝不编造分数**。
2. **云端 `official_api` 满血精度锁死（`>256 GB` 超大模型）**：
   - 对 256 GB 统一内存装不下原版权重的超大规模 MoE 模型（如 `552B–816B`），用完全相同的冻结 `841` 题调用一次已验证的官方满血（`BF16`/`FP16`/`FP8`）API 拿到 `100.0%` 分母（`ref_kind: "official_api"`，记录 `ref_api_model`、`ref_provider`、`ref_date`）。
   - **OpenRouter 强制精度护栏**：OpenRouter 默认按最低价路由时经常悄悄选中 `fp4` / `nvfp4` / `mxfp4` 节点，若拿 4-bit 云端端点当 `100%` 分母会人为虚高本地低比特恢复率。`runner_api.py` 检测到 OpenRouter 地址时，会强制在请求体注入：
     ```json
     "provider": {
       "quantizations": ["bf16", "fp16", "fp8"],
       "allow_fallbacks": false
     }
     ```
     并将实际响应的 `provider` 字段写入原始回执 JSONL 供全程审计。
3. **`none_absolute_only` 诚实降级**：
   - 若极少数新发布超大模型在实测窗口内暂无公开确认的 `BF16`/`FP16`/`FP8` 端点（例如第三方云端仅标明 `FP4` 或未披露精度），条目显式标注 `ref_kind: "none_absolute_only"` 与 `eval_mode: "absolute_only"`。
   - 此时直接展示四维绝对均分（`abs_score_pct`）与分维通过率，照常校验截断门禁与 `ngram_loop_rate <= 2.0%`，**绝不虚构 `recovery_pct`**；待满血端点就绪后单补一次分母即可原地升级。
4. **社区衍生微调透明披露（`fine_tune_derivative: true`）**：
   - 当某社区量化权重基于二次微调/去审查（abliterated）衍生基座而非官方原版权重构建时，必须显式标注 `fine_tune_derivative: true`、非空 `derivative_base` 与清晰 `summary` 披露。
   - 对照官方原版测得的跨基座 `kld_4domain` 如实落盘供审计但不触发原版 `0.350` 熔断；保真评级采用保守封顶 **`>= 3`（`max(3, grade_from_recovery)`）**，确保衍生微调永不与原版 4-bit/8-bit 并列 1–2 级；在深思考评测且 `ngram_loop_rate == 0.0` 时允许 `non_thinking_truncation_rate_pct <= 3.0%`（且总截断 `<= 6.0%`）。普通原版变体严禁绕过 `kld_4domain <= 0.350` 或 `non_thinking_truncation_rate_pct <= 2.0%` 门禁。

---

## 6. 生图与视频模态标准（`SSIM` + `LPIPS`）

生图与视频继续坚守国际学术界与工业界公认的 **`SSIM`**（Wang et al. 2004，`11x11` 高斯窗结构相似性）与 **`LPIPS`**（Zhang et al. 2018 AlexNet 感知距离），在固定 `seed = 42` 下对照无损 `BF16` 参考渲染，并将提示词从 `3` 条扩容为冻结视觉压力测试集：

- **生图冻结套件（`10` 题，`media_prompts/image_10_prompts.jsonl`，`seed = 42`）**：
  `img_01_portrait_skin_hands`（人像皮肤/手指）、`img_02_bilingual_typography`（中英文排版）、`img_03_architectural_perspective`（建筑透视直线）、`img_04_glass_metal_reflections`（玻璃/金属反光）、`img_05_low_light_night`（暗光夜景噪点）、`img_06_complex_multi_object`（复杂多物体构图）、`img_07_natural_landscape_texture`（自然风光纹理）、`img_08_macro_micro_details`（微距细节）、`img_09_stylized_illustration`（风格化插画）、`img_10_hdr_cinematic_motion`（高动态电影动势）。
- **视频冻结套件（`5` 题，`media_prompts/video_5_prompts.jsonl`，`seed = 42`）**：
  `vid_01_camera_motion`（大幅运镜）、`vid_02_fluid_cloth_physics`（流体与织物物理）、`vid_03_human_animal_articulation`（人物/动物关节运动）、`vid_04_night_reflections`（夜景动态反光）、`vid_05_continuous_tracking_shot`（长镜连续跟拍）。

### 6.1 生图 / 视频木桶降级评级表

$$\text{fidelity\_grade} = \max\!\left(\text{grade}(\text{SSIM}),\ \text{grade}(\text{LPIPS})\right)$$

| `fidelity_grade` | 状态标签 | `SSIM` 条件 | `LPIPS` 条件 | 适用建议 |
| :---: | :--- | :---: | :---: | :--- |
| **`1`** | 🟢 **近无损**（`Near-Lossless`） | `>= 0.97` | `<= 0.04` | 像素与感知层面与 `BF16` 几乎无差异 |
| **`2`** | 🟢 **高保真**（`High Fidelity`） | `>= 0.90` | `<= 0.10` | 结构稳定、文字清晰，仅极细微纹理波动 |
| **`3`** | 🟡 **轻度有损**（`Moderate Loss`） | `>= 0.84` | `<= 0.18` | 主体与构图完整，局部高频细节柔化或光影轻微漂移 |
| **`4`** | 🟠 **明显有损**（`Noticeable Loss`） | `>= 0.80` | `<= 0.25` | 适合低内存快速草图预览，相对 `BF16` 有肉眼可见结构/色彩差异 |
| **`FAIL`** | ❌ **门禁拦截**（`FAIL`） | `< 0.80` | `> 0.25` | 结构崩坏、严重伪影或感知偏移过大，Gate 2 硬拦截 |

---

## 7. 冻结资产完整性与防数据污染登记表

### 7.1 防数据污染红线

为防止公开爬虫将评测题纳入未来预训练语料，同时严格遵守上游数据集许可（特别是 HuggingFace 门控的 `Idavidrein/gpqa` Diamond 题目），Model2Metal 强制执行 **「公开仓零原题」** 政策：

- 公开代码仓（`scripts/quality_eval/manifest.py`、`docs/QUALITY_METHODOLOGY.md`、`docs/QUALITY_METHODOLOGY.zh-CN.md`）**仅公开**上游仓库、锁定 Commit SHA、分层题量、抽样规则与 **SHA-256 校验和**；
- **绝不向 Git 仓库或文档提交任何原始评测题目文本、测试用例内容或标准答案**；
- 本地运行器在执行前会依据 `SHA256SUMS.txt` 逐一核验全部 13 份冻结文件的 SHA-256 与条目数。

### 7.2 全部 13 份冻结文件校验总表

| 相对路径（相对于套件根目录） | 上游来源 / 资产说明 | 锁定 Commit SHA | 规模 / 词元数 | 协议 | 精确 SHA-256 摘要 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dataset_manifest.json` | Model2Metal 冻结清单（仅含 ID 与哈希） | — | `841` LLM + `4` KLD + `15` 媒体 | CC0-1.0 / Metadata | `e57e1dbd2b56138309776d29b5c3a819999f2ced78068fd7398879c998c72de8` |
| `benchmarks/benchmarks_meta.json` | 基准来源与分层统计元数据 | — | 共 `841` 题（`seed=42`） | Metadata | `dd9c85cb3feb71c625d561dd1e34656209fe7c3c29d5996e311921ae013d0585` |
| `benchmarks/lcb_60.jsonl` | `livecodebench/code_generation_lite`（`test6.jsonl`，`release_v6`） | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` | `60` 题（`40` 中 + `20` 难） | CC-BY-4.0 / MIT | `50d7fbd33a0f1643813f078250a3324cfba1a1212dadbcfb1e2357c6ccc6b60c` |
| `benchmarks/bfcl_140.jsonl` | `ShishirPatil/gorilla`（`bfcl_eval/data`，BFCL v4） | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | `140` 题（`5` 类分层） | Apache-2.0 | `6e771d9a2acb159efc62d056300de83cb9dba4bde65930783419a85d5a7f3446` |
| `benchmarks/math_gpqa_100.jsonl` | `HuggingFaceH4/MATH-500`（`test.jsonl`）+ `Idavidrein/gpqa`（`gpqa_diamond.csv`） | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` / `83022cefff930aea54f654c0b282e74b9eeda5c6` | `100` 题（`60` MATH + `40` GPQA） | MIT + CC-BY-4.0（门控） | `1331d7ecd05503f23f91eb5b371cd9898e6f38cbccbe8a14ea093d0eca670108` |
| `benchmarks/ifeval_541.jsonl` | `google/IFEval`（`ifeval_input_data.jsonl`） | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `541` 题（`834` 条约束） | Apache-2.0 | `ea5afd5e04c16032272cf3358aa0845bc1e51df2b4b4924730d3b1e5087b9010` |
| `kld_corpus/kld_corpus_meta.json` | `M2M-KLD-16K v2.1` 四域语料统计元数据 | — | `16,509` `o200k_base` tok | CC0-1.0 | `4539cd91e1f247c87f30740bf1f37f036ea2769b650b3130ee9a55e81ae27b88` |
| `kld_corpus/kld_en.txt` | 原创英文科技与科学论述语料 | — | `4,042` `o200k_base` tok | CC0-1.0 | `456db66ee06bbbb013054e7a5fd76ebe585f9ff4a807ac88dfcfd3dbcb432223` |
| `kld_corpus/kld_zh.txt` | 原创中文技术与逻辑推理语料 | — | `4,203` `o200k_base` tok | CC0-1.0 | `fc0ccf193993e39b1abecf82ea0d0b5582d7e5de715fcf0663e4cdc8bd018006` |
| `kld_corpus/kld_code.txt` | 原创 Python/Rust/TS/Swift/MSL 源码语料 | — | `4,204` `o200k_base` tok | CC0-1.0 | `1b77eeedf17c6e37fe84cfaf52453d1d9091a281534e300e48e20dde6961c101` |
| `kld_corpus/kld_tool.txt` | 原创 JSON Schema 工具调用与 Git Diff 语料 | — | `4,060` `o200k_base` tok | CC0-1.0 | `ec99826ab65db5e70773444713183b7e3566c61e22155ef0931842c7c9cbadbe` |
| `media_prompts/image_10_prompts.jsonl` | 原创 `10` 类视觉压力提示词（`seed=42`） | — | `10` 条 | CC0-1.0 | `37cdf9952c375301a1d3f7df129f1c562fa4122a13bbe46d982c2d39233006ab` |
| `media_prompts/video_5_prompts.jsonl` | 原创 `5` 类视频动势物理提示词（`seed=42`） | — | `5` 条 | CC0-1.0 | `8b67e81c9151f752e5786d33eab02ef7910a821512f35f4b79036d20957c2a81` |

---

## 8. 社区一键复现命令

任何研究者或社区贡献者均可直接通过 `scripts/eval_quant_quality.py` 与本地 `M2M-QSuite v2.1` 套件（默认读取 `M2M_QSUITE_DIR` 或 `~/.cache/model2metal/datasets/m2m_qsuite_v21`）完整复现全部 `v2.1` 评测结果：

```bash
export M2M_QSUITE_DIR="${M2M_QSUITE_DIR:-$HOME/.cache/model2metal/datasets/m2m_qsuite_v21}"

# 1. 校验全部 13 份冻结文件的 SHA-256 摘要与条目数
python3 scripts/eval_quant_quality.py verify-suite \
  --suite-dir "$M2M_QSUITE_DIR"

# 2. 并发执行 841 题 OpenAI 兼容接口推理（内置逐题 JSONL 断点续跑；访问 OpenRouter 自动锁 BF16/FP16/FP8）
python3 scripts/eval_quant_quality.py eval-suite \
  --suite-dir "$M2M_QSUITE_DIR" \
  --api-url http://127.0.0.1:8000/v1 \
  --model-id qwen4-35b-a3b \
  --concurrency 4 \
  --output-jsonl ./runs/cand_predictions.jsonl

# 3. 100% 确定性程序判分（LCB 隔离沙盒 + BFCL AST + MATH/GPQA + IFEval 严格校验）
python3 scripts/eval_quant_quality.py score-suite \
  --suite-dir "$M2M_QSUITE_DIR" \
  --predictions-jsonl ./runs/cand_predictions.jsonl \
  --out-json ./runs/cand_scores.json

# 4. 计算 16K 四域 KLD 与 Top-1 词元决策一致率（支持 GGUF / MLX 双后端）
python3 scripts/eval_quant_quality.py eval-kld \
  --backend gguf \
  --suite-dir "$M2M_QSUITE_DIR" \
  --llama-bin-dir ./llama-bin \
  --ref-model ./weights/ref-q8_0.gguf \
  --cand-model ./weights/cand-ud-iq2_xxs.gguf \
  --out-json ./runs/cand_kld.json

python3 scripts/eval_quant_quality.py eval-kld \
  --backend mlx \
  --suite-dir "$M2M_QSUITE_DIR" \
  --ref-model mlx-community/Qwen4-35B-A3B-oQ8h \
  --cand-model mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --out-json ./runs/cand_mlx_kld.json

# 5. 生图（10 题）/ 视频（5 题）对照 BF16 计算 SSIM + LPIPS
python3 scripts/eval_quant_quality.py eval-media-v21 \
  --suite-dir "$M2M_QSUITE_DIR" \
  --kind image \
  --ref-dir ./renders/bf16 \
  --cand-dir ./renders/mlx-4bit \
  --out-json ./runs/media_scores.json

# 6. 汇总候选分、参考分与四域 KLD，输出脱敏 v2.1 结果 JSON
python3 scripts/eval_quant_quality.py summarize-v21 \
  --slug qwen4-35b-a3b \
  --variant-id ud-iq2-xxs \
  --precision-tier 2bit \
  --quantization "GGUF UD-IQ2_XXS" \
  --eval-engine llama.cpp \
  --ref-kind local_q8 \
  --cand-scores-json ./runs/cand_scores.json \
  --ref-scores-json ./runs/ref_scores.json \
  --kld-json ./runs/cand_kld.json \
  --out-json ./runs/v21_results.json

# 7. 脱敏校验并原子写入 models/<cat>/<slug>/meta.yaml
python3 scripts/eval_quant_quality.py apply-results \
  --results-json ./runs/v21_results.json \
  --repo-root .

# 8. 全仓严格覆盖率、排行榜同步与仓库完整性门禁校验
python3 scripts/eval_quant_quality.py audit-coverage --repo-root . --strict
python3 scripts/build_leaderboard.py --check
python3 scripts/validate_repo.py
```

> **复现误差说明**：轨 B（`kld_4domain`、`top1_agreement_pct`）在同权重与同分词器下严格确定（零抽样方差）；轨 A（`recovery_pct`）采用 `temperature = 0.0` 与 `seed = 42`，不同 Metal GPU 家族或推理库版本的微小浮点平手差异均受控于标注的 95% Wilson 置信区间（`±1.2%–1.8%`）之内。
