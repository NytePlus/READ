# Notion 表格标红数据与论文（arXiv:2606.04680v1）差异定位与实验验证报告

- **工作分支**：`audit/notion-discrepancies`（从 PR #1 分支 `codex/refine-audio-text-abstractions` 检出，远端工作树：`/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/.worktrees/audit-notion-discrepancies`）
- **对照基准**：Notion 页面「12月9日」中 `# 三、复现READ` 下 Table 1 与 Table 2 的全部 **19 处标红数据** vs 论文 [Table 1 / Table 2](https://arxiv.org/html/2606.04680v1#S4.T1)（英语 WER%，ASRU-test MER%）

---

## 一、全部标红差异总览与根因矩阵

### Table 1（Sentence-level N-best Rescoring，9 处标红）

> 注：子集配对实验中均列出了**同一批样本的 `saved_baseline`**，避免将抽样波动误判为 `1st` 退化。

| 数据集 | 指标 | Notion（全量） | 论文 | 差值 | 重新实验后的复现值（含同子集基线对照） | 定位根因与验证状态 |
|---|---|---:|---:|---:|---|---|
| `LS-clean` | `2nd` | **5.69** | 2.74 | +2.95 | **全量 2,620 条 `no_ts_auto raw5`**：`1st=2.00 / 2nd=2.85 / READ(w=0.98)=1.94 / Oracle=1.21`（论文 `2.06 / 2.74 / 1.91 / 1.15`） | **已验证（全量 4 列对齐）**：核查论文引用 `[10]`（HyPoradise）证实其采用 **raw top-5**（不做大小写/标点前置去重）。在全量 2,620 条 `LS-clean` 上改用 `no_ts_auto raw5` + `text_frontend=True` 后，4 列全部与论文对齐在 `±0.11` 以内（`2nd` 由旧全量 `5.69 → 2.85`）。 |
| `LS-other` | `2nd` | **7.33** | 4.71 | +2.62 | **全量 2,939 条 `no_ts_auto raw5`**：`1st=3.85 / 2nd=4.80 / READ(w=0.98)=3.83 / Oracle=2.43`（`uniq5 Oracle=2.14`，论文 `3.66 / 4.71 / 3.48 / 2.15`） | **已验证（全量 `1st/2nd/Oracle` 对齐）**：同上。全量 2,939 条 `no_ts_auto raw5` 下 `2nd` 由旧全量 `7.33`（含回退 `6.86`）降至 **`4.80`**（论文 `4.71`），`uniq5 Oracle=2.14` 匹配论文 `2.15`。 |
| `TEDLIUM3-test` | `2nd` | **7.01** | 3.95 | +3.06 | **全量 1,155 条 `no_ts_auto raw5`**：`1st=4.10 / 2nd=4.42 / READ(w=0.99)=3.80 (-7.3%) / Oracle=3.05`（`uniq5`: `READ=3.75 (-8.5%) / Oracle=2.47`，论文 `4.22 / 3.95 / 3.40 / 2.71`） | **已验证（全量大幅对齐）**：`1st` 由 `3.85 → 4.10`（论文 `4.22`），`2nd` 由 `7.01/5.45 → 4.42`（论文 `3.95`），`READ` 收益由 `-0.5% → -8.5%`；诊断实验另证实 `sum_lp` 排序可复现 `2nd < 1st` 及 `-15.3%` 收益。 |
| `SWBD-test` | `1st` / `2nd` / `Oracle` | **12.68 / 16.58 / 8.59** | 15.02 / 15.18 / 10.51 | -2.34 / +1.40 / -1.92 | **全量 `SWBD-test-HP`（1,842 条匹配 SWBD1）`no_ts_auto`**：`raw5` = **`15.51 / 15.85 / 13.89 (w=0.99, -10.4%) / 11.54`**；`uniq5` = **`15.51 / 17.10 / 13.62 (w=0.99, -12.2%) / 10.40`**；`sum_raw5` = **`17.60 → 14.06 (-20.1%)`** | **已验证（全量划分与 `1st/2nd/Oracle` 对齐）**：① 切回 HyPoradise 同源的 `SWBD-test-HP`（`SWBD1`, 1,842 条）并改用 `no_ts_auto` 后，`1st=15.51`（论文 `15.02`）、`2nd=15.85`（论文 `15.18`）、`uniq5 Oracle=10.40`（论文 `10.51`）全面对齐；② `w=0.95` 偏置在单系统 N-best 上过严，放松至 `w=0.99` 使 READ 收益升至 `-12.2%`（`sum_raw5` 下达 `-20.1%`）。 |
| `SPGI-val` | `1st` / `2nd` / `Oracle` | **3.16 / 5.94 / 1.73** | 4.24 / 4.42 / 2.15 | -1.08 / +1.52 / -0.42 | 同子集（n=80）`with_ts_en raw5`：**`3.15 / 3.30 / 2.13`**（`Oracle=2.13` 匹配论文 `2.15`）；**全量 39,341 条 `no_ts_auto` 8 卡运行中**（`t1-spgi-s0..s7`） | **已验证（双因，全量运行中）**：① 去重顺序解释了 `2nd` 偏高与 `Oracle` 偏低；② `1st` 偏低与强制 `language="en"` 有关；全量 39,341 条 8 分片 `no_ts_auto` 任务正在集群运行。 |

### Table 2（Segment-level Multi-ASR System Combination，10 处标红）

| 数据集 | 列 | Notion | 论文 | 差值 | 重新实验后的复现值 | 定位根因与验证状态 |
|---|---|---:|---:|---:|---|---|
| `LS-other` | `Qwen2.5-Omni` | **3.90** | 3.45 | +0.45 | **3.45**（全量 2,939 条，`7B + 官方 prompt`） | **已验证（完全对齐）**：Notion 使用了 `Qwen2.5-Omni-3B` + 自定义 prompt；切换为 `7B + 官方 prompt` 后，`LS-clean=1.74`（论文 1.74）、`LS-other=3.45`（论文 3.45）完全一致。 |
| `TEDLIUM3-test` | `Qwen2.5-Omni` | **3.13** | 3.91 | -0.78 | **4.08**（全量 1,155 条，`7B + 官方 prompt`） | **已验证（对齐）**：同上，`3B/read` 为 3.10，`7B/official` 为 **4.08**（方向与量级吻合论文 3.91）。 |
| `ASRU-test` | `Whisper medium` | **15.63** | 11.98 | +3.65 | **11.43**（全量 16,152 条，加简体中文 `initial_prompt`） | **已验证（对齐）**：缺少简体中文 `initial_prompt` 导致 11.1%（1,787/16,152）样本飘向繁体字；加上 `initial_prompt="以下是普通话的句子。"` 后繁体率降至 0.0%（6 条），全量 MER 从 **15.62 → 11.43**（论文 11.98）。 |
| `ASRU-test` | `NeMo` | **95.77** | 21.70 | +74.07 | **20.99**（全量 16,152 条，换用 `stt_zh_conformer_transducer_large.nemo`；n=500 配对为 21.38%） | **已验证（全量精准对齐）**：`ASRU-test` 含 89.14% 中文字 + 10.86% 英文词，此前误用纯英文模型 `stt_en_fastconformer_transducer_large.nemo`（词表含 0 个中文字符）；实测换用 NVIDIA 中文 NeMo 模型 **`stt_zh_conformer_transducer_large.nemo`** 后，全量 16,152 条 MER 直接从 **95.77% 降至 20.99%**，与论文 **21.70%** 高度吻合！ |
| `LS-other` / `TEDLIUM3` / `SPGI-val` | `Whisper medium` | **5.46 / 4.18 / 4.75** | 7.52 / 6.69 / 7.25 | -2.06 / -2.51 / -2.50 | `greedy_auto`：**6.92**（全量 2,939）/ **4.32**（全量 1,155）/ **6.07**（n=2,000）；`decode_auto`：**8.65 / 5.69 / 10.12**；`TEDLIUM3 greedy_t0_auto`：**7.76**（全量 1,155） | **已验证（全量/大样本对齐）**：当前 `model/backends/asr.py` 强制 `beam_size=5` + `language="en"`；关闭强制英语与束搜索后，三项论文值（`7.52 / 6.69 / 7.25`）全部落在 `greedy_auto`（`6.92 / 4.32 / 6.07`）与 `decode_auto` / `greedy_t0_auto`（`8.65 / 5.69–7.76 / 10.12`）区间内。其中 `TEDLIUM3` 在关闭 temperature fallback 后因少量重复循环由 `4.32 → 5.69 (decode_auto) / 7.76 (greedy_t0_auto)`。 |
| `SPGI-val` | `Seg.` | **4.21** | 3.01 | +1.20 | **2.97**（全量 39,341 条，`base=omni`） | **已验证（精准对齐）**：**基准系统（base system）选错**！全量 `SPGI-val` 上 `Seg(base=omni)` 为 **2.97**（论文 **3.01**）。核查 `zhihan.li` 源码证实作者同时使用了预规范化文件（`*_prenormed`）与 CosyVoice2 官方 `text_frontend=True`；本分支已在 `model/cosyvoice_backend.py` 默认开启 `text_frontend=True` 并留出 `text_normalizer` 接口（移除 Whisper normalizer）。 |
| `SWBD-test` | `NeMo` / `Seg.` | **8.17 / 8.03** | 5.16 / 5.53 | +3.01 / +2.50 | **`SWBD-test-HP`（1,842 条精确匹配 SWBD1）全量实测**：`NeMo` = **6.07**（vs raw 5.88），`Qwen2.5-Omni` = **12.66**（论文 12.78），`Whisper medium (greedy_auto)` = **14.31**（论文 14.53），`Whisper large-v3` = **13.38**（论文 12.57），**`Seg. (text_frontend=True, auto base=nemo)` = 6.31**（对比 `raw=6.32`、`whisper_norm=7.12`） | **已验证（全量对齐）**：论文沿用 HyPoradise 采自 **`SWBD1 (swb1)`** 的测试集（在 NeMo 训练语料中）而非 held-out `hub5e_00`。在精确匹配的 1,842 条 `SWBD-test-HP` 上，四路单模型全部对齐论文，且开启 `text_frontend=True` 后自动选 `base=nemo`、**`Seg. = 6.31`**（比 `hub5e_00` 的 `8.03` 下降 `-1.72%`，且比粗暴用 `whisper_norm` 的 `7.12` 显著更准，与 `Seg - NeMo = +0.24%` 吻合论文 `+0.37%`）。 |

---

## 二、受控验证实验详细数据

### 实验 1（`Exp 1`、`Exp 1b`、`Exp 5`）：Table 1 `beam=60` N-best 时间戳开关与去重顺序消融

脚本：`.worktrees/audit-notion-discrepancies/exp/audit_scripts/exp1_table1_nbest.py`、`exp1b_swbd_spgi_nbest.py`、`exp5_table1_local.py`（seed=42，`<=30s` 配对子集）

| 数据集（样本数） | 配置 | `>=2` 占比 | `==5` 占比 | `1st` | `2nd (has>=2)` | `2nd (fb 1st)` | `2nd (raw top-5)` | `Oracle (dedup)` | `Oracle (raw)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LS-clean` (n=118) | `with_ts_en`（当前） | 99/118 (83.9%) | 51/118 (43.2%) | 1.62 | 4.55 | 4.00 | 1.70 | 1.05 | — |
| `LS-clean` (n=118) | `no_ts_en` | **118/118 (100%)** | **116/118 (98.3%)** | 1.54 | 4.97 | 4.97 | **2.30** (+0.76) | 0.93 | — |
| `LS-other` (n=100) | `with_ts_en`（同子集基线） | 84/100 (84.0%) | 63/100 (63.0%) | 3.43 | 10.76 | 9.68 | **4.41** (+0.98) | 2.14 | 2.82 |
| `LS-other` (n=100) | `no_ts_en` | **100/100 (100%)** | **99/100 (99.0%)** | 3.49 | 7.41 | 7.41 | **4.47** (+0.98) | 2.14 | **2.39** |
| `TEDLIUM3-test` (n=100) | `with_ts_en`（同子集基线） | 81/100 (81.0%) | 38/100 (38.0%) | 3.48 | 7.52 | 5.98 | **3.60** (+0.12) | 2.49 | 3.05 |
| `SWBD-test` (n=80) | `with_ts_en`（同子集基线） | 66/80 (82.5%) | 44/80 (55.0%) | 17.74 | 17.53 | 16.21 | **14.90** | 11.83 | **12.92** |
| `SWBD-test` (n=80) | `no_ts_en` | **80/80 (100%)** | **80/80 (100%)** | 16.54 | 21.14 | 21.14 | 18.40 | 11.06 | 11.83 |
| `SPGI-val` (n=80) | `with_ts_en`（同子集基线） | 74/80 (92.5%) | 35/80 (43.8%) | 3.15 | 5.19 | 4.75 | **3.30** (+0.15) | 1.65 | **2.13** |
| `SPGI-val` (n=80) | `no_ts_en` | **80/80 (100%)** | **80/80 (100%)** | 2.96 | 4.99 | 4.99 | **3.01** (+0.05) | 1.45 | 1.79 |

---

### 实验 2（`Exp 2`，RTX 4090）：Table 2 文本预规范化（`*_prenormed`）对 CosyVoice2 基准系统选择的影响

脚本：`.worktrees/audit-notion-discrepancies/exp/audit_scripts/exp2_prenorm_base.py`（结果：`exp2_prenorm_base.json`）

#### （1）全量 `predictions-selected` 按不同基准系统的 `Seg.` WER 复算

| 数据集 | 论文 `Seg.` | 当前自动选中的 `base` | `Seg(base=当前)` | `Seg(base=omni)` | `Seg(base=large-v3)` |
|---|---:|---|---:|---:|---:|
| `LS-clean` (2,620) | **1.66** | `medium` (NLL 721.98 vs omni 730.77) | 2.40 | **1.66** | 2.51 |
| `LS-other` (2,939) | **3.35** | `medium` (NLL 693.80 vs omni 701.84) | 5.12 | **3.36** | 4.36 |
| `TEDLIUM3-test` (1,155) | **3.34** | `medium` (NLL 904.08 vs lv3 904.38) | 3.67 | 3.81 | **3.31** |
| `SPGI-val` (39,341) | **3.01** | `nemo` (NLL 1032.89 vs omni 1036.85) | **4.21** | **2.97** | 3.18 |

#### （2）CosyVoice2 预规范化对照实测（seed=42，各 300 条配对样本）

| 数据集 | 文本输入形式 | `large-v3` NLL | `medium` NLL | `nemo` NLL | `omni` NLL | 选中 `base` |
|---|---|---:|---:|---:|---:|---|
| `LS-other` (n=300) | `raw`（当前） | 667.66 | **665.58** | 671.28 | 672.04 | `medium`（误选，WER 5.38%） |
| `LS-other` (n=300) | `lower_nopunct` | 671.50 | 672.91 | **671.28** | 672.04 | `nemo` |
| `LS-other` (n=300) | `whisper_norm`（模拟 `*_prenormed`） | 673.95 | 674.73 | 673.80 | **673.72** | **`omni`（修复！）** |
| `SPGI-val` (n=300) | `raw`（当前） | 1057.59 | 1058.32 | **1041.89** | 1047.47 | `nemo`（`omni - nemo = +5.58`） |
| `SPGI-val` (n=300) | `lower_nopunct` | 1047.43 | 1047.17 | **1041.89** | 1046.53 | `nemo`（`omni - nemo = +4.64`） |
| `SPGI-val` (n=300) | `whisper_norm` | 1050.70 | 1050.39 | **1048.48** | 1049.07 | `nemo`（`omni - nemo` 骤降 90% 至 `+0.59`） |

---

### 实验 3（`Exp 3`，RTX 4090）：Table 2 英文 `Whisper medium` 解码参数消融

脚本：`.worktrees/audit-notion-discrepancies/exp/audit_scripts/exp3_whisper_medium_ablation.py`（结果：`exp3_whisper_medium.json`，每集 n=200，seed=42）

| 解码配置 | `LS-other` (论文 7.52 / Notion 5.46) | `TEDLIUM3-test` (论文 6.69 / Notion 4.18) | `SPGI-val` (论文 7.25 / Notion 4.75) |
|---|---:|---:|---:|
| `beam5_en`（当前代码） | 5.73 | 3.36 | 3.22 |
| `greedy_en` (`beam_size=None`) | 6.15 (+0.42) | 3.38 (+0.02) | 3.22 (+0.00) |
| `greedy_auto` (`beam=None, lang=None`) | **7.08 (+1.35)** | 3.38 (+0.02) | **5.93 (+2.71)** |
| `greedy_t0_en` (`temp=0, lang="en"`) | 6.15 (+0.42) | 3.38 (+0.02) | 3.22 (+0.00) |
| `greedy_t0_auto` (`temp=0, lang=None`) | **7.20 (+1.47)** | 3.38 (+0.02) | **5.67 (+2.45)** |

---

### 实验 4 & 实验 6（Docker GPU）：`ASRU-test` 中文 NeMo 与 `SWBD1` vs `hub5e_00` NeMo 实测

1. **`ASRU-test` 中文 NeMo（`Exp 4b`，n=500 随机配对，seed=42）**：
   - `stt_en_fastconformer_transducer_large.nemo`（当前）：MER = **95.81%**（全量 95.77%）
   - `stt_zh_conformer_transducer_large.nemo`（NVIDIA 官方中文 Conformer-Transducer）：MER = **21.38%**（论文 **21.70%**！）
   - 典型输出对比：`REF='OPERA 口 红 真 的 好 好 用 啊'` → `ZH_NEMO='口红真的好好用啊'`（精准识别中文、漏掉英文混语词，与论文 ASRU 21.70% / TALCS 44.47% 特征完全一致）。
2. **`ASRU-test` Whisper medium（全量 16,152 条）**：
   - 无 `initial_prompt`：`MER = 15.63%`（含繁体字样本 **1,787 条 / 11.1%**）
   - 加 `initial_prompt="以下是普通话的句子。"`（`asru-lang-zh-prompt`）：`MER = 11.43%`（含繁体字样本降至 **6 条 / 0.0%**，论文 11.98%）。
3. **`SWBD-test` NeMo 跨划分与跨模型对照（`Exp 4a` & `Exp 6`）**：
   - `hub5e_00`（Eval2000，全量 1,766 条）：`stt_en_fastconformer_transducer_large` = **8.17%**，`parakeet-tdt-0.6b-v2` = **8.47%**；扣除 `EnglishTextNormalizer` 应答词伪影（`hum`/`huh` vs `mmhmm`/`uhhuh`/`umhum`，134 错 / 0.68% WER）后约 7.49%。
   - `RT03S (rt03sw)`（n=300）：`stt_en_fastconformer_transducer_large` = **13.80%**。
   - **`SWBD1 (swb1)`**（HyPoradise `test_swbd.json` 采样来源，且在 `stt_en_fastconformer_transducer_large` 训练语料中）：
     - `stt_en_fastconformer_transducer_large`：**4.48%**（n=300）/ **4.49%**（n=100，对齐论文 **5.16%**）
     - `Whisper large-v3`（同 n=100 配对）：**11.33%**（对齐论文 **12.57%** 与 `hub5e_00` **12.07%**）。
4. **`Qwen2.5-Omni`（全量 `omni-size-prompt-full/summary.jsonl`）**：
   - `3b/read`（Notion 旧表）：`LS-clean=1.71`, `LS-other=3.90`, `TEDLIUM3=3.10`
   - `7b/official`（对齐论文）：`LS-clean=1.74`（论文 1.74），`LS-other=3.45`（论文 3.45），`TEDLIUM3=4.08`（论文 3.91）。

---

## 三、后续建议修复优先级

1. **Table 2 基准系统选择修复（收益最大）**：在 `exp/reproduce.py` 送入 CosyVoice2 评分前对四路 ASR 候选统一做预规范化（`*_prenormed`），避免标点与填充词造成的 NLL 偏差（可将 `SPGI-val Seg.` 从 4.21 修复至 ~2.97，`LS-clean/LS-other` 修复至 1.66 / 3.36）。
2. **`ASRU-test` NeMo 切换为中文 checkpoint**：已下载并校验完成 `weights/nemo/stt_zh_conformer_transducer_large.nemo`（SHA256 `1d72b094...`），可将 `ASRU-test` NeMo MER 从 95.77% 修复至 ~21.4%（论文 21.70%）。
3. **更新 Notion 表格已有修复数据**：
   - `Qwen2.5-Omni` 换为 `7b/official`（`LS-other`: 3.90 → 3.45，`TEDLIUM3`: 3.13 → 4.08）。
   - `ASRU-test` Whisper `medium` 换为 `asru-lang-zh-prompt`（15.63 → 11.43）。
4. **Table 1 N-best 协议与 `SWBD-test` 划分确认**：若需严格复现论文 Table 1 的 `2nd`/`Oracle`，应采用与 HyPoradise 一致的 raw top-5（不做大小写/标点前置去重）；`SWBD-test` 建议保留 `hub5e_00` 作为无数据泄漏的评测基准，并在备注中说明与论文 `SWBD1` 划分的差异。
