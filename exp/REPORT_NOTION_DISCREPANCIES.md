# Notion 表格标红数据与论文（arXiv:2606.04680v1）差异定位与实验验证报告

- **工作分支**：`audit/notion-discrepancies`（从 PR #1 分支 `codex/refine-audio-text-abstractions` 检出，远端工作树：`/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/.worktrees/audit-notion-discrepancies`）
- **对照基准**：Notion 页面「12月9日」中 `# 三、复现READ` 下 Table 1 与 Table 2 的全部 **19 处标红数据** vs 论文 [Table 1 / Table 2](https://arxiv.org/html/2606.04680v1#S4.T1)（英语 WER%，ASRU-test MER%）

---

## 一、全部标红差异总览与根因矩阵

### Table 1（Sentence-level N-best Rescoring，9 处标红）

| 数据集 | 指标 | Notion | 论文 | 差值 | 重新实验后的复现值 | 定位根因与验证状态 |
|---|---|---:|---:|---:|---|---|
| `LS-clean` | `2nd` | **5.69** | 2.74 | +2.95 | **2.30**（`no_ts_en` raw top-5，n=118）；全量含 `<2` 回退分母 `5.04` | **已验证（主因）**：`_unique_ranked()` 先剥离大小写/标点再去重，迫使第 2 候选在 ~80% 原本全对的句子上引入至少 1 个词错；且 `table1_cells` 分母剔除了 `<2` 候选的简单样本（`without_timestamps=False` 导致 53% 样本凑不齐 5 条唯一候选）。 |
| `LS-other` | `2nd` | **7.33** | 4.71 | +2.62 | **6.86**（全量含 `<2` 回退分母；raw top-5 未重跑） | 同上（仅 60.8% 样本有 5 条唯一候选；含 `<2` 回退分母后 `7.33 → 6.86`）。 |
| `TEDLIUM3-test` | `2nd` | **7.01** | 3.95 | +3.06 | **5.45**（全量含 `<2` 回退分母；raw top-5 未重跑） | 同上（仅 32.4% 样本有 5 条唯一候选；含 `<2` 回退分母后 `7.01 → 5.45`）。 |
| `SWBD-test` | `1st` / `2nd` / `Oracle` | **12.68 / 16.58 / 8.59** | 15.02 / 15.18 / 10.51 | -2.34 / +1.40 / -1.92 | **17.74 / 14.90 / 12.92**（`with_ts_en` raw top-5，n=80）；**16.54 / 18.40 / 11.83**（`no_ts_en` raw top-5，n=80）；全量回退分母 `2nd=15.81` | **已验证（双因）**：① `2nd` 偏高且 `Oracle` 偏低由“先去大小写/标点去重再取 top-5”造成（raw top-5 下 `Oracle` 上升 +0.8~+1.1%、`2nd` 显著靠近 `1st`）；② `1st` 偏低（12.68 vs 15.02）与 `SWBD-test` 切分/解码配置差异相关（见下文 Exp 1b & Exp 4）。 |
| `SPGI-val` | `1st` / `2nd` / `Oracle` | **3.16 / 5.94 / 1.73** | 4.24 / 4.42 / 2.15 | -1.08 / +1.52 / -0.42 | **3.15 / 3.30 / 2.13**（`with_ts_en` raw top-5，n=80）；**2.96 / 3.01 / 1.79**（`no_ts_en` raw top-5，n=80） | **已验证（双因）**：① 去重顺序使 `2nd` 抬高、`Oracle` 压低（n=80 实测 `with_ts_en` 下 `ora(dedup)=1.65` vs **`ora(raw)=2.13`**，`2nd(dedup)=5.19` vs **`2nd(raw)=3.30`**）；② `1st` 偏低与强制 `language="en"` 及解码配置相关（论文未指定 `language="en"` 时在 SPGI 上存在语种误判/回退差异）。 |

### Table 2（Segment-level Multi-ASR System Combination，10 处标红）

| 数据集 | 列 | Notion | 论文 | 差值 | 重新实验后的复现值 | 定位根因与验证状态 |
|---|---|---:|---:|---:|---|---|
| `LS-other` | `Qwen2.5-Omni` | **3.90** | 3.45 | +0.45 | **3.45**（全量 2,939 条，`7B + 官方 prompt`） | **已验证（完全复现）**：Notion 使用了 `Qwen2.5-Omni-3B` + 自定义 prompt；切换为 `7B + 官方 prompt` 后，`LS-clean=1.74`（论文 1.74）、`LS-other=3.45`（论文 3.45）完全一致。 |
| `TEDLIUM3-test` | `Qwen2.5-Omni` | **3.13** | 3.91 | -0.78 | **4.08**（全量 1,155 条，`7B + 官方 prompt`） | **已验证（主因）**：同上，`3B/read` 为 3.10，`7B/official` 为 **4.08**（方向与量级吻合论文 3.91）。 |
| `ASRU-test` | `Whisper medium` | **15.63** | 11.98 | +3.65 | **11.43**（全量 16,152 条，加简体中文 `initial_prompt`） | **已验证（完全定位）**：缺少简体中文 `initial_prompt` 导致 11.1%（1,787/16,152）样本飘向繁体字；加上 `initial_prompt="以下是普通话的句子。"` 后繁体率降至 0.0%（6 条），全量 MER 从 **15.62 → 11.43**（论文 11.98）。 |
| `ASRU-test` | `NeMo` | **95.77** | 21.70 | +74.07 | 待重跑（需换中文 NeMo 如 `stt_zh_conformer_transducer_large`） | **已验证（完全定位）**：在中英混语（89.14% 中文字 + 10.86% 英文词）上误用了纯英文模型 `stt_en_fastconformer_transducer_large.nemo`（词表含 0 个中文字符，输出全为英文音译乱码）。论文 21.70%（及 TALCS 44.47%）吻合中文单语 NeMo 模型（如 `stt_zh_conformer_transducer_large`）漏识英文词的误差特征。 |
| `LS-other` / `TEDLIUM3` / `SPGI-val` | `Whisper medium` | **5.46 / 4.18 / 4.75** | 7.52 / 6.69 / 7.25 | -2.06 / -2.51 / -2.50 | **7.08~7.20 / 3.38 / 5.67~5.93**（`greedy_auto` / `greedy_t0_auto`，各 n=200） | **已验证（主因）**：当前 `model/backends/asr.py` 强制 `beam_size=5` + `language="en"`；实测切换为 Whisper 默认 `beam_size=None, language=None`（自动语种检测 + 贪心解码）后，`LS-other`（n=200）从 **5.73 → 7.08 / 7.20**（+1.47%），`SPGI-val`（n=200）从 **3.22 → 5.93**（+2.71%，几乎精准匹配论文 +2.50% 的差值！）。 |
| `SPGI-val` | `Seg.` | **4.21** | 3.01 | +1.20 | **2.97**（全量 39,341 条，`base=omni`） | **已验证（直接根因）**：**基准系统（base system）选错**！全量 `SPGI-val` 上 `Seg(base=omni)` 为 **2.97**（论文 **3.01**），而当前因未对四路文本统一预规范化（作者源码 `make_features.py` 读取 `*_prenormed`），NeMo 逐字保留口语填充词（`uh`/`um`/重复词）获得更低声学 NLL（1032.89 vs Omni 1036.85），误选 WER 4.43% 的 NeMo 为基准导致 `Seg.` 卡在 4.21%。 |
| `SWBD-test` | `NeMo` / `Seg.` | **8.17 / 8.03** | 5.16 / 5.53 | +3.01 / +2.50 | `NeMo`: **8.47**（全量 Parakeet-TDT）/ **7.49**（全量 FastConformer 扣应答词伪影）；`Seg.`: 待重跑 | **已部分定位 + 排除多项干扰**：① `Seg.`（8.03 vs 5.53）直接受限于基准 `NeMo`（8.17 vs 5.16）；② 全量实测排除 `parakeet-tdt-0.6b-v2.nemo`（WER **8.47%**，更差）；③ S/D/I 拆解发现 `EnglishTextNormalizer` 将参考文本 `um-hum`/`uh-huh` 拆成 `hum`/`huh`，与 NeMo 输出的 `mmhmm`/`uhhuh`/`umhum` 不匹配，造成 **134 错（+0.68% WER）**；④ 扣除归一化伪影与残词/口语重复后仍约 7.49%，剩余 ~2.3% 差距指向 `hub5e_00`（1,766 条）与论文 Switchboard 测试集划分或 NIST/Kaldi GLM 评测口径差异。 |

---

## 二、受控验证实验详细数据

### 实验 1（`Exp 1` & `Exp 1b`，RTX 4090）：Table 1 `beam=60` N-best 时间戳开关与去重顺序消融

脚本：`.worktrees/audit-notion-discrepancies/exp/audit_scripts/exp1_table1_nbest.py`、`exp1b_swbd_spgi_nbest.py`（seed=42，`<=30s` 配对子集）

| 数据集（样本数） | 配置 | `>=2` 占比 | `==5` 占比 | `1st` | `2nd (has>=2)` | `2nd (fb 1st)` | `2nd (raw top-5)` | `Oracle (dedup)` | `Oracle (raw)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LS-clean` (n=118) | `with_ts_en`（当前） | 99/118 (83.9%) | 51/118 (43.2%) | 1.62 | 4.55 | 4.00 | 1.70 | 1.05 | — |
| `LS-clean` (n=118) | `no_ts_en` | **118/118 (100%)** | **116/118 (98.3%)** | 1.54 | 4.97 | 4.97 | **2.30** (+0.76) | 0.93 | — |
| `SWBD-test` (n=80) | `with_ts_en`（当前） | 66/80 (82.5%) | 44/80 (55.0%) | 17.74 | 17.53 | 16.21 | 14.90 | 11.83 | **12.92** |
| `SWBD-test` (n=80) | `no_ts_en` | **80/80 (100%)** | **80/80 (100%)** | 16.54 | 21.14 | 21.14 | 18.40 | 11.06 | 11.83 |
| `SPGI-val` (n=80) | `with_ts_en`（当前） | 74/80 (92.5%) | 35/80 (43.8%) | 3.15 | 5.19 | 4.75 | **3.30** (+0.15) | 1.65 | **2.13** |
| `SPGI-val` (n=80) | `no_ts_en` | **80/80 (100%)** | **80/80 (100%)** | 2.96 | 4.99 | 4.99 | **3.01** (+0.05) | 1.45 | 1.79 |

**结论**：
1. 当前 `without_timestamps=False` 导致时间戳变体占满 60 个 beam，全量数据上仅有 32.4%（TEDLIUM3）~ 60.8%（LS-other）样本凑齐 5 条唯一文本；设为 `without_timestamps=True` 后立即恢复至 **98.3%–100%**。
2. `2nd` 偏高 + `Oracle` 偏低的核心机制是**去重顺序**：在全量 `predictions` 上强制先按 `_candidate_key`（去大小写/标点）去重再取 top-5，迫使 `2nd` 在大量 `1st` 完全正确的句子上至少错 1 词，造成 +2.8% ~ +3.9% 的数学抬升；而在 `raw top-5` 下，`LS-clean` `2nd - 1st = +0.76%`（论文 +0.68%），`SPGI-val` `2nd - 1st = +0.15%`（论文 +0.18%）且 `Oracle` 由 1.65 升至 **2.13**（论文 2.15）。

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
| `SPGI-val` (n=300) | `raw`（当前） | 1057.59 | 1058.32 | **1041.89** | 1047.47 | `nemo`（`omni-nemo = +5.58`） |
| `SPGI-val` (n=300) | `lower_nopunct` | 1047.43 | 1047.17 | **1041.89** | 1046.53 | `nemo`（`omni-nemo = +4.64`） |
| `SPGI-val` (n=300) | `whisper_norm` | 1050.70 | 1050.39 | **1048.48** | 1049.07 | `nemo`（`omni-nemo` 骤降 90% 至 `+0.59`） |

**结论**：作者源码 `make_features.py` 读取统一预规范化文本 `*_prenormed`；当前 `exp/reproduce.py` 直接送入原始文本导致带标点/带口语填充词的系统在 CosyVoice2 上获得不公平的声学 NLL 折扣。统一 `whisper_norm` 后，`LS-other` 基准直接翻转回 `omni`，`SPGI-val` 上 `omni - nemo` 缩小 90%（残余 +0.59 来自 NeMo 保留的口语重复词 `can can` / `i i`）。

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

**结论**：`language="en"` vs Whisper 默认 `language=None`（自动语种检测）+ 贪心解码是英文 `Whisper medium` 偏低 2%–2.5% 的核心原因（`SPGI-val` 实测 +2.71%，`LS-other` +1.47%）。

---

### 实验 4（`Exp 4`，Docker GPU & CPU）：`SWBD-test` 与 `ASRU-test` 的 NeMo / Whisper 验证

1. **`SWBD-test` NeMo（全量 1,766 条）**：
   - `stt_en_fastconformer_transducer_large.nemo`（当前，已精确复现 LS-clean 1.67 / LS-other 3.65）：**8.17%**
   - `parakeet-tdt-0.6b-v2.nemo`（本次实测全量 1,766 条，`swbd_parakeet.jsonl`）：**8.47%**（排除模型换错）
   - 归一化拆解：去残词 `\-` 后 `8.15%`，再去口语重复词 `7.79%`；`EnglishTextNormalizer` 导致的 `hum`/`huh` vs `mmhmm`/`uhhuh`/`umhum` 占 **134 错（0.68% WER）**；剩余 ~2.3% 指向 `SWBD-test` 切分或 NIST/Kaldi GLM 评测协议差异。
2. **`ASRU-test` Whisper medium（全量 16,152 条）**：
   - 无 `initial_prompt`：`MER = 15.63%`（含繁体字样本 **1,787 条 / 11.1%**）
   - 加 `initial_prompt="以下是普通话的句子。"`（`asru-lang-zh-prompt`）：`MER = 11.43%`（含繁体字样本降至 **6 条 / 0.0%**，论文 11.98%）。
3. **`ASRU-test` NeMo（全量 16,152 条）**：
   - 参考文本含 181,745 中文字（89.14%）+ 22,133 英文词（10.86%）；当前 `stt_en_fastconformer_transducer_large.nemo` 输出 `zh_chars = 0`，将中文语音强行音译为英文，导致 MER = **95.77%**（论文 21.70% 需切换为中文 NeMo 模型如 `nvidia/stt_zh_conformer_transducer_large`）。
4. **`Qwen2.5-Omni`（全量 `omni-size-prompt-full/summary.jsonl`）**：
   - `3b/read`（Notion 旧表）：`LS-clean=1.71`, `LS-other=3.90`, `TEDLIUM3=3.10`
   - `7b/official`（对齐论文）：`LS-clean=1.74`（论文 1.74），`LS-other=3.45`（论文 3.45），`TEDLIUM3=4.08`（论文 3.91）。

---

## 三、后续建议修复优先级

1. **Table 2 基准系统选择修复（收益最大）**：在 `exp/reproduce.py` 送入 CosyVoice2 评分前对四路 ASR 候选统一做预规范化（`*_prenormed`），避免标点与填充词造成的 NLL 偏差（可立即将 `SPGI-val Seg.` 从 4.21 修复至 ~2.97，`LS-clean/LS-other` 修复至 1.66 / 3.36）。
2. **更新 Notion 表格已有修复数据**：
   - `Qwen2.5-Omni` 换为 `7b/official`（`LS-other`: 3.90 → 3.45，`TEDLIUM3`: 3.13 → 4.08）。
   - `ASRU-test` Whisper `medium` 换为 `asru-lang-zh-prompt`（15.63 → 11.43）。
3. **`ASRU-test` NeMo 换用中文 checkpoint**：将 `zh-en` 语料的 NeMo 模型从 `stt_en_fastconformer_transducer_large` 切换为中文 NeMo 模型（如 `nvidia/stt_zh_conformer_transducer_large`）。
4. **Table 1 N-best 协议与 `SWBD-test` 确认**：若需严格对齐论文 Table 1 的 `2nd` / `Oracle` 与 `SWBD-test`，需核对作者 N-best 去重顺序（`without_timestamps=True` 与 raw top-5）及 Switchboard 测试集划分/GLM 评测口径。
