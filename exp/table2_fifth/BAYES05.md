# Table 2 的第五路、Qwen2-0.5B 和纯 Bayes 复选

[重新调用 Flash 和实时搜索的 24 句复测](DDGS25.md)使用相同音频和 GT 历史，记录新旧候选与检索上下文的交叉打分。下文八组使用先前的检索存档。

[四套全量与裁剪对照](FULL05.md) · [开发集逐位置](bayes05-positions.csv) · [八组汇总](bayes05-summary.csv) · [长度对照](bayes05-crop.csv) · [权重对照](bayes05-sensitivity.csv)

## 24 句能告诉我们什么

在 24 句开发样本上，四轮检索分别使用普通和严格两种过滤。每种配置中五路候选都覆盖了 25 个位置，复选也都命中 25 个。**这 24 句参与了检索、大小写、权重和预算的调试。** 八组共享音频和初稿，部分补充检索也共享缓存。25 个位置重复八次不增加独立样本数。

| 条件 | 候选覆盖 | 最终命中 | 全文词错 / 643 | WER | 整句全对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 四路原系统 | 19 | 5 | 32 | 4.98% | — |
| 五路，普通检索 | 25 | 25 | 13 | 2.02% | 16 / 24 |
| 五路，严格过滤 | 25 | 25 | 14 | 2.18% | 15 / 24 |

两种过滤下，Flash 独自输出的全文词错分别为 10 和 11。命中所有关键词仍可能漏掉句中其他词。计分按数据集实际位置做最小编辑对齐，连续短语 `abbe conti` 整体计一次，采用语料中的拼写 `sharduris`。13 个词项在 LS-clean 的 12 句、LS-other 的 10 句和 SPGI-val 的 2 句中共出现 25 次。第 21 句同时出现两个词项。

`bayes05-positions.csv` 给出严格过滤第 4 轮的分段及竞争系统。固定其他段，逐路替换单段，找到能改变该位置命中状态且代价差最小的替换。READ 和加权 LM 的差都按错拼代价减正确代价计算。正数支持正确拼写，负数支持错拼。若没有这种替换则留空。多个系统提供相同片段时，所列来源是确定性排序返回的一个来源。

## 复选规则

1. 先做四路融合。只向 Flash 提供此前的历史和当前融合稿，系统提示词为“结合前文和世界知识纠正转写中的同音或近音错误，只输出修正后的当前句。”不提供目标清单、当前参考或四个候选。Flash 在每个条件下只产生一条交给复选的转写。
2. 开发集使用同章或同录音更早的至多 20 条已知转写，排除所有待评估 ID。Flash 分别提出拼写与出处线索，经筛选后用 [DDGS](https://github.com/deedy5/ddgs) 和 [Trafilatura](https://github.com/adbar/trafilatura) 查证。查询、书目和版次补查见[检索说明](LIVE24.md)。严格过滤排除与输入或初稿高度重合的句段。公开文献与评测材料仍可能出自同一部作品，所以测的是利用外部证据的能力。
3. 优先保留支持改词的材料，然后考虑文库、两个检索计划共同支持的书名和其他相关页面。允许用同章先前实际命中的至多三个公开书号，配合这次检索线索的至多四个四字母前缀，寻找另一句中的近似专名。只输出受限书号和词形前缀给书目客户端。未找到时沿用已有证据。
4. 同一段的五路使用同一个前文。清理标点后，对前文、候选及前序片段统一使用 Python `str.title()`。保留检索末尾，剩余预算取最近的历史。硬上限以英文词或汉字为单位，和 Qwen token 数不同。当前句内的共同前缀由各个更早分段中 READ 代价最小的片段组成。READ 相同就按文本排序。
5. 逐段取 `READ + 2.5 × NLL` 最小者。NLL 是基础模型对片段的逐 token 负对数似然之和。规范化后五路文本完全相同的段无需比较语言分，统一记 0。联合代价相同按 READ、原片段文字排序。本入口不使用门限、长度项、来源奖励、投票或分路修正。原来的可选 base 逻辑保留在原入口。

四轮合计各预算的命中次数为 64 时 184/200、96 时 192/200、128 时 196/200、160 时 200/200、192 时 192/200、256 时 192/200、不裁剪时 200/200。160 把平均前文从 350.08 降至 173.70 个 Qwen token。开发集效果对长度不单调。选定 160 和 2.5 后固定参数跑四套全量，未按全量成绩重选。

## 独立运行开发集流程

在仓库顶层使用同一环境。准备已有四路的 `$run`、仅含 ID 和四路转写的 `$hyp`、与待测 ID 互斥的 `$prior`、本地基础模型 `$qwen05` 和空的输出目录。只在允许向网关提交文本且只查询公开书目的数据上使用。密钥由服务器环境提供，联网客户端和打分进程均不需要模型密钥。

```bash
python -m pip install -r requirements-search.txt
python -m exp.postedit --input "$hyp/$ds.jsonl" --dataset "$ds" \
  --language en --web public --save-public-prior --save-chapter-sources \
  --edition-retry --distinct-excerpts --prior-transcripts "$prior/$ds.jsonl" \
  --context-window prev20 --out-dir "$fifth"
python -m exp.chapter_sources --candidates "$fifth/$ds.jsonl" --out "$requests"
python -m exp.tmp.audit_bayes05_library "$requests" "$books"
python -m exp.reflect_table2 --run-dir "$run" --dataset "$ds" --llm-dir "$fifth" segments
python -m exp.reflect_bayes05 --dataset "$ds" --input "$hyp/$ds.jsonl" \
  --run-dir "$run" --llm-dir "$fifth" --qwen-dir "$qwen05" \
  --prior-transcripts "$prior/$ds.jsonl" --chapter-cache "$books" --out "$result"
```

正式在线检索会因服务和时间而变化。本次保留了先前采集的实际工具结果。重放既有 24 句时，使用以下文件。

- [书号投影](../tmp/audit_bayes05_chapter.py) 从四轮已存请求构造同章补查清单。把去重后清单交给[书目客户端](../tmp/audit_bayes05_library.py)，缓存为 `chapter05/publications.jsonl`。
- [长度对照](../tmp/bayes05_score.sh) 使用参数 `rb05caps cap first distinct1 second distinct2 third distinct3 fourth distinct4`。调试过的其他上下文均由[对照实现](../tmp/audit_bayes05_variants.py)产生。
- [正式入口复核](../tmp/bayes05_confirm.sh) 以 `rb05final` 为参数，通过已保存的分段和第五路重算 NLL。八组共 696 个分段的五路 NLL 与对照脚本逐项一致。[位置评测](../tmp/audit_bayes05_report.py) 在冻结预测后读取参考。[本地回放](../tmp/audit_bayes05_demo.py) 使用严格过滤第四轮的 148 组实际查询和原音。生成的语音、句子、网页摘录和含数据的回放均不进入 Git。
