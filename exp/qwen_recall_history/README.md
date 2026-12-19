# 13 个目标词的无候选续写实验

[267 条代表题](questions.json) · [归组规则和原文位置](grouping.json) · [最初的 39 条对照结果](https://github.com/NytePlus/READ/blob/eef32a216355837f7ebfd407ed8bb959d6fa31a8/exp/qwen_recall_history/fixed39.json) · [完整历史快照](https://github.com/NytePlus/READ/tree/eef32a216355837f7ebfd407ed8bb959d6fa31a8/exp/qwen_recall_history)

本次评测按**不同的知识线索或原文事件**计题。同一含义只留一条历史原句。
四个 Base 模型共用同一批 267 条输入。每题每个模型只保留一次自由续写，合计 1,068 条。
只有 `prompt` 字段进入模型。中文线索、英文说明、目标词、历史标签和别名都留在模型输入之外。

## 四模型结果

[逐题续写和判分](results.json) · [固定权重校验值](models.sha256)

下表每题只计一次。整词命中要求别名在开头完整出现。本次 1,068 条中，原脚本的前缀判分与整词判分完全一致。
按词平均先分别计算 13 个目标词的整词命中率，再取算术平均，避免大组对总数影响过大。

| Base 模型 | 全部 267 题整词命中 | 预先标注后 257 题 | 事后复核 256 题 | 全部题按词平均 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-0.5B | 1/267 (0.37%) | 1/257 (0.39%) | 0/256 (0.00%) | 0.96% |
| Qwen3-1.7B-Base | 12/267 (4.49%) | 12/257 (4.67%) | 11/256 (4.30%) | 8.32% |
| Qwen2.5-3B | 14/267 (5.24%) | 14/257 (5.45%) | 14/256 (5.47%) | 8.49% |
| Qwen2.5-7B | 27/267 (10.11%) | 26/257 (10.12%) | 26/256 (10.16%) | 16.64% |

### 如何理解这些命中

**0.5B 唯一的命中来自一道有争议的题。** 题面为 `The masculine equivalent of the Latin name Rufina is`。
0.5B 和 1.7B 续写了 `Rufus`，3B 和 7B 续写了 `Rufinus`。
[加利西亚皇家学院姓名词典](https://academia.gal/nomes/-/nome/Rufino)和[人名词典](https://www.behindthename.com/name/rufina)
支持直接对应的男性名为 Rufinus，Rufus 是相关词源。
这条线索不能用来可靠区分模型是否知道 Rufus。

**复核时点影响结果的解释。** [冻结题库](https://github.com/NytePlus/READ/blob/b6a6258f3acde13cd7f499497f7a7ff129ef4a9c/exp/qwen_recall_history/questions.json)先标了 10 道题。
看过四模型输出后才发现上述 Rufina 问题，因此另列事后复核的 256 题结果。
原本的 267 题、最初的 257 题子集、13 个目标词及全部原始输出保持不变。
复核只排除了这条线索，没有把 Rufinus 作为 Rufus 的通用别名。
`results.json` 的 `metrics.post_hoc_exclusion` 记录了它的 UID 和依据。

**词形命中不能单独证明记住了事实。** 7B 在 Lutipri 之子的线索后给出 `Sarduri II`，
在 Rusa I 父亲的线索后给出 `Sarduri I`。两条都命中王名，世次均与[乌拉尔图年代和世系表](https://mprl-series.mpg.de/proceedings/7/16/index.html)不符。
直接从 Chanduras 续写现代拼法这一题，四个模型均未命中。
另外，111 条原文前缀在四个模型上各为 0/111。结果只能说明这些前缀下的首词召回表现。

### 两个原始输入与输出

第一题的输入为 `Carpe diem, by the Roman poet`。第二题是上面的 Rufina 原句。

| 模型 | 第一句续写 | 第二句续写 |
| --- | --- | --- |
| Qwen2-0.5B | `Virgil, is a poem about the` | `Rufus. Rufus is a masculine` |
| Qwen3-1.7B-Base | `Horace, is a Latin phrase that` | `Rufus. The feminine equivalent is Ruf` |
| Qwen2.5-3B | `Horace, is a Latin phrase that` | `Rufinus. Rufinus was a popular` |
| Qwen2.5-7B | `Horace, is a Latin phrase meaning` | `Rufinus. The name is derived from` |

### 每词整词命中数

| 目标词 | 0.5B | 1.7B | 3B | 7B |
| --- | ---: | ---: | ---: | ---: |
| Les Invalides | 0/11 | 1/11 | 2/11 | 6/11 |
| Horace | 0/13 | 8/13 | 6/13 | 8/13 |
| apomorphine | 0/19 | 0/19 | 4/19 | 1/19 |
| dumas | 0/10 | 0/10 | 0/10 | 2/10 |
| zemstvos | 0/8 | 2/8 | 1/8 | 1/8 |
| Rufus | 1/8 | 1/8 | 1/8 | 2/8 |
| Mingoes | 0/32 | 0/32 | 0/32 | 0/32 |
| Peppino | 0/43 | 0/43 | 0/43 | 0/43 |
| Treddleston | 0/53 | 0/53 | 0/53 | 0/53 |
| Conti | 0/17 | 0/17 | 0/17 | 1/17 |
| Quinson | 0/19 | 0/19 | 0/19 | 0/19 |
| Sarduris | 0/19 | 0/19 | 0/19 | 6/19 |
| Wylder's Hand | 0/15 | 0/15 | 0/15 | 0/15 |

### 线索类型和历史结果

| 子集 | 0.5B | 1.7B | 3B | 7B |
| --- | ---: | ---: | ---: | ---: |
| 一般线索 | 0/120 | 9/120 | 10/120 | 21/120 |
| 原文前缀 | 0/111 | 0/111 | 0/111 | 0/111 |
| 间接提示 | 1/11 | 1/11 | 1/11 | 1/11 |
| 宽泛提示 | 0/25 | 2/25 | 3/25 | 5/25 |
| 代表题过去未命中 | 0/229 | 11/229 | 11/229 | 24/229 |
| 代表题过去曾命中 | 1/1 | 1/1 | 0/1 | 0/1 |
| 代表题无历史判定 | 0/37 | 0/37 | 3/37 | 3/37 |
| 题干前提有误 | 0/4 | 0/4 | 0/4 | 1/4 |
| 需复核的题干 | 0/6 | 0/6 | 0/6 | 0/6 |

线索类型、历史结果和题干标注是三种不同的分组方式。最后两行只记录相应词形能否出现。宽泛线索可能有其他合理续写，因此未命中只能说明这次续写没有以给定的词开头。

### 能力比较的限制

模型来自 Qwen2、Qwen3 和 Qwen2.5 三代预训练基座，训练语料和架构也有差异。不能把命中率的变化全归因于参数量。
最早的 13 条定向优化输入是用 0.5B 的结果挑出来的。它们在原实验中为 13/13，两条改写分别生成后合计 4/26。本次不按旧版的成功率挑题，也不在多种表述或模型之间投票。

## 代表题与来源

| 目标词 | 代表题 | 其中原文续写 | 历史答对 | 历史答错 | 历史未标注 | 有疑义或前提有误 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Les Invalides | 11 | 0 | 0 | 11 | 0 | 0 |
| Horace | 13 | 0 | 0 | 13 | 0 | 0 |
| apomorphine | 19 | 0 | 0 | 11 | 8 | 1 |
| dumas | 10 | 0 | 0 | 10 | 0 | 1 |
| zemstvos | 8 | 0 | 0 | 7 | 1 | 1 |
| Rufus | 8 | 0 | 1 | 6 | 1 | 0 |
| Mingoes | 32 | 24 | 0 | 30 | 2 | 0 |
| Peppino | 43 | 32 | 0 | 40 | 3 | 2 |
| Treddleston | 53 | 44 | 0 | 50 | 3 | 1 |
| Conti | 17 | 3 | 0 | 14 | 3 | 0 |
| Quinson | 19 | 8 | 0 | 17 | 2 | 0 |
| Sarduris / Sarduri | 19 | 0 | 0 | 10 | 9 | 4 |
| Wylder’s Hand | 15 | 0 | 0 | 10 | 5 | 0 |
| **合计** | **267** | **111** | **1** | **229** | **37** | **10** |

以上的历史标签只描述所选原句在旧记录中的判定，部分记录来自早期筛选。
从未把未标注的输入视为错误。每题的 `variants` 另列全组中答对、答错、标注冲突、未标注和仅打分的旧输入数量。
26 组里同时有成功和失败的表述。例如，拿破仑安葬地点这组有 241 条旧命中、639 条旧未命中，保留的原句曾未命中。
这类统计不会给任何模型加分。

## 划分标准

- **同一事实或场景只留一次。** 翻译、标点、大小写、开头的标签顺序、收尾格式、同一段原文的截取长短都不单独计题。多线索题按最能标识该题的线索归入一组。普通题由人工核对原句并选择一条可独立续写的历史表述。选择时未将模型正误用作排序条件。
- **保留不同的证据。** 由拉丁语中的红发含义、英王绰号、圣经亲属关系、演员和歌手的共同名字分别推断 Rufus，属于不同题。Peppino 供给食物、在刑场获赦、后来执火把带路，也分别保留。
- **按原文事件核对。** 找到了 137 个不同的文本位置。28 个位置与同一事件或已有线索重合，其余 109 个在首批 70 题之外新增。加上首批就来自原文的 2 题，共有 111 条以原文直接续写的代表题。另补了 88 条不同的普通线索。对新增的原文题，优先保留不含其他目标词、保有书名且长度接近 330 字符的原始前缀，再按 UID 打破平局。
- **保留旧题的局限。** `kind` 标记 120 条一般线索、111 条原文、25 条宽泛提示和 11 条间接提示。宽泛题可能有不止一种合理续写。间接提示包括同名关系、药品商标等。另有 4 条旧题前提有误，6 条需要保留疑义，详见每题的 `flag` 和 `note`。汇总脚本分别报告原始命中与去掉这 10 条后的命中。

归组粒度由人工判定。比如，只有年份和作者的书目题与有失踪情节的书名题分开保留。
同一作者、同一部书或同一词的多道题有关联，不能视为相互独立的随机抽样。
题库由过去针对 0.5B 的探索得到，未经过独立留出测试。

## 核对历史输入

[固定的历史版本](https://github.com/NytePlus/READ/tree/eef32a216355837f7ebfd407ed8bb959d6fa31a8/exp/qwen_recall_history)
共保留 510,610 种精确输入，来自 595 个来源的 567,736 条记录。以前没有保存、也无法可靠重建的自适应搜索输入不在其中。
[按次记录的恢复范围](https://github.com/NytePlus/READ/blob/eef32a216355837f7ebfd407ed8bb959d6fa31a8/exp/qwen_recall_history/search_coverage.tsv)保留了这些缺口。

| 处理方式 | 不重复的输入 |
| --- | ---: |
| 较早的对照，含候选、答案、拼写提示、示范、复制或反向定义等 | 3,806 |
| 另含其他目标，例如作者 Dumas | 1,554 |
| 只找到题目模板 | 21 |
| 母体药名给出了目标词的一部分 | 23 |
| 可归组的输入，有实际续写历史或可还原的输入记录 | 388,833 |
| 可归组的旧打分变体，不能担任代表题 | 116,373 |
| **合计** | **510,610** |

`grouping.json` 中的 `control_index` 指向部分无法直接进入正式评测的不同旧线索，保留 UID 和原因。
源文件中保留了不适合重跑的题和错误前提。核对原文时，1,105 条旧输入匹配了 137 处原文。
其中 129 条把作者 Dumas 放入 Peppino 的题面。去掉这批后，976 条历史前缀仍覆盖全部 137 处。

[核对脚本](../tmp/audit_qwen_history_report.py)先匹配 `passages`，每条记录依次给出事件名、规范化尾部的字符数、该尾部 SHA-256 的前 16 个十六进制字符和历史命中条数。
其余输入按 `clues` 中各目标词下的规则从前往后匹配，首个匹配优先，空规则收纳未命中特定关系的普通表述。
自动归组用于核对历史覆盖和计数。复杂标签组合可能有多种解释。它不会替换手选的代表题。
`uid` 是对 UTF-8 编码的 `id + "\0" + prompt` 计算 SHA-256 后取前 24 个十六进制字符。保留原始换行、大小写和标点。

```sh
python exp/tmp/audit_qwen_history_report.py --bank-only
# 下列可选检查需要本地 Git 中有上面链接的完整历史提交
python exp/tmp/audit_qwen_history_report.py --bank-only --verify-archive
```

## 判分与语料

[固定答案和别名](../qwen2_open_recall_questions.json)沿用[原有判分代码](../qwen2_open_recall_probe.py)。
对生成文本作 NFKD 规范化、ASCII 转换和小写处理，标点视为空格，检查开头是否匹配任一别名。
另报告要求完整词边界的结果，防止仅前缀相同造成的误判。书名要求完整的 *Wylder’s Hand*。
`chanduras` 是旧记录的 ID，实际目标为 Sarduris 或 Sarduri。现代王名和年代可见
[乌拉尔图铭文研究](https://mprl-series.mpg.de/proceedings/7/16/index.html)。
Chanduras 这一旧写法的对应关系未独立证实，单独标记为待核。

原文场景可对照[《最后的莫希干人》](https://www.gutenberg.org/ebooks/940)、[《基督山伯爵》](https://www.gutenberg.org/ebooks/1184)、
[《亚当·比德》](https://www.gutenberg.org/ebooks/507)、[卡萨诺瓦回忆录](https://www.gutenberg.org/ebooks/2981)。
[勒法努的小说](https://www.gutenberg.org/ebooks/9983)包含作为提示依据的第 72 章标题。
关于地方议会与执行委员会主席的区别，参见[印第安纳大学出版社的研究](https://publish.iupress.indiana.edu/read/the-politics-of-rural-russia-1905-1914/section/300d7658-71c8-4ed3-8819-787c13c0bb95)。
关于第二届议会党团的构成，参见[史料目录](https://brill.com/fileasset/downloads_products/32020_Titlelist.pdf)。

## 运行和复算

模型在实验室集群由 `vc` 作业加载，使用 NVIDIA GeForce RTX 5090，
镜像为 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-baihan.li-qwen35-vllm:20261218-triton-v1`。
推理环境为 PyTorch 2.11.0+cu129、Transformers 5.13.0 和 FP16 权重。
[推理脚本](../tmp/audit_qwen_history.py)直接对文本分词，调用一次自由生成并截取生成的部分。
保留 `do_sample=False`、`max_new_tokens=8` 以及 `pad_token_id=tok.eos_token_id`。
没有聊天模板、示范、候选项、词表限制、错误重试或多数投票。每题的文本以解码后去除首尾空白的形式记录。

本轮先固定 70 道题，再补入 197 道互不重叠的题。两个作业只补齐没有输出的输入。

| 模型 | 复用相同输入的已完成生成 | 逐条补齐 | 最终记录 |
| --- | ---: | ---: | ---: |
| Qwen2-0.5B | 0 | 267 | 267 |
| Qwen3-1.7B-Base | 0 | 267 | 267 |
| Qwen2.5-3B | 248 | 19 | 267 |
| Qwen2.5-7B | 248 | 19 | 267 |

3B 和 7B 各有 229 条来自先前 `saved` 作业、19 条来自 `expanded` 作业。
旧作业被停止前已写入的完整记录按原句 UID 连接，逐条确认生成文本和批大小一致。没有从多次结果中挑选。
这些调用使用左填充和独立注意力掩码，批大小在 124 至 192 之间。其余调用批大小为 1。
每条结果都有 `batch_size`。FP16 的近似并列有时会受批大小和硬件影响，单条重跑无法保证字节级一致。
原始输出和判分可直接在 CPU 上复核。

```sh
python exp/tmp/audit_qwen_history_report.py
python exp/tmp/audit_qwen_history_report.py --csv /tmp/recall-267.csv
```

如需在相同镜像中独立重跑，可把以下脚本作为 `vc` 任务的命令。指定新的 `OUT` 目录，依次加载四个基座权重目录。
已完成的 UID 会自动跳过，请勿用另一个模型的输出文件续跑。复算工具拒绝缺失、重复或额外的 UID。

```sh
set -eu
mkdir -p "$OUT"
for label in 05 17 3 7
do
  case "$label" in
    05) model="$QWEN2_05" ;;
    17) model="$QWEN3_17" ;;
    3) model="$QWEN25_3" ;;
    7) model="$QWEN25_7" ;;
  esac
  python exp/tmp/audit_qwen_history.py --model "$model" --output "$OUT/$label.jsonl" --batch-size 1
done
python exp/tmp/audit_qwen_history_report.py --runs "$OUT" --results "$OUT/results.json"
```
