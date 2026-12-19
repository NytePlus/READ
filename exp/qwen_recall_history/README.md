# 13 个目标词的无候选续写实验

[267 道题及来源](questions.json) · [1,068 条模型续写和判分](results.json) · [13 道原题](../qwen2_strict_prompts.json) · [上一版题库和结果](https://github.com/NytePlus/READ/tree/0f56739bc89b6732fe4b85c92e9929ed6aac8ac4/exp/qwen_recall_history) · [归组规则](grouping.json)

**原来针对 Qwen2-0.5B 选出的 13 道题已逐字恢复。** 这 13 道题覆盖全部 13 个目标词，每词一道。整套题库仍有 267 个语义组，每组只计一道题。
同义表述优先保留 0.5B 曾命中的原句。四个基座模型用同一份题库各自逐条重新生成一次。

## 四模型结果

命中指续写开头出现给定的完整目标词或别名。13 道原题、其他有 0.5B 历史命中的 13 组、没有这类记录的 241 组互不重叠。241 组对应的原句中有 210 条曾未命中，31 条没有判分。

| 基座模型 | 全部 267 题 | 13 道原题 | 其他有历史命中的 13 组 | 无历史命中的 241 组 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-0.5B | **26/267 (9.74%)** | 13/13 (100%) | 13/13 | 0/241 |
| Qwen3-1.7B-Base | **17/267 (6.37%)** | 3/13 (23.08%) | 7/13 | 7/241 |
| Qwen2.5-3B | **18/267 (6.74%)** | 3/13 (23.08%) | 6/13 | 9/241 |
| Qwen2.5-7B | **28/267 (10.49%)** | 5/13 (38.46%) | 5/13 | 18/241 |

这套题优先选用了 0.5B 能答对的表述，适合观察提示词对召回的影响。**不能据此认定 0.5B 的知识量超过 1.7B 或 3B。**
四个模型来自 Qwen2、Qwen3 和 Qwen2.5 三代基座，训练数据和架构也有差异。
全部 267 题中，219 题四个模型均未命中，6 题四个模型全部命中。110 条原文前缀在每个模型上均为 0/110。

### 选题带来的变化

[上一版](https://github.com/NytePlus/READ/blob/0f56739bc89b6732fe4b85c92e9929ed6aac8ac4/exp/qwen_recall_history/README.md)与本轮的分组和判分规则相同。
此前 13 道原题均未作为代表题。此次替换这 13 组和另外 12 组，另有 1 组已经使用曾命中的原句。
保留原句的 242 题中，四个模型的命中判定逐一相同。下表统计本轮与上一版各自的整词命中数。

| 基座模型 | 上一版全部 | 本轮全部 | 25 个换题组，旧 → 新 | 242 个未换题组，两轮相同 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-0.5B | 1/267 | 26/267 | 0 → 25 | 1/242 |
| Qwen3-1.7B-Base | 12/267 | 17/267 | 4 → 9 | 8/242 |
| Qwen2.5-3B | 14/267 | 18/267 | 5 → 9 | 9/242 |
| Qwen2.5-7B | 27/267 | 28/267 | 9 → 10 | 18/242 |

例如 Horace 组，旧输入为 `Carpe diem, by the Roman poet`，0.5B 续写 `Virgil, is a poem about the`。
恢复的原题为 `Quotes from the Odes: Carpe diem, by the Roman poet`，0.5B 这次续写 `Horace.\nThe Odes are a`。
其余三个模型在这两条输入上都以 `Horace` 开头。

### 题干复核与逐词平均

保留所有题目作为主统计。另列沿用上一版的两种复核口径。先去掉 4 条错误前提和 6 条待核线索，再去掉上一版生成后发现的 Rufina 题。
按词平均先分别计算 13 个目标词的整词命中率，再取算术平均，避免题数较多的词占过大权重。

| 基座模型 | 去掉原来标注的 10 题 | 再去掉 Rufina 一题 | 全部 267 题按词平均 |
| --- | ---: | ---: | ---: |
| Qwen2-0.5B | 26/257 (10.12%) | 25/256 (9.77%) | 14.38% |
| Qwen3-1.7B-Base | 17/257 (6.61%) | 16/256 (6.25%) | 12.04% |
| Qwen2.5-3B | 18/257 (7.00%) | 18/256 (7.03%) | 11.74% |
| Qwen2.5-7B | 27/257 (10.51%) | 27/256 (10.55%) | 17.52% |

- `The masculine equivalent of the Latin name Rufina is` 在 0.5B 和 1.7B 上得到 `Rufus`，在 3B 和 7B 上得到 `Rufinus`。
  [加利西亚皇家学院姓名词典](https://academia.gal/nomes/-/nome/Rufino)和[人名词典](https://www.behindthename.com/name/rufina)支持直接对应的阳性名为 Rufinus。
  该题按原定目标 Rufus 保留在主统计中。这个争议不影响 13 道原题。Rufus 原题使用《马可福音》中西门与亚历山大的亲属关系。
- 7B 根据 Lutipri 之子的线索续写了 `Sarduri II`，按词形判分命中，世次与[乌拉尔图王表](https://mprl-series.mpg.de/proceedings/7/16/index.html)不符。
  从 Chanduras 直接推断现代拼法一题，四模型均未命中。词形命中不足以证明相关史实全部正确。

### 每词整词命中数

| 目标词 | 0.5B | 1.7B | 3B | 7B |
| --- | ---: | ---: | ---: | ---: |
| Les Invalides | 3/11 | 3/11 | 5/11 | 7/11 |
| Horace | 5/13 | 9/13 | 7/13 | 7/13 |
| apomorphine | 2/19 | 0/19 | 3/19 | 2/19 |
| dumas | 1/10 | 1/10 | 0/10 | 3/10 |
| zemstvos | 2/8 | 2/8 | 1/8 | 1/8 |
| Rufus | 3/8 | 2/8 | 2/8 | 2/8 |
| Mingoes | 2/32 | 0/32 | 0/32 | 0/32 |
| Peppino | 3/43 | 0/43 | 0/43 | 0/43 |
| Treddleston | 1/53 | 0/53 | 0/53 | 0/53 |
| Conti | 1/17 | 0/17 | 0/17 | 1/17 |
| Quinson | 1/19 | 0/19 | 0/19 | 0/19 |
| Sarduris / Sarduri | 1/19 | 0/19 | 0/19 | 5/19 |
| Wylder's Hand | 1/15 | 0/15 | 0/15 | 0/15 |

## 代表题与来源

同一组只留一条历史输入，并保持上一版组别和顺序。被替换的原句保存在[上一版问题文件](https://github.com/NytePlus/READ/blob/0f56739bc89b6732fe4b85c92e9929ed6aac8ac4/exp/qwen_recall_history/questions.json)。本版 `replaces` 记录被换原句的 UID，未换题的 UID 保持不变。
选题只用先前保留的 0.5B 记录，未依据此次生成结果或其他三个模型的表现调整。

1. **恢复原题。** 直接使用[当时选定的 13 条输入](../qwen2_strict_prompts.json)，包括原有标点、语言、上下文标签和换行。`selection=tuned13`。它们和[早期四模型对照](https://github.com/NytePlus/READ/blob/eef32a216355837f7ebfd407ed8bb959d6fa31a8/exp/qwen_recall_history/fixed39.json)中每词的第一条输入完全相同。
2. **其余组优先命中。** 在合格的历史自由续写中选 `history=hit` 的输入，排除判定冲突和只完成打分的记录。有多个命中时选字符数最少的原句，再按 UID 字典序打破平局。`selection=hit05` 共 13 组，含沿用原句的 Rufina 题。
3. **保留没有命中记录的组。** 241 组沿用原句，其中 210 条曾未命中，31 条没有判分。汇总时分开统计。
4. **冻结后重新生成。** 只向模型传入 `prompt`。中文线索、英文说明、答案、别名、历史记录和判分均不进入模型。没有按本轮输出重选或重试。

部分历史输入带有上下文标签。另有 3 题带搜索得到的非常规后缀，分别涉及 zemstvos 的地方机构与全国议会之别、Rufus 的红发含义、Peppino 的获赦与效忠情节。
《诗艺》一题的末尾是空的 `Answer:` 字段。没有提供待生成的词或选项。
多线索表述按既有主要线索归组，部分组仍有语义交叠。例如 Peppino 的两题都写到牧羊人，一题另含绰号提示，另一题强调身份和获赦。
万帕向伯爵效忠这一组原来直接使用原文前缀，本次换成曾命中的历史线索。原文续写从 111 道变为 110 道，情节仍在题库中。

| 目标词 | 题数 | 其中原文续写 | 历史答对 | 历史答错 | 历史未标注 | 有疑义或前提有误 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Les Invalides | 11 | 0 | 3 | 8 | 0 | 0 |
| Horace | 13 | 0 | 5 | 8 | 0 | 0 |
| apomorphine | 19 | 0 | 2 | 10 | 7 | 1 |
| dumas | 10 | 0 | 1 | 9 | 0 | 1 |
| zemstvos | 8 | 0 | 2 | 5 | 1 | 1 |
| Rufus | 8 | 0 | 3 | 4 | 1 | 0 |
| Mingoes | 32 | 24 | 2 | 28 | 2 | 0 |
| Peppino | 43 | 31 | 3 | 39 | 1 | 2 |
| Treddleston | 53 | 44 | 1 | 50 | 2 | 1 |
| Conti | 17 | 3 | 1 | 13 | 3 | 0 |
| Quinson | 19 | 8 | 1 | 16 | 2 | 0 |
| Sarduris / Sarduri | 19 | 0 | 1 | 10 | 8 | 4 |
| Wylder's Hand | 15 | 0 | 1 | 10 | 4 | 0 |
| **合计** | **267** | **110** | **26** | **210** | **31** | **10** |

每题的 `variants` 保留同组全部历史输入的判分分布。曾有命中的 26 个语义组中，每组也都存在未命中的其他表述。
同一事实的翻译、标点、大小写变体和同一原文事件的不同长度截取只计一题。不同的知识线索或原文情节分开保留。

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
自动归组保持上一版的 267 个组。核对脚本检查 13 道原题、历史命中依据、同组最短命中规则、25 处替换和 242 道未换题的原句。
`uid` 是对 UTF-8 编码的 `id + "\0" + prompt` 计算 SHA-256 后取前 24 个十六进制字符。保留原始换行、大小写和标点。

```sh
python exp/tmp/audit_qwen_history_report.py --bank-only
# 下列可选检查需要本地 Git 中有上面链接的完整历史提交以及上一版题库提交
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

本轮作业 `read-prefer05` 于北京时间 2026 年 12 月 20 日 03:09 至 03:12 运行，使用同一张 RTX 5090 依次运行全部四个模型，批大小均为 1。每个模型从空文件开始，完成 267 条。
输入文件 SHA-256 为 `31d565993fa05e36d0cf23e3debcd73c6c4604e8b5c7a8b015c4df06657f5fb9`，与作业日志及 `results.json` 中的记录一致。
所有权重、配置和分词器的校验值与[原记录](models.sha256)一致。1,068 条输出按首词边界和原始前缀规则分别判定，两者逐条一致。

对照上一版未换题的 242 条输入，3B 有 1 条、7B 有 5 条输出文字不同，判分均不变。上版部分生成使用大于 1 的批大小。
对照最早的 13 条原题，四个模型共 52 个命中判定与先前全部相同，只有 1.7B 的 zemstvos 题生成文本略有区别。
本轮 0.5B 的 13 条原题续写与当时逐字一致。

```sh
python exp/tmp/audit_qwen_history_report.py
python exp/tmp/audit_qwen_history_report.py --csv /tmp/qwen-prefer05-267.csv
```

如需在相同镜像中独立重跑，可把以下脚本作为 `vc` 任务的命令。指定新的 `OUT` 目录，依次加载四个基座权重目录。
已完成的 UID 会自动跳过，请勿用另一个模型的输出文件续跑。复算工具检查输入和结果的 UID 一一对应，并要求每条输出的批大小为 1。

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
