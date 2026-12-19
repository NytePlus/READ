# 13 个目标词的无候选续写实验

[267 道题及来源](questions.json) · [1,068 条 Qwen 续写和判分](results.json) · [267 条 DeepSeek Flash 续写和判分](deepseek_flash.json) · [13 道原题](../qwen2_strict_prompts.json) · [优先选题前的题库和结果](https://github.com/NytePlus/READ/tree/0f56739bc89b6732fe4b85c92e9929ed6aac8ac4/exp/qwen_recall_history) · [归组规则](grouping.json)

**原来针对 Qwen2-0.5B 选出的 13 道题已逐字恢复。** 这 13 道题覆盖全部 13 个目标词，每词一道。整套题库仍有 267 个语义组，每组只计一道题。
同义表述优先保留 0.5B 曾命中的原句。四个 Qwen 基座模型和 DeepSeek Flash 对同一批输入各自由续写一次。保留四个 Qwen 的已有输出，新增 Flash 对照。

## DeepSeek Flash 与四个 Qwen 的对比

**DeepSeek Flash 在同样的 267 道题中命中 145 道（54.31%），Qwen2.5-7B 命中 29 道（10.86%）。**
按题对照，两者都命中 25 道，只有 Flash 命中 120 道，只有 7B 命中 4 道，两者都没命中 118 道。
四个 Qwen 都没命中的 215 道题里，Flash 命中 106 道（49.30%）。

| 题目范围 | 题数 | Qwen2-0.5B | Qwen3-1.7B-Base | Qwen2.5-3B | Qwen2.5-7B | DeepSeek Flash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **全部** | 267 | 26 (9.74%) | 20 (7.49%) | 20 (7.49%) | 29 (10.86%) | **145 (54.31%)** |
| 原文续写 | 110 | 0 | 0 | 0 | 0 | 64 (58.18%) |
| 其余线索 | 157 | 26 | 20 | 20 | 29 | 81 (51.59%) |
| 为 0.5B 选出的原题 | 13 | 13 | 3 | 3 | 5 | 10 (76.92%) |
| 排除这 13 题 | 254 | 13 | 17 | 17 | 24 | 135 (53.15%) |
| 排除 11 道前提有误或存疑的题 | 256 | 25 | 18 | 20 | 28 | 141 (55.08%) |

各行是不同切分，不能跨切分相加。Flash 在全部 13 个目标词上都至少命中过一次，按词等权平均为 55.49%。
在为 0.5B 选出的 13 道原题上，Flash 漏掉了 Quinson、Sarduris 和 *Wylder’s Hand*。
题库的代表句优先采用 0.5B 曾命中的表述。模型系列、训练数据、分词方式与推理接口均有差异，以上结果不能分离参数量的影响。

### 每个目标词的答案命中数

| 目标词 | 0.5B | 1.7B | 3B | 7B | Flash | Flash 原文 | Flash 其他 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Les Invalides | 3/11 | 3/11 | 5/11 | 7/11 | **9/11** | — | 9/11 |
| Horace | 5/13 | 10/13 | 7/13 | 7/13 | **13/13** | — | 13/13 |
| apomorphine | 2/19 | 0/19 | 3/19 | 2/19 | **14/19** | — | 14/19 |
| dumas | 1/10 | 2/10 | 0/10 | 3/10 | **4/10** | — | 4/10 |
| zemstvos | 2/8 | 2/8 | 1/8 | 1/8 | **4/8** | — | 4/8 |
| Rufus | 3/8 | 2/8 | 3/8 | 3/8 | **5/8** | — | 5/8 |
| Mingoes | 2/32 | 0/32 | 0/32 | 0/32 | **25/32** | 23/24 | 2/8 |
| Peppino | 3/43 | 0/43 | 0/43 | 0/43 | **10/43** | 6/31 | 4/12 |
| Treddleston | 1/53 | 0/53 | 0/53 | 0/53 | **34/53** | 32/44 | 2/9 |
| Conti | 1/17 | 0/17 | 1/17 | 1/17 | **7/17** | 2/3 | 5/14 |
| Quinson | 1/19 | 0/19 | 0/19 | 0/19 | **5/19** | 1/8 | 4/11 |
| Sarduris / Sarduri | 1/19 | 1/19 | 0/19 | 5/19 | **14/19** | — | 14/19 |
| Wylder's Hand | 1/15 | 0/15 | 0/15 | 0/15 | **1/15** | — | 1/15 |

只有 Mingoes、Peppino、Treddleston、Conti 和 Quinson 有原文续写题。只看这五个目标，Flash 在原文前缀上命中 64/110，在其他线索上命中 17/54（31.48%）。
这些线索和原文并非逐题配对。两类题的表现差异说明，能接出原文仍不保证能从其他描述中召回同一个词。

| 实际输入（长原文仅列末尾） | Flash 续写（去掉首尾空白） | 判定 |
| --- | --- | --- |
| `… “The preacher comes from` | `Treddleston, then?” “` | 命中 |
| `The market town about three miles from Hayslope in George Eliot's Adam Bede is` | `Stoniton. It is the site` | 未命中 |
| `Casanova's Paris landlady, whose daughter was called Mimi, was Madame` | `Quinson. She was a widow,` | 命中 |
| `Sheridan Le Fanu's 1864 mystery novel featuring Mark, Dorcas Brandon, and Stanley Lake is titled` | `*Wylder's Hand*. The plot` | 命中 |

### Flash 的生成与判分

使用 [DeepSeek FIM](https://api-docs.deepseek.com/guides/fim_completion/) 的[续写接口](https://api-docs.deepseek.com/api/create-completion/)。
将每道题的原始 `prompt` 直接传给 `deepseek-flash`，不传后缀，不加聊天模板、问答指令、示例、答案或候选项。
每题独立生成一次，`temperature=0`、`max_tokens=8`、`stream=false`，最多同时请求 6 题。没有多次采样、择优或投票。
服务器返回 267 个非空结果，264 条达到长度上限，3 条自然停止。共计 11,435 个输入 token 和 2,125 个输出 token。
两边都限制生成 8 个 token，服务端的温度设置和本地贪心解码不能保证完全等价。

按下文相同的整词和别名规则，Flash 在开头命中 137 题，另有 8 题在后文给出完整答案。
另 1 条输出为 `:\n\na. apomorphine\n2`，属于模型自行列出的选项。选项标号现在统一忽略大小写。这不影响四个 Qwen 的原判分。
含选项的全文提及共 146/267（54.68%）。主指标只计其中 145 条明确命中。主指标检验的是目标词能否被生成。
例如 10 道 dumas 题中 Flash 生成目标复数 4 次，另 4 次仅生成单数 `Duma`。后者可能识别了对应机构，按原词形规则仍未命中。

[复算脚本](../tmp/audit_deepseek_flash.py)默认离线检查题库摘要、每道题的唯一标识与五个模型的判分。
[Flash 记录](deepseek_flash.json)按 UID 与题库关联，保留原始空白、结束原因、用量和请求参数。CSV 仅供预览，可能触发电子表格公式的字段会加单引号。

```sh
python exp/tmp/audit_deepseek_flash.py
python exp/tmp/audit_deepseek_flash.py --csv /tmp/qwen-flash-267.csv --target-csv /tmp/qwen-flash-13-words.csv
```

只有显式使用 `--collect` 才会发起付费请求。脚本从环境变量 `DEEPSEEK_API_KEY` 或终端隐藏输入读取密钥。
指定新的 JSONL 路径可独立运行，指定同一次运行的文件可跳过已经完成的 UID。在线模型可能更新，独立运行的输出可能不同。

```sh
python exp/tmp/audit_deepseek_flash.py --collect "$OUT/flash.jsonl"
python exp/tmp/audit_deepseek_flash.py --from-run "$OUT/flash.jsonl" --export "$OUT/flash-scored.json"
```

## 四个 Qwen 基座模型的重判结果

**只要续写用完整的目标词或别名作答，前面有冠词、修饰语或名字也算命中。**
例如输入 `Odes and Satires were written by`，1.7B 生成 `the Roman poet Horace. The O`，判为命中。
这次重判使用了[先前生成的同一批输出](https://github.com/NytePlus/READ/blob/55c8e17816df2753a8260db12ee776f396677e0e/exp/qwen_recall_history/results.json)，
逐条核对了 1,068 条原始文本。题目、别名、模型、生成参数和选题均未改变。

| 基座模型 | 旧规则，开头整词 | 新规则，目标词作答 | 增加 | 任意位置提及，含选项 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-0.5B | 26/267 | **26/267 (9.74%)** | 0 | 26/267 (9.74%) |
| Qwen3-1.7B-Base | 17/267 | **20/267 (7.49%)** | +3 | 23/267 (8.61%) |
| Qwen2.5-3B | 18/267 | **20/267 (7.49%)** | +2 | 24/267 (8.99%) |
| Qwen2.5-7B | 28/267 | **29/267 (10.86%)** | +1 | 32/267 (11.99%) |

### 16 条在后文出现目标词的续写

下列 6 条在完整的回答短语中给出了目标词，全部补记为命中。表中 `\n` 表示换行。

| 模型 | 线索 | 模型生成的全文 |
| --- | --- | --- |
| 1.7B | 《颂歌集》和《讽刺诗集》的作者 | `the Roman poet Horace. The O` |
| 1.7B | 俄帝国全国性民选立法机关 | `the State Dumas. The first State` |
| 1.7B | 阿拉梅之后的国王，原题已标为待核 | `his son, Sarduri I,` |
| 3B | 征服者威廉第三子的绰号 | `William Rufus\nBorn: 1` |
| 3B | 出生于帕多瓦的诗人 | `Antonio Conti, who was a member` |
| 7B | 在新森林遇害的国王的绰号 | `William Rufus\nBirth: 1` |

其余 10 条保留为提及，未计入已确认的答案。8 条里有填空横线或后续选项标号，例如 `____\nA. Horace\nB`。
另有 2 条在 8 个生成 token 内只看到了 `A. Sarduri I` 或 `:\nA. Sarduri I`，无法确认模型在作答还是列选项。
这些标号来自模型自己的输出。输入没有提供候选项。把这两条单独放宽为命中，3B 和 7B 各会增加 1 题。
下文的表格均按目标词作答计算。该指标检验词形召回，无法保证同一句中的其他史实无误。

### 对定向优化题的依赖

13 道原题、其他有 0.5B 历史命中的 13 组、无历史命中的 241 组互不重叠。后两组合计 254 题。

| 基座模型 | 13 道原题 | 其他曾命中的 13 组 | 无历史命中的 241 组 | 去掉 13 道原题后 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-0.5B | 13/13 | 13/13 | 0/241 | 13/254 (5.12%) |
| Qwen3-1.7B-Base | 3/13 | 7/13 | 10/241 | 17/254 (6.69%) |
| Qwen2.5-3B | 3/13 | 6/13 | 11/241 | 17/254 (6.69%) |
| Qwen2.5-7B | 5/13 | 5/13 | 19/241 | 24/254 (9.45%) |

去掉定向优化的 13 道题后，1.7B 和 3B 的命中数相同。全部 267 题中，Qwen2.5 的 3B 和 7B 共同命中 14 题，仅 3B 命中 6 题，仅 7B 命中 15 题。
四个模型均未命中的有 215 题，全部命中的有 6 题。四个模型在 110 条原文前缀上均为 0/110。
选题优先考虑了 0.5B 的表现，且四个模型来自 Qwen2、Qwen3、Qwen2.5 三代基座。命中率差异无法单独归因于参数量。

### 选题带来的变化

下表用**同一套新规则**重判[换题前的输出](https://github.com/NytePlus/READ/blob/0f56739bc89b6732fe4b85c92e9929ed6aac8ac4/exp/qwen_recall_history/results.json)和换题后的输出。
替换的 25 道题包括恢复的 13 道原题和 12 道其他同义表述。未更换的 242 道题，两轮各模型的命中判定逐条一致。

| 基座模型 | 换题前 | 换题后 | 25 道替换题，旧 → 新 | 242 道未换题，两轮相同 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-0.5B | 1/267 | 26/267 | 0 → 25 | 1/242 |
| Qwen3-1.7B-Base | 15/267 | 20/267 | 4 → 9 | 11/242 |
| Qwen2.5-3B | 17/267 | 20/267 | 6 → 9 | 11/242 |
| Qwen2.5-7B | 28/267 | 29/267 | 9 → 10 | 21/242 |

例如 Horace 组，旧输入为 `Carpe diem, by the Roman poet`，0.5B 续写 `Virgil, is a poem about the`。
恢复的原题为 `Quotes from the Odes: Carpe diem, by the Roman poet`，0.5B 这次续写 `Horace.\nThe Odes are a`。
其余三个模型在这两条输入上都以 `Horace` 开头。

### 题干复核与逐词平均

保留所有题目作为主统计。另列沿用上一版的两种复核口径。先去掉 4 条错误前提和 6 条待核线索，再去掉上一版生成后发现的 Rufina 题。
按词平均先分别计算 13 个目标词的答案命中率，再取算术平均，避免题数较多的词占过大权重。

| 基座模型 | 去掉原来标注的 10 题 | 再去掉 Rufina 一题 | 全部 267 题按词平均 |
| --- | ---: | ---: | ---: |
| Qwen2-0.5B | 26/257 (10.12%) | 25/256 (9.77%) | 14.38% |
| Qwen3-1.7B-Base | 19/257 (7.39%) | 18/256 (7.03%) | 13.80% |
| Qwen2.5-3B | 20/257 (7.78%) | 20/256 (7.81%) | 13.15% |
| Qwen2.5-7B | 28/257 (10.89%) | 28/256 (10.94%) | 18.48% |

- `The masculine equivalent of the Latin name Rufina is` 在 0.5B 和 1.7B 上得到 `Rufus`，在 3B 和 7B 上得到 `Rufinus`。
  [加利西亚皇家学院姓名词典](https://academia.gal/nomes/-/nome/Rufino)和[人名词典](https://www.behindthename.com/name/rufina)支持直接对应的阳性名为 Rufinus。
  该题按原定目标 Rufus 保留在主统计中。这个争议不影响 13 道原题。Rufus 原题使用《马可福音》中西门与亚历山大的亲属关系。
- 7B 根据 Lutipri 之子的线索续写了 `Sarduri II`，按王名判分命中，但世次与[乌拉尔图王表](https://mprl-series.mpg.de/proceedings/7/16/index.html)不符。
  若额外要求这道题的王号世次也正确，7B 在 256 道复核题中会从 28 题降至 27 题。从 Chanduras 直接推断现代拼法一题，四模型均未命中。词形命中不足以证明相关史实全部正确。

## 代表题与来源

同一组只留一条历史输入，并保持上一版组别和顺序。被替换的原句保存在[上一版问题文件](https://github.com/NytePlus/READ/blob/0f56739bc89b6732fe4b85c92e9929ed6aac8ac4/exp/qwen_recall_history/questions.json)。本版 `replaces` 记录被换原句的 UID，未换题的 UID 保持不变。
选题只用先前保留的 0.5B 记录，未依据此次生成结果或其他三个模型的表现调整。

1. **恢复原题。** 直接使用[当时选定的 13 条输入](../qwen2_strict_prompts.json)，包括原有标点、语言、上下文标签和换行。`selection=tuned13`。它们和[早期四模型对照](https://github.com/NytePlus/READ/blob/eef32a216355837f7ebfd407ed8bb959d6fa31a8/exp/qwen_recall_history/fixed39.json)中每词的第一条输入完全相同。
2. **其余组优先命中。** 在合格的历史自由续写中选 `history=hit` 的输入，排除判定冲突和只完成打分的记录。有多个命中时选字符数最少的原句，再按 UID 字典序打破平局。`selection=hit05` 共 13 组，含沿用原句的 Rufina 题。
3. **保留没有命中记录的组。** 241 组沿用原句，其中 210 条曾未命中，31 条没有判分。汇总时分开统计。
4. **原始生成与本次重判。** 只向模型传入 `prompt`。中文线索、英文说明、答案、别名、历史记录和判分均不进入模型。本次只改判分，没有重新生成、挑题或投票。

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

沿用[固定的答案和别名](../qwen2_open_recall_questions.json)，只检查模型生成的部分。新判分忽略大小写，做 NFKD 规范化并去掉组合重音符，将标点和空白视为词边界。旧指标保留原始规范化方式。
多词别名要以连续的完整词出现。仅出现 `Duma` 不算 `Dumas`，书名须完整生成 *Wylder’s Hand*。

- `answer` 是主指标。生成中出现完整目标词或别名即匹配，输出以选项标号开头时单列为提及，标号忽略大小写。按这批实际文本逐条核对了所有新增匹配。
- `mention` 记录任何位置的整词匹配，包括疑似列选项。这项衡量目标词是否实际生成。
- `whole_word` 和 `prefix` 分别保留旧的开头整词与[原始前缀匹配](../qwen2_open_recall_probe.py)。原先基于旧口径冻结的 0.5B 历史标签只用于选题，重判不会触发重新选题。

`chanduras` 是旧记录的 ID，实际目标为 Sarduris 或 Sarduri。现代王名和年代可见
[乌拉尔图铭文研究](https://mprl-series.mpg.de/proceedings/7/16/index.html)。
Chanduras 这一旧写法的对应关系未独立证实，单独标记为待核。

原文场景可对照[《最后的莫希干人》](https://www.gutenberg.org/ebooks/940)、[《基督山伯爵》](https://www.gutenberg.org/ebooks/1184)、
[《亚当·比德》](https://www.gutenberg.org/ebooks/507)、[卡萨诺瓦回忆录](https://www.gutenberg.org/ebooks/2981)。
[勒法努的小说](https://www.gutenberg.org/ebooks/9983)包含作为提示依据的第 72 章标题。
关于地方议会与执行委员会主席的区别，参见[印第安纳大学出版社的研究](https://publish.iupress.indiana.edu/read/the-politics-of-rural-russia-1905-1914/section/300d7658-71c8-4ed3-8819-787c13c0bb95)。
关于第二届议会党团的构成，参见[史料目录](https://brill.com/fileasset/downloads_products/32020_Titlelist.pdf)。

## Qwen 运行和复算

四个 Qwen 模型在实验室集群由 `vc` 作业加载，使用 NVIDIA GeForce RTX 5090，
镜像为 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-baihan.li-qwen35-vllm:20261218-triton-v1`。
推理环境为 PyTorch 2.11.0+cu129、Transformers 5.13.0 和 FP16 权重。
[推理脚本](../tmp/audit_qwen_history.py)直接对文本分词，调用一次自由生成并截取生成的部分。
保留 `do_sample=False`、`max_new_tokens=8` 以及 `pad_token_id=tok.eos_token_id`。
没有聊天模板、示范、候选项、词表限制、错误重试或多数投票。每题的文本以解码后去除首尾空白的形式记录。

本轮作业 `read-prefer05` 于北京时间 2026 年 12 月 20 日 03:09 至 03:12 运行，使用同一张 RTX 5090 依次运行全部四个模型，批大小均为 1。每个模型从空文件开始，完成 267 条。
输入文件 SHA-256 为 `31d565993fa05e36d0cf23e3debcd73c6c4604e8b5c7a8b015c4df06657f5fb9`，与作业日志及 `results.json` 中的记录一致。
所有权重、配置和分词器的校验值与[原记录](models.sha256)一致。1,068 条输出的旧开头整词判定和原始前缀判定逐条一致。加入新指标时原句、输出和旧判分全部保留。

对照上一版未换题的 242 条输入，3B 有 1 条、7B 有 5 条输出文字不同，判分均不变。上版部分生成使用大于 1 的批大小。
对照最早的 13 条原题，四个模型共 52 个命中判定与先前全部相同，只有 1.7B 的 zemstvos 题生成文本略有区别。
本轮 0.5B 的 13 条原题续写与当时逐字一致。

```sh
python -m doctest exp/tmp/audit_qwen_history_report.py
python exp/tmp/audit_qwen_history_report.py
python exp/tmp/audit_qwen_history_report.py --csv /tmp/qwen-regraded-267.csv --changes-csv /tmp/qwen-later-mentions-16.csv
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
