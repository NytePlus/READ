# Table 2 · Flash 实时检索与五路 REFLECT

在 24 句开发样本中，原四路覆盖 19/25 个目标位置，四路 REFLECT 选对 5 个。加入一条 Flash 直接纠错稿后，五路覆盖 21 个，原分数选对 8 个。启用实时检索、必要时补查版本，并把检索证据作为五路共用的 LM 上下文后，**四轮五路覆盖和最终命中均为 25/25**。严格过滤与普通过滤都达到这个结果。

[逐位置结果](live24-positions.csv) · [分支代价差](live24-gaps.csv) · [门限复算](live24-gates.csv) · [首次检索各阶段](live24-streams.csv)

| 第一轮配置 | 第五路命中 | 候选覆盖 | 复选命中 | 复选全文错误 / 643 | WER |
|---|---:|---:|---:|---:|---:|
| 原四路 | — | 19 | 5 | 32 | 4.98% |
| 加 Flash 直接稿 | 16 | 21 | 8 | 28 | 4.35% |
| 加实时校稿，保持原五路分数 | 25 | 25 | 11 | 24 | 3.73% |
| 共享证据和历史，7B，λ=0.63 | 25 | 25 | 15 | 20 | 3.11% |
| 同上，λ=2.5 | 25 | 25 | 25 | 13 | 2.02% |
| 同上，启用原 base 门限和段前缀选择 | 25 | 25 | 25 | 12 | 1.87% |
| 同上，再严格过滤近似引文 | 25 | 25 | 25 | 13 | 2.02% |

四轮启用门限后，普通检索均为 12 错、17/24 句全对，严格过滤均为 13 错、16/24 句全对。Flash 第五路本身分别为 10 错和 11 错，全文 WER 略优于复选。例子是第 17 句，复选得到正确的 Sharduris，但没有保住开头四词。结论只适用于这批目标位置，不代表整句完全正确。

## 覆盖与入选分别核算

12 句 LS-clean、10 句 LS-other、2 句 SPGI-val。13 个词项共 25 个位置，第 21 句有两个。用数据集的实际拼写 `sharduris`，`abbe conti` 须连续命中。按最小编辑对齐逐位置判分。覆盖要求有至少一个完整系统假设在相应位置正确，分段任意拼接的最少词错另计。第 8、19 句 Wylder，第 15、16 句 Sharduris，第 21 句 zemstvos 和第 24 句 Horace 在原四路均缺失。

| 快照与首次请求时间 UTC | 相对首轮变化的查询组 / 119 | 补查前第五路 | 补查前覆盖 | 补查前共享 LM 复选 | 补查触发句 / 采用句 | 补查后覆盖 / 入选 |
|---|---:|---:|---:|---:|---:|---:|
| 1 · 11:04 | 0 | 25 | 25 | 25 | 13 / 0 | 25 / 25 |
| 2 · 16:13 | 43 | 25 | 25 | 25 | 13 / 0 | 25 / 25 |
| 3 · 16:39 | 78 | 23 | 23 | 23 | 15 / 2 | 25 / 25 |
| 4 · 16:57 | 81 | 22 | 23 | 22 | 16 / 3 | 25 / 25 |

2026-12-31 的四轮搜索锁定初稿和工具计划，重新获取搜索结果与网页。各轮均按同样的模型请求内容校验缓存。第三轮漏掉第 15、16 句，之后才加入版次补查。在前三轮的复核中，共用第三轮获得的补查缓存，只取句序、查询、书目和线索均匹配的记录。第四轮重新获取主查询和补查结果，新增第 1 句漏词。第 1 句原四路已包含 Mingoes，Flash 在补查前写成 Mingos，统一复选也漏掉了该处。表中补查前后复选对照固定 λ=2.5、无额外门限。启用原门限后，补查后的结果同为 25/25。

[补查前覆盖](live24-before-coverage.csv) · [补查前复选](live24-before-scores.csv) · [补查后覆盖](live24-coverage.csv) · [补查后复选](live24-scores.csv) · [查询统计](live24-network.csv) · [补查与重叠](live24-supplement.csv)

## 原分数为什么漏选

以下是第一轮普通过滤的配对结果。每次只替换一个原来选中的片段，保留其他片段。尝试所有可修复该位置的候选，取完整代价最小的正确替代，减去原先胜者。正值表示正确片段更贵。14 处的长度项差都为 0。

| 原五路漏选原因 | 位置数 | 例子 | ΔREAD | ΔLM × 0.63 | 总差 |
|---|---:|---|---:|---:|---:|
| LM 支持正确词，READ 的差额更大 | 10 | 第 21 句 zemstvos | +21.473 | −6.835 | +14.638 |
| READ 支持正确词，LM 的差额更大 | 2 | 第 9 句 Wylder | −0.541 | +4.125 | +3.585 |
| 两项都偏向错误词 | 2 | 第 4 句 Quinson | +4.446 | +2.033 | +6.479 |

另一处 LM 错误在第 20 句 Peppino，两项同向的另一处在第 15 句 Sharduris。两项同向的两处，所有能修正该位置的单段替换在两项上都劣于原胜者。对原 READ、原 LM 固定，枚举非负全局权重的全部临界区间，最多只能选对 **16/25**。

13 组片段只差一个规范化词，第 17 句有三词差异。READ 代价受上下文、对齐和文本格式影响。用同一音频及相同分段独立重算 87 段，原分数逐项相等。统一段外文本和大小写后，第 1、8、15 句的 READ 差变号，第 21 句仍为 +11.664。归因针对该分数下的竞争片段，不能单凭差值断言发音有误或模型缺少知识。详见[声学检查](live24-read-gaps.csv)。

### 分开检验模型大小、上下文和全局权重

只改变 LM 的配置，固定第一轮 87 段和原 READ。下表未启用额外门限。共享前文将同一组历史及公开证据用于所有分路。替换 Qwen 评分器不影响第五路的生成。

| LM 与输入 | λ=0.63 | λ=2.5 |
|---|---:|---:|
| Qwen2-0.5B，原实验历史 | 11 | 14 |
| Qwen2.5-7B，原实验历史 | 10 | 17 |
| Qwen2-0.5B，数据集前 20 句 | 7 | 7 |
| Qwen2.5-7B，数据集前 20 句 | 10 | 15 |
| Qwen2-0.5B，前 20 句加检索证据 | 15 | 21 |
| Qwen2.5-7B，前 20 句加检索证据 | 15 | 25 |

[固定候选配对实验](live24-factors.csv)中两个评分器也属于不同代际。不能把差异完全归于参数量。仅用原 READ 选对 11 处，按 0.95 优惠的纯 READ 选对 6 处，原语言项单用选对 14 处，7B 共享前文的语言项单用选对 24 处。最后一个配置仍需 READ 来选对第 14 句。

λ=2.5 是前两轮普通、严格四组均达到满分的最小测试网格值。它在这 24 句上调过。按词项留出并排除同句其他目标，优先在其余位置最大化命中数，其次最小化词错及权重，再计留出的分数。首轮 25/25，第二轮 24/25，第三与第四轮 25/25。第二轮在留出 Rufus 时选到 λ=2，该词失分。这只检查权重敏感性，提示、检索和模型选择用过同一批样本。两种过滤方式复用了相同的搜索响应，不能把八组视为独立测试集。

[网格](live24-grid.csv) · [逐词留出](live24-holdout.csv) · [分数临界区间](live24-priors.csv)

## 直接纠错和工具调用

1. 第五路只接收四路融合的当前转写，以及同一章节或通话此前最多 20 句数据集转写。排除 24 个待评估 ID 和未来句。当前句参考、目标表、其余 ASR 备选和声学分数均不传给 Flash。Flash 通过网关的 `deepseek-flash` 运行，温度 0。开启公开检索需要明确授权，默认关闭。
2. 先按「结合前文和世界知识纠正转写中的同音或近音错误，只输出修正后的当前句。」生成初稿。随后两次请求可产生结构化 `search_web` 调用，分别定位疑词和查找出处。各有 23/24 句发起调用，缺少参数时允许从转写提取稳定短语。调用的参数为疑词、类别和短查询。模型只产生一条第五路。不会按命中情况挑选某句的输出。
3. [DDGS](https://github.com/deedy5/ddgs) 负责访问搜索引擎。主查使用 Yahoo，空结果再使用 auto。出处查询顺序相反，首次优先 Gutenberg。每组取前五条合法结果。文库限定、普通关键词和稳定短语根据 ASR、初稿和有效工具参数生成。每轮 71 组基础查询和 48 组出处查询，共 119 组。第一次另试 45 组引号检索，未用于这条流水线。
4. 搜索命中 Gutenberg 数字书号才用 [Trafilatura](https://github.com/adbar/trafilatura) 提取正文。只访问固定的 HTTPS 出版站点，禁止任意结果 URL、跳转和超过 7 MB 的文档。每句主检索最多取 10 本，按疑词前缀找短片段。过滤测试集镜像、数据标识及与 ASR 或初稿连续相同的四词。可加 `--distinct-excerpts`，只要四词中有三个在相同位置一致即丢弃相应摘要，标题独立过滤。
5. 每个疑词至多关联一个出处，只核对工具定位的单个疑词、文库标题中的近似专名或初稿已经改动的拼写。Flash 从出处自由提取词形。只接受能在相应来源找到的近似拼写。只有一个单复数分歧、有双侧锚点、文库原文与模型提取一致时才校对单复数。模型接收原文证据，不提供备选答案。只留工具参数与结果摘要供审计。
6. `--edition-retry` 在有核验过的查询、疑词前缀，且找不到可用文库出处时触发。仅追加 Gutenberg 站点检索，先用原查询，再用经检验的查询中第一个符合条件的首字母大写词加引号。每组最多 8 个有效搜索结果，新取最多 10 本。若仍不能支持疑词，保留原证据。没有预置书名、目标拼写或书号。
7. 新旧候选分别重新计算原始音频上的 CosyVoice2 帧分、共识分段和 LM 代价。四路与原稿占位五路用于配对校验。每次只有一个独立的第五路。检索、生成、复选和含参考的离线评分分开运行。

### 第四轮调用示例

第 1 句的原始查询为 `singer count six Hawkeye`，另一条模型查询已识别作品名，但限定文库时未取到书。补查从前一条查询提取 `"Hawkeye"`，搜索返回[公开版本](https://www.gutenberg.org/files/940/940-h/940-h.htm)。程序从书中选出与疑词前缀匹配的短片段，Flash 提取拼写，最终第五路将 Mingos 改为 Mingoes。另两例分别用模型自己给出的专名和原查询定位到[同一公开版本](https://www.gutenberg.org/files/16653/16653-h/16653-h.htm)，恢复数据集需要的 Sharduris。给搜索引擎的拼写可以由模型自身猜对，调用的作用包括核实已有猜测。

普通过滤每轮仍有一条检索证据与第 19 句参考相同四词。ASR 中一个单复数错误使它未被四词精确过滤挡住。对照组按三词相同规则剔除相似摘要，再独立生成第五路和复选。四轮对照组在**事后审计**中都没有发现检索片段与相应参考连续四词重合。外部证据和真实历史可能含有正确词或其他原文线索。这个指标不能证明无外部知识或无记忆。

## 门限和分数

原 [Table 2 入口](../reflect_table2.py) 恢复了加入拼写奖励前的版本。这里的“原分数”沿用[同批五路实验的 guard6](../tmp/audit_fifth_base.py)，Table 2 原 gated-bayesian 评分器仍可独立使用。联合代价取最小值。语言项带 4.5 的长度奖励，长度上限由所有候选的中位数决定，沿用重复保护。默认 λ=0.63，改变 λ 会同时缩放 LM 和长度项。

```text
cost = READ + λ × (LM_NLL − 4.5 × min(n, cap) + repeat_penalty)
```

[新入口](../reflect_public.py) 的 `--read-tau` 可启用原 READ 门限与草稿前缀选择。语料级基准由四个原 ASR 中 READ 代价总和最小者担任，LS-clean、LS-other 为 medium，SPGI-val 为 NeMo。每个分段的基准总能入围，其他路需满足下式。γ=0.05 时基准系数 0.95，γ=0 时系数 1。该系数也用于决定已过片段的 LM 草稿前缀。它不乘进联合代价。Flash 无法成为基准，没有按系统、修正标记或词项设置奖励。

```text
READ_i ≤ READ_base × (1 − γ) × (1 + τ)
```

第 21 句目标片段的 base 代价为 319.4322，Flash 为 332.3651。保留 0.95 折扣时，至少要 τ≈0.09525，正确路径才会进入联合比较。首轮 τ=0.08 为 24/25，唯一失分在 zemstvos。τ=0.10 为 25/25，仍有 19 个非基准片段候选被门限排除。τ=0.10 是开发样本上的选择。

LM 输入使用同一组历史和筛过的检索标题、短摘要，同一段五路共用前文，保留最后 4096 个 token。只计算各段续写部分的负对数概率，不计 EOS。所有分路规范化后相同的段，忽略其公共 LM 常数。不开门限时，前缀直接取原始 READ 最低文本。开启时使用原 `_read_seg_winner`。

## 在源码中运行

只对允许公开检索的英文语音使用下列命令。常规四路流程和 `--web off` 不需要可选检索依赖。运行目录中的四路 ASR ID 交集、`hyp` 和第五路候选 ID 必须完全相同。历史文件仅含此前的 `id` 与 `text`，不得包含任何待评估的 ID。生成器读取 `id` 和 `hyp`，不会向网关发送 ID。

```bash
python -m pip install -r requirements-search.txt
python -m exp.postedit --input "$hyp/$ds.jsonl" --dataset "$ds" \
  --language en --web public --save-public-prior --edition-retry --distinct-excerpts \
  --prior-transcripts "$prior/$ds.jsonl" --context-window prev20 --out-dir "$fifth"
python -m exp.reflect_table2 --run-dir "$run" --dataset "$ds" --llm-dir "$fifth" segments
python -m exp.reflect_public --dataset "$ds" --run-dir "$run" --llm-dir "$fifth" \
  --input "$hyp/$ds.jsonl" --prior-transcripts "$prior/$ds.jsonl" \
  --qwen-dir "$qwen25_7b" --evidence-last --lm-weight 2.5 \
  --read-tau 0.10 --gamma 0.05 --out "$result"
```

- `--save-public-prior` 只保留通过筛查的标题和短摘要供 LM 读取。不开该选项仍能用 `--llm-dir` 接原 Table 2 入口。只有 `exp.postedit` 使用网关密钥。公开模式不适用于敏感语音。切换服务、上下文、过滤方式或刷新实时结果时，请换空目录，已有缓存不会被覆盖。
- 上例使用严格过滤。普通过滤去掉 `--distinct-excerpts`。使用完整数据集时，基准由分段文件的全量 totals 自动确定。只评估子集时可指定 `--base-run-dir "$original_full_run"`，该目录下须有原四路对应语料的全量 segments 文件。无门限对照去掉 `--read-tau` 和 `--gamma`。省略 `--lm-weight` 时使用 0.63。单独的 `exp.reflect_public` 不修改 `exp.reflect_table2` 的模型、门限、基准系统、开发集搜索或默认参数。
- 四轮实测使用既有 24 句实验的配套对齐和历史缓存。集群不能访问公开引擎，研究流程将受限查询包交给联网客户端。客户端只接收短查询与词形前缀，使用和在线入口相同的两个库。网关密钥、整句、历史和参考均不交给联网客户端。四轮直接初稿和工具计划相同，每轮单独形成一条第五路。

## 实验重放

保留先前 24 句实验的数据投影、音频、初稿和请求缓存，复用 [Table 2 环境](../tmp/table2_fifth_env.sh)。私有数据不随仓库发布。以下是各阶段与文件的对应关系。

1. 在生成工作树使用 [基础查询](../tmp/audit_live24.py) 的 `plan`，运行[出处计划](../tmp/audit_live24_sources.py)及[前缀投影](../tmp/audit_live24_anchors.py)。将 `queries.json`、`sources.json` 和 `prefixes.json` 放入单独的联网目录。开始前激活对应环境并将仓库和 `exp/tmp` 加入 `PYTHONPATH`。
2. 联网客户端使用[DDGS 查询脚本](../tmp/audit_live24_search.py)和[正文提取脚本](../tmp/audit_live24_books.py)。每轮用新的输出目录。以下命令中的 `here` 指向仓库的 `exp/tmp`。

```bash
python "$here/audit_live24_search.py" queries.json r1.jsonl
python "$here/audit_live24_search.py" queries.json fallback.jsonl --stage fallback --retry r1.jsonl
python "$here/audit_live24_search.py" sources.json title.jsonl --stage title
python "$here/audit_live24_search.py" sources.json titlefallback.jsonl --stage titlefallback --retry title.jsonl
python "$here/audit_live24_books.py"
```

3. 检索 JSONL 返回实验端，各轮使用[快照脚本](../tmp/audit_live24_snapshot.py)生成并[核对入口](../tmp/audit_live24_replay.py)。各轮目录依次为 `.`、`live2`、`live3`、`fresh4`。严格对照另指定 `filtered1` 至 `filtered4`，加 `--distinct-from` 指向原轮次。实验目录是 `exp/results/table2-fifth/live24`。审计脚本依赖原有 `FIFTH_FORMAT=D` 和 `FIFTH_RUN` 指向的 `verify24`。
4. 用生成的 `needs.json` 执行[版次搜索](../tmp/audit_live24_edition_search.py)和[补充正文](../tmp/audit_live24_edition_books.py)。第四轮两种过滤生成的行号集合相同。先在联网目录执行前两行，将结果 JSONL 放回实验端的 `fresh4`，随后在实验端执行后两行。较早批次的工具缓存按 edition 和 term 拆成两个文件，脚本也兼容这两组记录。

```bash
python "$here/audit_live24_edition_search.py" queries.json editions.jsonl --needed needs.json
python "$here/audit_live24_edition_books.py" . prefixes.json
python "$here/audit_live24_editions.py" fresh4 fresh4 enhanced4
python "$here/audit_live24_editions.py" fresh4 fresh4 enhancedStrict4 --distinct
```

5. GPU 阶段通过 `vc` 使用项目 CUDA 镜像和 5090，不传网关凭据。先[重算同卡基线和五路](../tmp/live24_score.sh)，[分支实验](../tmp/live24_compare.sh)重算两种 LM 和不同 READ。原始轮次由[第二轮](../tmp/live24_repeat.sh)、[严格过滤](../tmp/live24_distinct.sh)、[顺序复核](../tmp/live24_order.sh)和[锁定权重](../tmp/live24_confirm.sh)等脚本重算。[版次重试](../tmp/live24_enhanced.sh)对应前三轮任务 `rdlive24v`。[独立复测](../tmp/live24_locked.sh)对应任务 `rdlive24w`，计算第四轮和全四轮的原门限前缀。每个任务使用不同的标签。重跑时需换成空的输出目录。
6. 只在候选和分数冻结后运行[位置诊断](../tmp/audit_live24_eval.py)、[权重临界点](../tmp/audit_live24_lambda.py)、[留出核查](../tmp/audit_live24_report.py)、[检索核查](../tmp/audit_live24_validate.py)、[跨轮统计](../tmp/audit_live24_summary.py)、[因素对照](../tmp/audit_live24_factors.py)和[门限验证](../tmp/audit_live24_gate.py)。[独立复选脚本](../tmp/audit_live24_replay_paths.py)只需 Python 3.10 以上的标准库和私有分数包。运行 `python audit_live24_replay_paths.py distinct4 --check`，可比对整句及开启门限后的胜出下标。候选选择不读参考和目标表。
