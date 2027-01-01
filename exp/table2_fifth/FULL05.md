# 全量 Table 2 实验

## 条件与边界

| 数据集 | 句数 | 指标 | 本地文库 | 提供给 Flash 和 0.5B 的历史 |
| --- | ---: | --- | --- | --- |
| LS-clean | 2,620 | WER | LibriSpeech 三个训练集 | 同章前 20 句以内 |
| LS-other | 2,939 | WER | 同上 | 同章前 20 句以内 |
| ASRU-test | 16,152 | MER | ASRU 训练集 | 不拼接无可靠先后关系的说话片段 |
| TALCS-test | 15,000 | MER | ASRU 训练集 | 同一录音前 20 句以内 |

历史均取已经冻结的四路融合转写，跳过空行，不递归使用本轮输出。ASRU 和 TALCS 是仓库里对应的两套中英混合语料，MER 以汉字、拉丁词和数字等归一化单位计算。中英文按各自分母分别报告。各方法都保留所有样本。

本次主实验于 2027-01-01 06:10 UTC 固定使用五路、Qwen2-0.5B Base、共享检索前文、160 个词或汉字及 λ=2.5。只在 [24 句开发集](BAYES05.md) 上选过这些设置。07:14 UTC，在看到 LS-clean 的主对照之后，另加只减半检索内容的诊断，对其余三个数据集沿用同一规则。没有重新生成或筛选 Flash 候选。

### 第五路

- 同一条[直接修正提示词](BAYES05.md)用于全部四套。Flash 一次处理一条融合稿和对应历史，网关故障可以重试，成功后不重复采样。输出为空、截断或未通过格式检查时原稿占据第五路，仍参与分段。
- 对至少三个单位的输入，当初稿改词，或当前句中出现训练文档频次不超过 1 的至少六字母单词时，请 Flash 判断是否需要查证。只有受限的公开短查询可以发到 DDGS。英文限定公开作品、地名或术语，中英混合只允许知识术语。客户端再检查长度、字符、隐私和混语类别。重复查询只执行一次。
- 通过筛选的网页片段至多触发一次 Flash 复核。未发出查询、没有可用证据或复核失败时沿用已验证初稿。网页端不接收音频、ID、完整转写、模型密钥或参考。模型没有接收候选清单、当前参考答案或目标词表。
- 与开发集不同，全量没有逐句多组图书检索，也没有原著章节缓存。两个场景使用不同的历史和检索策略，不能把两者的差异单独归因于其中一项。

### 本地检索与复选

- SQLite FTS5 对训练集建立 BM25 索引。英文保留 279,602 篇短文本，混语保留 186,184 篇。仅以四路融合稿构造查询，使用至多四个低频词或汉字二元组。在前 28 条中排除重复片段、包含输入的文本和四个位置中至少三个相同的重合窗口，保留至多五条。没有索引测试集。语料间仍可能有同一篇作品的内容。
- 由相关度较低到较高排列本地证据，最后追加通过筛选的网页证据。所有候选共享同一前文。分段中的语言分为有条件的负对数似然之和。[纯 Bayes 入口](../reflect_bayes05.py)按 `READ + 2.5 × NLL` 逐段最小化，没有门限和长度奖励。0.5B 本身最多接收最近的 4,096 个前文 token。
- `full` 保留历史和检索，不加额外上限。`64/96/128/160/256` 先保留证据末尾，再用剩余预算保留最近的历史。预算按英文词或汉字而非 Qwen token 计算。`half` 保留历史不动，只在归一化的证据中保留末尾一半词或汉字，奇数向上取整。
- `history_last` 把历史放在后面，优先保留最近历史。`no_web` 和 `no_local` 仅移除语言模型前文中的一类材料，Flash 的最终候选不变，因此它们不能测量整个联网纠错流程的净效果。
- `official` 为归档的 Table 2 四路结果。`baseline` 是本轮同型号 GPU 复算的原规则四路，`guard5` 是沿用原规则的五路对照。二者使用 guard6，参数为 0.63 和 4.5。`four` 是同一 0.5B、同一 160 前文和纯 Bayes 公式的四路。加第五路会重做分段。`edited` 是 Flash 作为第五路交付的单独转写。
- 主结果和所有裁剪对照的候选与声学代价相同，按整句归一化后统计错误。区间用固定种子 20270101 做 10,000 次配对重抽。LS 按章节、TALCS 按录音、ASRU 按句分组。区间描述各自的配对差值，不作多重比较校正。
- 只有预测冻结后的离线评测读取参考。对英文，数字和缩写可能跨段合并，故理论最少错误按完整拼接后归一化计算。混语按可分解的单位做动态规划。该下界不能在实际解码中使用。

## 复现顺序

完整流程依赖 Table 2 原有的四路归档、模型、训练集、测试音频以及评测依赖。脚本按仓库现有 worktree 布局寻找这些只读输入。[环境脚本](../tmp/table2_fifth_env.sh) 中的 `FIFTH_RUN` 指向本地实验目录。保留已有的 `base`、`verify24` 和开发集缓存。另建空的 `full05`，按以下顺序运行。模型服务的密钥只放在生成端环境变量中，客户端及 GPU 作业不需要密钥。

```bash
here="$PWD/exp/tmp"
source "$here/table2_fifth_env.sh"
cd "$FIFTH"
export FULL05="$FIFTH_RUN/full05"
export PYTHONPATH="$FIFTH:$here:$FIFTH_RUN/verify24/testdeps:$PYTHONPATH"
umask 077
mkdir -p "$FULL05"/{input,draft,prior,term,web,final,acoustic,run,log,report}
"$PY" "$here/audit_full05_draft.py" project
"$PY" "$here/audit_full05_index.py" ls
"$PY" "$here/audit_full05_index.py" mixed
"$PY" "$here/audit_full05_draft.py" generate
"$PY" "$here/audit_full05_plan.py" LS-clean LS-other ASRU-test TALCS-test
"$PY" "$here/audit_full05_queries.py" 1 LS-clean LS-other
"$PY" "$here/audit_full05_queries.py" 2 ASRU-test TALCS-test
```

在具备检索依赖、可访问公开搜索服务的客户端，使用相同版本的仓库和 `requirements-search.txt`。只传 `terms*.jsonl` 和结果 `hits*.jsonl`，不要传输入目录。示例用两批，实测按已落盘的请求增量分批，先前已查询的词复用同一份结果。

```bash
python -m exp.tmp.audit_full05_search terms1.jsonl hits1.jsonl
python -m exp.tmp.audit_full05_search terms2.jsonl hits2.jsonl --terms-only
```

将返回文件放回 `$FULL05/web`，在生成端运行 `"$PY" "$here/audit_full05_freeze.py" LS-clean LS-other ASRU-test TALCS-test`。仅验证公开证据时需要网关。之后所有评分和复核均离线，可保留 `final` 并更改 LM 上下文而不重复请求。

GPU 计算通过 `vc submit` 启动 [full05_job.sh](../tmp/full05_job.sh)。每个作业使用一张 RTX 5090，镜像中使用仓库的 PyTorch 环境。每个 tag 必须唯一。每个数据集的完整顺序如下。

1. `read $ds $rank $parts` 读音频并对齐，`rank` 从 0 到 `parts-1`。
2. `score $ds $rank $parts` 使用相同分片。重放原规则并同时计算纯 Bayes 主对照。
3. `replay $ds` 将完整分段送回正式入口，逐个验证上下文哈希、分段、NLL、选择及复选文本。
4. `replay --halve-retrieval $ds` 调用同一入口运行检索减半的补充对照。它只依赖完整的声学分段。
5. 模型输出完成后，在同一离线环境依次运行以下评测，最后在四套齐备后运行一次总核查。

```bash
for ds in LS-clean LS-other ASRU-test TALCS-test; do
  "$PY" "$here/audit_full05_eval.py" "$ds"
  "$PY" "$here/audit_full05_context.py" "$ds"
done
"$PY" "$here/audit_full05_overlap.py" LS-clean LS-other
"$PY" "$here/audit_full05_export.py"
```

[评测](../tmp/audit_full05_eval.py) 和 [总表核查](../tmp/audit_full05_report.py) 分开统计分母、编辑操作、全对句数、差值与预测摘要。[位置核查](../tmp/audit_full05_overlap.py) 固定其余分段，对入选片段做单段替换以解释 READ 和 LM 的作用。私有导出包含逐句错数，网页快照、音频、完整候选和访问凭据不随代码发布。
