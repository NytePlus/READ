# DeepSeek 通用转写纠错提示对照

> 结合前文和世界知识纠正转写中的同音或近音错误，只输出修正后的当前句。

这条 34 字的提示 `g11` 只指定同音或近音纠错任务，不指定语言、文本出处或词类。在之前的 24 句中，13 种目标写法共出现 25 次，第 21 句有两个目标。用[38 条通用提示](context24-generic.json)分别生成 24 句，按目标命中最多、全文词错最少选择整组输出。旧提示 [`p53`](PROMPT24.md) 单列为对照。

| 提示 | 改动 | 目标命中 / 25 | 至少一次命中 / 13 | 全文词错 / 643 | WER |
| --- | --- | ---: | ---: | ---: | ---: |
| `p53` | 上轮，含来源与词类 | 18 | 12 | 21 | 3.2659% |
| `g01` | 直接去掉来源与词类 | 11 | 7 | 26 | 4.0435% |
| `g07` | 前文、同音与近音 | 15 | 11 | 24 | 3.7325% |
| **`g11`** | **给 `g07` 加上“和世界知识”** | **16** | **12** | **21** | **3.2659%** |
| `g22` | 给 `g11` 加上“其他照抄” | 16 | 12 | 24 | 3.7325% |
| `g34` | 强调恢复准确拼写 | 16 | 12 | 23 | 3.5770% |

- `g07` 到 `g11` 唯一新增的目标命中是第 4 句的 Quinson。这个对照只说明该组输入的变化。用同一批数据调提示和报告效果，无法据此推断其他语料上的收益。
- 比起 `p53`，`g11` 在第 15 句把 Sharduris 写为 Sargon，第 23 句把 apomorphine 写为 Apomorphin。第 8、16、17 句的全文词错数分别变化 −2、+1、−1，因此两组总词错相同。两组都没有格式回退。
- `g11` 漏掉的另外 7 处是第 1 句的 Mingoes，第 8、9、10、18、19 句的 Wylder 和第 16 句的 Sharduris。这 7 处和第 15 句在 38 组原始回复里均未出现参考拼写。第 23 句有 4 组写对。按数据集拼写评分，不能从拼写错误断言模型缺少相关知识。

## 实验条件

直接看纠错稿，不跑复选。固定同一份四路转写和[数据集前文](CONTEXT24.md)，每句使用同段可用的最近至多 20 句人工历史，排除这 24 句。系统消息只有一条短指令，前文放在可选的 assistant 消息，当前句单独放在 user 消息。不同组只改系统指令，不附当前参考、目标词表或候选答案，不投票、不逐句挑选输出。

分四批试验指令措辞，编号为 `g01–g10`、`g11–g20`、`g21–g30` 和 `g31–g38`。每条指令至多 40 字符，含标点。使用思必驰 `deepseek-flash`，返回模型为 `deepseek-v4.1-flash-1214`。温度 0，关闭思考和联网，输出上限 384 token。每个组合只生成一次，新调用 912 次。复用 `p53` 的 24 条冻结回复。

评分前校验请求与已保存的消息摘要，评分时才读取当前句参考。[汇总](generic24-summary.csv)按解析后命中数降序，再按全文词错、回退数、指令长度和编号升序排列。对照行不参与通用组选择。[逐词命中](generic24-hits.csv)中的 `hit` 和 `raw_hit` 看解析后与原始回复的词对齐，`in_reply` 看原始回复中是否出现完整目标写法。[逐句词错](generic24-errors.csv)给出原始与解析后两种计数。句子编号从 1 开始，参考词位置从 0 开始。

## 在集群复核

在仓库根目录操作。先保留[上轮](PROMPT24.md)的冻结输入、`context24/prior` 与 `context24-prompts/deepseek-p53`。以下命令只检查输入。

```bash
set +x
umask 077
here="$PWD/exp/tmp"
source "$here/table2_fifth_env.sh"
out="$FIFTH_RUN"
export FIFTH_FORMAT=D FIFTH_RUN="$out/context24-generic"
mkdir -p "$FIFTH_RUN"
if [[ ! -e "$FIFTH_RUN/prior" ]]; then ln -s "$out/context24/prior" "$FIFTH_RUN/prior"; fi
test "$FIFTH_RUN/prior" -ef "$out/context24/prior"
keys=(g{01..38})
(
    unset GUXIAOYU_AISPEECH_AIP_KEY
    python3 -IBS "$here/audit_prompt24_generate.py" --check "${keys[@]}"
)
```

已有完整回复时跳过生成。以下命令会向网关提交缺失的请求并消耗配额。只测所选新提示可先设 `keys=(g11)`。

```bash
(
    export GUXIAOYU_AISPEECH_AIP_KEY
    python3 -IBSu "$here/audit_prompt24_generate.py" "${keys[@]}"
)
```

离线评分会按所选组重写报告目录，保留原始回复。完整核查页需要 38 组结果。导出的 HTML、CSV 和 ZIP 包含转写与前文，只在受控环境中使用。

```bash
unset GUXIAOYU_AISPEECH_AIP_KEY
"$PY" -Bu "$here/audit_prompt24_report.py" "${keys[@]}"
if [[ ${#keys[@]} -eq 38 ]]; then
    python3 -IBS "$here/audit_prompt24_preview.py"
fi
```
