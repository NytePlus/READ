# DeepSeek 单句提示调试

使用[上轮 24 句的最近 20 句真实前文](CONTEXT24.md)，只改变 DeepSeek 的系统提示。**最佳整组命中为 18/25（72%），较上轮多 4 处，仍有 7 处未命中。** 最佳提示编号 `p53`，含标点共 37 字。

> 根据前文回忆英文原著，纠正人名药名等同音异拼错误，只给当前原句，其他照抄。

## 整组对比

第 21 句含两个目标，24 句共覆盖 13 个目标拼写、25 个位置。目标准确率只看对应位置，WER 统计全部 643 个参考词。下面只列部分配置，对应原始回复和解析后的命中数相同，均无回退。

| 提示 | 命中 / 25 | 覆盖词种 / 13 | 新修对 | 由对变错 | 词错数 | WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上轮 `prev20` | 14 | 10 | — | — | 23 | 3.5770% |
| `p10` | 17 | 12 | 3 | 0 | 23 | 3.5770% |
| `p34` | 12 | 8 | 4 | 6 | 28 | 4.3546% |
| `p44` | 18 | 12 | 4 | 0 | 24 | 3.7325% |
| `p46` | 17 | 11 | 4 | 1 | 26 | 4.0435% |
| **`p53`** | **18** | **12** | **4** | **0** | **21** | **3.2659%** |

- 相对 `p44`，`p53` 只在末尾增加“其他照抄”，目标命中相同，全文少 3 个词错。相对上轮，`p53` 保留全部 14 处原有命中。目标之外仍有误改，全文净少 2 错。
- 第 11、12 句的四路输入已经拼对 Wylder。其余 5 处输入为 Wilder，`p53` 均未纠正。不能把同一个词在某处命中当作每次都能纠正。
- 选参和报告都使用这 24 句。最佳值反映这组数据上的调试表现，尚未在新数据上验证。生产默认提示没有变更，未执行复选或重跑 Llama。

## 上轮漏掉的 11 处

按实际单词列出，忽略大小写，保留拼写差异。最后一列是 56 条新提示各自单次原始回复写出目标的频次，用来检查提示敏感性，不用于投票或合成答案。全文、前文、原始回复和参考在受控导出文件中。

| 句序 | 输入词 | 上轮输出 | 数据集参考 | `p53` 输出 | 写出目标 / 56 |
| ---: | --- | --- | --- | --- | ---: |
| 1 | mingos | Mingos | Mingoes | Mingos | 3 |
| 8 | wilder | Wilder | Wylder | Wilder | 0 |
| 9 | Wilder | Wilder | Wylder | Wilder | 2 |
| 10 | Wilder | Wilder | Wylder | Wilder | 5 |
| 13 | Epimorphine | Epimorphine | apomorphine | **Apomorphine** | 11 |
| 15 | shardouris | Sargon | Sharduris | **Sharduris** | 22 |
| 16 | shadurris | Sarduri | Sharduris | Shadurris | 0 |
| 17 | shardouris | Sarduris | Sharduris | **Sharduris** | 15 |
| 18 | wilder | Wilder | Wylder | Wilder | 0 |
| 19 | Wilder | Wilder | Wylder | Wilder | 0 |
| 23 | apomorphin | Apomorphin | apomorphine | **apomorphine** | 44 |

第 8、16、18、19 句在 56 条新提示下都没有写出参考拼法。第 18 句没有可用前文。第 16、17 句按数据集中的 Sharduris 计分，未把 Sarduri 或 Sarduris 作为等价拼写。这里评价转写复原，不能据此断定模型能否辨认历史人物。

## 控制条件

- [全部新提示](context24-prompts.json)分 7 批测试。前两批 `p01–p18` 对比原著回忆、近音误写、专业词与旧版拼写。`p19–p26` 围绕 `p10` 修改保真要求。`p27–p34` 试验罕见拼写，`p35–p42` 比较与原著回忆结合的效果，`p43–p50` 比较格式和领域提示，`p51–p56` 检验能否降低 `p44` 的额外词错。
- 每条不超过 40 字符，整组共用一条。每句一次独立生成。固定原始 user 转写、assistant 人工历史和全部解码参数，不提供候选、当前参考、目标词表或其他评测句。保留上次的 24 条基线输出，新增 1,344 次网关调用。思必驰 `deepseek-flash` 实返 `deepseek-v4.1-flash-1214`，温度 0，关闭思考和联网，输出上限 384 token。
- 先检查每个模型请求的完整消息摘要和响应，再离线读取参考。按解析后目标命中数降序、全文词错数升序、回退次数升序、提示长度和编号排序。同时独立统计原始回复，按原始回复单独排序仍是 `p53` 最优。只有 `p19`、`p30` 的第 3 句在原始回复中写出目标但因多行文本回退。第 10 句的输出多插了 had，逐字核对表保留实际出现的姓氏，位置评分使用原有的编辑距离对齐。
- [分组汇总](prompt24-summary.csv)中 `hits` 是解析后命中，`raw_hits` 是原始输出对齐命中，`mentions` 统计原始输出中完整目标写法出现的次数。另提供[逐词命中](prompt24-hits.csv)和[逐句词错](prompt24-errors.csv)。`number` 从 1 开始，`pos` 是从 0 开始的参考词下标。

## 在集群复核

先完成[前文对照](CONTEXT24.md)，保留 `context24/prior`、`context24/deepseek-prev20` 和冻结输入。以下命令从仓库根目录开始。离线检查无需模型或 API，生成命令仅在有权发送这批转写且允许消耗配额时执行。

```bash
set +x
umask 077
here="$PWD/exp/tmp"
source "$here/table2_fifth_env.sh"
out="$FIFTH_RUN"
export FIFTH_FORMAT=D FIFTH_RUN="$out/context24-prompts"
mkdir -p "$FIFTH_RUN"
if [[ ! -e "$FIFTH_RUN/prior" ]]; then ln -s "$out/context24/prior" "$FIFTH_RUN/prior"; fi
test "$FIFTH_RUN/prior" -ef "$out/context24/prior"
keys=(p{01..56})
(
    unset GUXIAOYU_AISPEECH_AIP_KEY
    python3 -IBS "$here/audit_prompt24_generate.py" --check "${keys[@]}"
)
```

仅生成最佳组时使用 `keys=(p53)`。重新运行会先核对已有记录，只提交缺失的请求。已有完整记录时直接跳过生成命令。

```bash
(
    export GUXIAOYU_AISPEECH_AIP_KEY
    python3 -IBSu "$here/audit_prompt24_generate.py" "${keys[@]}"
)
```

以下为离线评分。单独选择部分提示会重写报告目录，原始回复文件保持不变。导出完整逐句核查页需要先对全部 56 条提示评分。

```bash
unset GUXIAOYU_AISPEECH_AIP_KEY
"$PY" -Bu "$here/audit_prompt24_report.py" "${keys[@]}"
if [[ ${#keys[@]} -eq 56 ]]; then
    python3 -IBS "$here/audit_prompt24_preview.py"
fi
```

`review/table2_prompt24.html` 可按上轮未命中、本轮未命中、本轮修对或全部句子筛选。相邻的 CSV 和 ZIP 含原始数据，只在受控环境中使用。
