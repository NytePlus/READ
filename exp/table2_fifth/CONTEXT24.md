# Table 2 的 24 句前文实验

只用 DeepSeek 选前文，再用完全相同的消息复测 Llama。**在四路原来识别错的 20 个目标位置中，DeepSeek 在回复中写对了 9 个，Llama 写对了 4 个。** 相同的五路复选最终分别保留 3 个和 2 个。两者差距在复选后缩小。

## 给模型看了什么

固定使用[单句提示 cn18](SHORT24.md)，含标点共 32 字。

> 按语境和世界知识校正听错的人名、地名、术语，只输出修正后的原文。

1. `system` 只含上述提示。最后的 `user` 只含待校正句的四路融合转写。有前文时，中间加一条 `assistant` 消息，原样放入数据集里更早的人工转写，每句一行。这是已完成的前文，没有示例问答。没有前文就省略这条消息。
2. 沿用数据集的前文规则，LibriSpeech 按同一说话人、同一章节分组，SPGI 按同一通话分组。按数值序号排序，只取当前句之前的记录。额外剔除所有 24 个评测 ID，即使其中一句出现在另一句之前也不使用。没有把先前 ASR、模型输出、当前或后续句的参考、词表、ID 或候选列表发给模型。
3. [提取脚本](../tmp/audit_context24.py)校验数据清单摘要后，按 ID 先排除评测句，再提取 214 条去重前文，分布为 81、104、29 条。对照已屏蔽评测句的 `build_contexts`，24 句的完整前文均一致。22 句有前文，2 句无前文。全部生成后核查，214 条中没有出现 13 项的完整规范化写法。这里的前文是数据集提供的人工历史，在拿不到人工历史的线上环境需要另测。
4. 关闭联网。思必驰 `deepseek-flash` 实返 `deepseek-v4.1-flash-1214`，关闭思考，温度为 0。本地 Meta-Llama-3-8B-Instruct 使用 BF16 和贪心解码，输出上限均为 384 token。两模型的 24 对消息摘要逐条相同。保留原有解析、回退规则、复选历史与参数。每个配置每句只计一次输出，无投票或逐句择优。

第 21 句的实际输入和结果如下。前文放在独立消息中，表中省略。

| 步骤 | 文本 |
| --- | --- |
| 当前句 | the dumas and zamstovs were dropped. |
| DeepSeek 无前文 | The Dumas and Zamyatins were dropped. |
| DeepSeek 最近 20 句 | The Dumas and zemstvos were dropped. |
| 加入纠错稿后的五路 | the dumas and zamstovs were dropped. |

## 分开衡量模型与复选

24 句由 LS-clean 12 句、LS-other 10 句和 SPGI-val 2 句组成，共 643 个参考词。13 个目标拼写共出现 25 次，其中 `dumas` 和 `zemstvos` 在第 21 句同时出现。四路和原稿五路均为 5/25，32 个词错，WER 为 4.9767%。表中“原错写对”只计四路融合原来错的 20 处。纠错稿指经过解析后实际送去复选的第 5 路，全文 WER 也包括目标以外的词。

| 模型 | 前文 | 原错写对 / 20 | 回退句数 | 纠错稿 / 25 | 纠错稿词错及 WER | 五路 / 25 | 五路词错及 WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek | 无 | 6 | 0 | 11 | 29 · 4.5101% | 8 | 28 · 4.3546% |
| DeepSeek | 最近 20 句 | **9** | 0 | **14** | **23 · 3.5770%** | **8** | **28 · 4.3546%** |
| Llama 3 8B | 无 | 3 | 3 | 4 | 50 · 7.7760% | 6 | 30 · 4.6656% |
| Llama 3 8B | 最近 20 句，锁定后复测 | 4 | 9 | 6 | 53 · 8.2426% | 7 | 29 · 4.5101% |

- 对 20 处先检查原始回复有没有写出目标，再核对它确实用于纠正原句。加前文后两者都写对 2 处，只有 DeepSeek 写对 7 处，只有 Llama 写对 2 处，其余 9 处均未写对。Llama 的 `Mingoes` 和诗人 `Horace` 在修订句中写对，因附带说明被解析器回退，仍计入 4 处。9 次回退中有 7 次附带说明、2 次截断。Llama 实际候选修对 2 处，另改错 1 处。DeepSeek 实际候选修对 9 处，未改错原先正确的 5 处。
- 4 个原始 ASR 都没写对的 6 处中，DeepSeek 从无前文的 0/6 提到 2/6，分别是 `zemstvos` 和品牌 Horace Mann 中的 `Horace`。Llama 为 0/6。五路只保留了品牌名。相较未加前文，DeepSeek 纠错稿新命中 Quinson、Rufus、zemstvos 和品牌中的 Horace，丢失一处 apomorphine。五路则用品牌名换掉了这处 apomorphine，总命中和词错均未改善。
- 按音频参考的实际拼写计分，含 `sharduris`。剔除作家 Dumas、普通人名 Horace 和品牌中的 Horace 三处同形异义后，带前文的原错写对为 8/19 和 4/19，纠错稿为 11/22 和 4/22，五路均为 5/22。
- 这 24 句用于选择提示和前文，且含重复词。模型还在训练、推理后端和遵循指令上有差异。这批结果能比较指定条件下的纠错能力，不能单独证明参数规模对知识的因果影响，也不能估算完整测试集收益。

## 哪些修正被复选淘汰

保持[无偏 REFLECT 与 guard6](REPRODUCE.md)，λ = 0.63，b = 4.5。锁定后 DeepSeek 修对的 9 处，最终保留 Treddleston、Invalides 和品牌中的 Horace。其余 6 处见下表。各项均为同一片段上纠错稿减胜者的代价，越低越好。长度和重复惩罚的差均为零。

| 目标 | 第五路排名 | 胜者 | 声学差 | 加权语言差 | 总差 |
| --- | ---: | --- | ---: | ---: | ---: |
| Abbé Conti | 5 | large-v3 | +11.830 | +3.960 | +15.791 |
| Quinson | 2 | medium | +4.545 | +2.033 | +6.578 |
| Rufus | 3 | medium | +10.417 | −1.427 | +8.990 |
| Horace（诗人） | 2 | nemo | +13.219 | −6.364 | +6.855 |
| Peppino | 5 | medium | +2.140 | +0.504 | +2.645 |
| zemstvos | 4 | omni | +21.491 | −6.815 | +14.675 |

六处声学代价均偏高，三处有语言分优势。分数对应整个对齐片段，其中可能还有其他文本差异。这里没有用参考修改复选权重。

## 选择与复核

先有 5 个前文配置的双模型初测，后续 8 个只跑 DeepSeek。[选择脚本](../tmp/audit_context24_report.py)只读取 DeepSeek 生成结果，按纠错稿命中多、词错少、回退少、前文字符少、配置名依次排序。参考和词表只参与离线评估。最近 20 句和完整前文同为 14/25、23 错、零回退，前者累计 28,118 字符，后者 30,123 字符，故锁定 `prev20`。只有这一个配置进入复测。五路和 Llama 分数均未用于前文选择。

- `prevN` 取最近 N 句。`full` 按行使用全部前文，`paragraph` 用空格连接。`edges` 取头尾各 3 句且不重复。`related`、`related3`、`related8` 用未纠错的当前句在该句可用前文中按 BM25 取 5、3、8 句，再还原时序。`none` 复用已验证的无前文结果。
- DeepSeek 的 13 × 24 条结果按相同模型、句子 ID 和完整消息摘要复用，共 200 个不同请求，其中 24 个来自无前文缓存，新增 176 次调用。锁定后在独立目录重新生成 24 条 Llama 回复，统一以复测为准。与初测相比，6 条原始回复和 2 条实际候选有变化，纠错稿总词错从 54 到 53，24 条最终五路文本全相同。
- 每次复选均逐句核对四路和原稿五路的分段、文本和分数。312 条 DeepSeek 结果经生产代码离线重放，消息和实际候选一致。通过 `vc` 和原镜像另跑 READ 与 REFLECT 的实际入口，验证 24 句、39 个分歧片段。这个接口测试独立于上表的固定参数复选。

[配置汇总](context24-summary.csv) · [选择次序](context24-selection.csv) · [逐句计数](context24-errors.csv) · [目标位置](context24-mentions.csv) · [修正片段分数](context24-repairs.csv) · [Llama 两次差异](context24-confirmation.csv)

`number` 是 1 起始的固定句序，`pos` 和 `segment` 从 0 起。`any4` 指至少一个原始 ASR 正确，`four` 指四路融合正确。`in_reply` 仅表示完整目标词在规范化回复中出现，可能出现在引述或否定中，不能当作全回复准确率。`reply_on_misses` 只计四路错误位置上的出现次数，表中两模型的无前文和最近 20 句还核对了回复语义。`repaired` 和 `damaged` 按解析后候选和四路的实际位置对齐计算。

## 使用与重放

生产入口不会自动加载数据集或发送历史。需要前文时，传入另一个只包含 `id` 和 `text` 的 JSONL，确保不含评测 ID。此时默认使用最近 20 句，可显式改用其他策略。每个历史文件只包含对应数据集内可用的前文，不能直接传入完整的评测清单。未提供历史文件时，保持原有的单句请求。

```bash
python -m exp.postedit --input "$draft/$ds.jsonl" --dataset "$ds" --language en \
    --out-dir "$llm" --prior-transcripts "$prior/$ds.jsonl" --context-window prev20
```

以下步骤重放 24 句对照，沿用[短提示环境和控制组](SHORT24.md)。从仓库根目录开始，设置相同的 `FIFTH_IMAGE`、本地 Llama 快照和原四路缓存。需要 `deepseek24plain/control/queries.jsonl`、4090 控制分数、原数据集和 24 句的 `cn18` 缓存。使用独立实验目录，保留已有的生成结果和选择记录。

```bash
set +x
umask 077
here="$PWD/exp/tmp"
source "$here/table2_fifth_env.sh"
out="$FIFTH_RUN"
trial="$out/context24"
confirm="$out/context24-confirm"
export FIFTH_RUN="$trial" FIFTH_FORMAT=D
pilot=(none prev5 prev20 full related)
extra=(prev1 prev3 prev8 prev12 related3 related8 edges paragraph)
mkdir -p "$trial/logs"
(
    unset GUXIAOYU_AISPEECH_AIP_KEY
    python3 -IBS "$here/audit_context24.py"
)
```

仅下一段调用思必驰网关，将获准的当前句和前文提交给模型并消耗额度。密钥只在授权的 API 会话内导出。无密钥的离线程序在全部 DeepSeek 输出落盘后冻结配置。

```bash
(
    export GUXIAOYU_AISPEECH_AIP_KEY
    python3 -IBSu "$here/audit_short24.py" deepseek "${pilot[@]}" "${extra[@]}"
)
unset GUXIAOYU_AISPEECH_AIP_KEY
"$PY" -Bu "$here/audit_context24_report.py" select
winner=$(python3 -IBS -c 'import json,sys;print(json.load(open(sys.argv[1]))["winner"])' "$trial/selection.json")
mkdir -p "$confirm"
if [[ ! -e "$confirm/prior" ]]; then ln -s "$trial/prior" "$confirm/prior"; fi
test "$confirm/prior" -ef "$trial/prior"
```

为复核旧初测和锁定后复测，下面在同一型号 GPU 上依次运行两组 Llama。两组输出放在不同目录。已完成的行会按 ID 和完整消息摘要续用，全新复测需要空的确认目录。实际实验的前 5 组初测先于锁定，复测在锁定后单独启动。

```bash
job='set -euo pipefail
umask 077
here="$1"
trial="$2"
confirm="$3"
winner="$4"
source "$here/table2_fifth_env.sh"
unset GUXIAOYU_AISPEECH_AIP_KEY
export FIFTH_FORMAT=D FIFTH_RUN="$trial" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pilot=(none prev5 prev20 full related)
extra=(prev1 prev3 prev8 prev12 related3 related8 edges paragraph)
(unset PYTHONPATH; python -Bu "$here/audit_short24.py" llama "${pilot[@]}")
"$PY" -Bu "$here/audit_short24_score.py" "${pilot[@]}"
"$PY" -Bu "$here/audit_short24_score.py" --only deepseek "${extra[@]}"
export FIFTH_RUN="$confirm"
(unset PYTHONPATH; python -Bu "$here/audit_short24.py" llama --fresh-llama "$winner")
"$PY" -Bu "$here/audit_short24_score.py" --only llama "$winner"'
printf -v cmd '%q ' env "R=$R" "W=$W" "E=$E" "X=$X" "PY=$PY" \
    "FIFTH_LLM=$FIFTH_LLM" "FIFTH_RUN=$trial" "FIFTH_FORMAT=D" \
    bash -c "$job" _ "$here" "$trial" "$confirm" "$winner"
vc submit -t pytorch -n 1 -p pdgpu-4090 -i "$FIFTH_IMAGE" -j t2-ctx24-replay \
    -g 1 -c 6 -m 32Gi --nopassenv --cmd "$cmd"
```

待任务成功后，在原来的离线会话中执行以下命令。报告会验证锁定记录并且使用确认目录中的 Llama 回复。前文、回复、参考文本和逐段候选只在受控环境中保存。

```bash
"$PY" -Bu "$here/audit_short24.py" export "${pilot[@]}" "${extra[@]}"
"$PY" -Bu "$here/audit_context24_report.py" report
```
