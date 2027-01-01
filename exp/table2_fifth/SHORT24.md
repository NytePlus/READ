# Table 2 单句短提示复测

当前默认提示采用 `cn18`，共 32 个字符，标点计入长度。

> 按语境和世界知识校正听错的人名、地名、术语，只输出修正后的原文。

**同一提示下，DeepSeek 五路比 Llama 少 2 个词错，多命中 2 个目标位置。** 跟这次所有短提示中 Llama 的最佳结果相比，DeepSeek 仍少 1 个词错，多命中 1 个位置。这是同一批 24 句上的调试结果。一个词错相当于 0.1555 个 WER 百分点，尚无独立测试集支持稳定领先的结论。

| 提示 | 后编辑模型 | 纠错稿词错 | 纠错稿命中 | 五路词错 | 五路 WER | 五路命中 | 解析回退 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 四路原稿作为第五路 | 无 | 32 | 5 | 32 | 4.9767% | 5 | — |
| 上一版单句 `original` | DeepSeek | 34 | 11 | 29 | 4.5101% | 8 | 0 |
| 上一版单句 `original` | Llama | 32 | 6 | 32 | 4.9767% | 5 | 23 |
| `cn18` | **DeepSeek** | **29** | **11** | **28** | **4.3546%** | **8** | **0** |
| `cn18` | Llama | 50 | 4 | 30 | 4.6656% | 6 | 3 |
| `cn9`（并列最佳） | Llama | 34 | 6 | 29 | 4.5101% | 7 | 8 |

同样的 24 句合计 643 个参考词，包含 13 组词项的 25 个位置。四路与追加未修改原稿的五路均为 32 错、5/25。纠错稿列用现有解析器处理后实际送入第五路的文本。上一版单句下 Llama 有 22 句带解释等包装、1 句扩写过长，均按既有规则回退到原转写。

## 改对了什么

`cn18` 下 DeepSeek 有 13 句产生有效编辑，其余 11 句规范化后不变。24 句均正常结束。最终少错的 4 句各减少 1 错，其余 20 句错数不变。下表中的“代价差”是同一个片段上第五路代价减去胜出代价，越低越好。数字显示到小数点后 4 位。

| 句子编号 | 四路 | DeepSeek 纠错稿 | 五路 | 第五路排名 | 代价差 |
| ---: | --- | --- | --- | --- | ---: |
| 2 | Treadleston | Treddleston | Treddleston | 1 | 0 |
| 3 | Abbey Conti | Abbé Conti | Abbey Conti | 5 | 15.7907 |
| 6 | horrence | Horace | horrence | 2 | 1.9658 |
| 14 | invalide | Invalides | Invalides | 1 | 0 |
| 20 | Pepino | Peppino | Pepino | 5 | 1.6983 |
| 23 | apomorphin | apomorphine | apomorphine | 1 | 0 |

第 20 句的另一个片段把 `Coliseum` 改成了与参考一致的 `Colosseum`，因此减少 1 个词错，但这个词不在目标表中。原始四个 ASR 都没有识别对的 6 个目标位置，在该配置下仍为 0/6。新增 3 个目标都曾出现在至少一路原始 ASR 里，且这三处实际胜出的都是第五路。

词项判定沿用原表，按参考位置做词级对齐，`abbe conti` 的两个词必须同时连续匹配。参考中的王名是 `sharduris`。25 处包含 3 处同拼写异义，剔除后同一提示下，四路为 3/22，DeepSeek 五路为 6/22，Llama 五路为 4/22。

## 提示选择与可核查数据

- 原样保留上一版 99 字符英文提示作为对照。另测 29 条单句短提示，按 Unicode 字符计数，空格和标点在内均不超过 40。所有提示分别在两个模型上运行整批 24 句。共 1,440 份有效返回，包括触发解析回退的回复。两次网关请求失败只补缺失行。
- 选用固定的全局提示，比较五路 WER、目标命中和转写完整性。DeepSeek 的 `cn5` 和 `cn18` 同为 28 错、8/25，前者有 4 句夹带或转成中文，纠错稿达 105 错。`cn18` 没有这种情况。Llama 的 `cn1`、`cn9`、`cn13` 均为 29 错、7/25。若只看直接纠错稿，DeepSeek 的 `en2` 最多命中 12/25，但有 37 个词错。
- 逐条比较 29 条短提示，DeepSeek 五路少错 10 次、持平 13 次、多错 6 次。目标词命中领先 15 次、持平 10 次、落后 4 次。没有逐句拼接不同提示的结果，没有投票。
- 思必驰 `deepseek-flash` 实返 `deepseek-v4.1-flash-1214`，温度为 0，关闭思考和检索。Meta-Llama-3-8B-Instruct 用归档的 BF16 贪心生成。两者输出上限均为 384 token。每次只提供系统提示和同一句冻结的四路融合文本，不传参考、目标词、录音、历史或备选列表。未更改解码、解析或评分规则。
- 沿用无偏 REFLECT 的固定参数 λ = 0.63、b = 4.5 和 guard6，通过 `vc` 向 RTX 4090 提交镜像任务。每句、每组的四路和原稿五路分段及分数均与历史同卡型控制组逐项相等。仅当同一句、同一历史、同一四路输入和完全相同的候选文本同时满足时，才在同一批内复用声学和语言分数。
- 720 份 DeepSeek 回复均另经生产候选构建和解析代码校验。所选 24 个请求与默认入口请求指纹一致。实际 READ 和 REFLECT 入口另做离线集成验证，三组共 24 句、41 个分歧片段通过。这一步用来验证接口，表中 WER 来自原实验的固定评分器。这组对照不启用 `search_web`，也不评估时效性检索。

[全部提示](short24.json) · [60 组汇总](short24-summary.csv) · [1,440 组逐句结果](short24-errors.csv) · [1,500 组逐词位置](short24-hits.csv)

## 在集群复现

沿用 [24 句历史实验](DEEPSEEK.md) 的模型、镜像和四路缓存。先运行其中的 `prepare`，得到 `deepseek24plain/control/queries.jsonl`，保留同一卡型下的 Llama 历史评分供逐句核验。控制文件默认取自 `paired-4090/llama24/score`，也可位于 `llama24/score`。下例只跑选定的一条提示。若要重放所有提示，可在有相应额度授权时改用 `short24.json` 中的全部键。

```bash
set +x
umask 077
here="$PWD/exp/tmp"
source "$here/table2_fifth_env.sh"
out="$FIFTH_RUN"
trial="$out/tune24"
mkdir -p "$trial/logs"
keys=(cn18)
(
    export FIFTH_FORMAT=C FIFTH_RUN="$trial" GUXIAOYU_AISPEECH_AIP_KEY
    python3 -IBSu "$here/audit_short24.py" deepseek "${keys[@]}"
)
unset GUXIAOYU_AISPEECH_AIP_KEY
```

上一步会经网关提交当前转写并消耗 API 额度。输入文件校验失败会中止，已保存的回复按消息摘要和句子 ID 校验。仅在上一步完整返回后再启动 GPU 任务。若因网络错误缺行，重跑同一命令只请求未保存的行。

```bash
job='set -euo pipefail
umask 077
here="$1"
trial="$2"
shift 2
source "$here/table2_fifth_env.sh"
export FIFTH_FORMAT=C FIFTH_RUN="$trial" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset GUXIAOYU_AISPEECH_AIP_KEY
(unset PYTHONPATH; python -Bu "$here/audit_short24.py" llama "$@")
"$PY" -Bu "$here/audit_short24_score.py" "$@"'
printf -v cmd '%q ' env "R=$R" "W=$W" "E=$E" "X=$X" "PY=$PY" \
    "FIFTH_LLM=$FIFTH_LLM" "FIFTH_RUN=$trial" "FIFTH_FORMAT=C" \
    bash -c "$job" _ "$here" "$trial" "${keys[@]}"
vc submit -t pytorch -n 1 -p pdgpu-4090 -i "$FIFTH_IMAGE" -j t2-short-pair \
    -g 1 -c 6 -m 32Gi --nopassenv --cmd "$cmd"
```

作业成功后执行离线核验。导出过程复用 `exp.postedit.candidate` 和 `eval.postedit.load_candidates`，逐行检查候选与评分输入一致。报告会覆盖当前报告目录中的同名汇总文件，保留各组原始回复和打分记录。`decisions.csv` 给出每个片段的实际胜出来源、第五路排名及代价差。

```bash
(
    export FIFTH_FORMAT=C FIFTH_RUN="$trial"
    "$PY" -Bu "$here/audit_short24.py" export "${keys[@]}"
    "$PY" -Bu "$here/audit_short24_report.py" "${keys[@]}"
)
```

模型原始输出、实际候选、参考转写与分段分数只在受控环境保存。提交的表格按同一份 24 句投影中的顺序编号，从 1 开始。`pos` 是从 0 开始的参考词下标。`any4` 表示至少一路原始 ASR 在该位置正确。`gains_also_edited` 表示新增命中中纠错稿本身也命中的次数。它不能单独证明最终片段来自哪一路。
