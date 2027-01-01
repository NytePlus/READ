# 用大模型提供 Table 2 第五路候选

默认保留四路。显式运行 [exp.postedit](../postedit.py) 时，代码把当前句的四路融合转写交给思必驰的 `deepseek-flash`，由模型给出一份纠错稿。指定 `--llm-dir` 后，READ 和 REFLECT 同时对齐四个原始 ASR 与纠错稿，用各自原有的复选方法选片段。纠错稿可以胜出也可以被淘汰。原有的基准系统优惠只在四个 ASR 里确定。

[加入数据集前文的 24 句实验](CONTEXT24.md) 先用 DeepSeek 选择历史窗口，再用相同消息复测 Llama。四路原错的 20 处，DeepSeek 和 Llama 分别在原始回复中修对 9 处和 4 处，五路分别保留 3 处和 2 处。加前文后 DeepSeek 的纠错稿从 11/25 提到 14/25，五路仍为 8/25。

[无前文的 24 句短提示复测](SHORT24.md) 使用同一批音频分别运行 DeepSeek 和 Llama。当前默认提示共 32 个字符，含标点。五路 REFLECT 在这批调试数据上得到 28 个词错和 8/25 个目标命中。下文的历史提示 C 结果另列。

## 输入、请求与缓存

1. 输入是每行仅含 `id` 和字符串 `hyp` 的 JSONL。默认只发送系统提示和 `hyp`。可选 `--prior-transcripts` 另读只含 `id` 和 `text` 的数据集前文，按章节或通话取当前句以前的记录，默认 `--context-window prev20`。当前输入和前文的 ID 必须互不重叠。模型不接收 ID、录音、当前句参考、目标词表或备选列表。每个输入生成一份最终转写，不做逐句择优或投票。
2. [模型适配器](../../model/backends/llm_postedit.py) 固定调用思必驰 HTTPS 网关。只从进程环境按名称取密钥。默认变量名为 `GUXIAOYU_AISPEECH_AIP_KEY`，可用 `--key-env` 指定其他变量名。只在获准发送转写的环境运行这一阶段。复选进程只读候选文件，无需凭据。
3. 默认 `--web off --thinking disabled`。温度为 0，单次请求的输出上限为 384 token，默认提示为「按语境和世界知识校正听错的人名、地名、术语，只输出修正后的原文。」`--thinking default` 让网关自行决定是否思考。所选短提示的 24 句都在上限内完成，未触发解析回退。[DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)
4. 可在适合公开查询的语料上选择 `--web auto`。该模式的提示为「凭世界知识纠正转写，仅时效存疑的公开专名用search_web核实，只给原文。」模型对疑似识别错误且依赖近期信息的名称发起一次 [函数调用](https://api-docs.deepseek.com/guides/tool_calls/)，给出原句中的时效线索和独立的短查询。客户端检查线索是否出现在原文，语义由模型判断。[检索工具](../../model/backends/web_search.py) 使用 [DDGS](https://github.com/deedy5/ddgs) 执行通过格式检查的短查询，不转发 API 密钥。旧实验用过的 RSS 实现已经移除。最多返回五条标题和摘要，作为不可信数据供同一轮纠错使用。提交检索结果的请求不再开放工具。格式检查不能保证去除所有个人信息，私密内容请禁用搜索。
5. [解析器](../../eval/postedit.py) 对截断、空答、说明性包装、混合语音丢失中文、异常扩写、检索失败等情况保留原文。规范化后相同时也保留输入的表面形式。网关请求失败会停止当前生成并保留已完成行，不自动重试或跳过。
6. `<out-dir>/<dataset>.jsonl` 包含 ID、单条 `texts`、请求摘要、状态及计数，不存密钥或推理内容。默认不保留搜索摘要。仅在公开英文输入上，显式使用 `--web public --save-public-prior` 可保留通过过滤的标题与摘要供五路 LM 共用，详见[实时检索与复选](LIVE24.md)。完整输出才会发布，重跑时校验每个 ID、语言、输入、实际发送的历史和请求参数。更改模型配置或输入时使用新输出目录。复选要求 ID 集合等于原四路的交集。五路分段、语言分和 READ 缓存名带有候选文件摘要，四路缓存不变。

## 从已有四路结果运行

下面的命令按一个完整数据集展示接口。生成阶段会发送输入文件中的每条非空转写并消耗 API 配额。本次只调用了指定的 24 句，复现该子集请使用下文的限定输入步骤。GPU 阶段应在集群镜像内通过 `vc` 运行，使用 `--nopassenv`。命令中的路径相对仓库根目录。

### REFLECT

先完成四路分段、语言分和开发集缓存。例子继承这套四路运行的语言模型、上下文方式和打分规则。首轮假设导出时只保存选中的文本及其 ID。

```bash
ds=LS-clean
run=exp/results/reflect-table2
draft=exp/results/reflect-hyp
llm=exp/results/reflect-post
lm=lm_qwen2_05b
python -m exp.reflect_table2 --run-dir "$run" --dataset "$ds" evaluate \
  --lm-stage "$lm" --export-hyp-dir "$draft"
python -m exp.postedit --input "$draft/$ds.jsonl" --dataset "$ds" \
  --language en --out-dir "$llm" --web off
python -m exp.reflect_table2 --run-dir "$run" --dataset "$ds" --llm-dir "$llm" segments
python -m exp.reflect_table2 --run-dir "$run" --dataset "$ds" --llm-dir "$llm" lm --lm-stage "$lm"
python -m exp.reflect_table2 --run-dir "$run" --dataset "$ds" --llm-dir "$llm" evaluate --lm-stage "$lm"
```

`evaluate` 沿用四路开发集选参数，测试时只给指定数据集加一路。旧版 REFLECT 的 `lm` 默认给本地语言模型使用之前的参考转写作为上下文。无上下文对照请在两次 `lm` 中保持一致的 `--no-context` 和独立的缓存目录。`exp.postedit` 的历史单独控制。以上命令未传 `--prior-transcripts`，纠错 API 只收到当前句和系统提示。

### READ

已有四套预测和 `read table2` 的四路分数时可执行下列命令。第五路接入点与 REFLECT 相同，READ 只依赖声学分。

```bash
ds=LS-clean
run=exp/results/predictions-selected
draft=exp/results/read-hyp
llm=exp/results/read-post
python -m exp.reproduce --run-dir "$run" --dataset "$ds" report --export-hyp-dir "$draft" --output "$draft/report.md"
python -m exp.postedit --input "$draft/$ds.jsonl" --dataset "$ds" \
  --language en --out-dir "$llm" --web off
python -m exp.reproduce --run-dir "$run" --dataset "$ds" --llm-dir "$llm" read table2
python -m exp.reproduce --run-dir "$run" --dataset "$ds" --llm-dir "$llm" report --output "$llm/report.md"
```

中英混合语料使用 `--language zh-en`。两条路径都可以在生成阶段把 `--web off` 换成 `--web auto` 并指定新输出目录。后续步骤读取同一目录。

## 24 句的固定规则对照（历史提示 C）

本节复选与联网结果使用改为单句前的提示。复现脚本固定使用原提示 C。新提示需要使用新的候选输出目录。

使用 [原实验的无偏 REFLECT 与 guard6](REPRODUCE.md) 复选，固定 λ 为 0.63，b 为 4.5。该表单独复现归档的固定参数，不使用上述旧版 REFLECT 的开发集搜索。三组都用同一份冻结的提示 C 和当前句。两种 DeepSeek 配置只变更思考开关。调用别名为 `deepseek-flash`，网关实返 `deepseek-v4.1-flash-1214`。24 句均禁用检索。四路及追加原稿的控制组在三次 RTX 4090 重放中逐句核对了全部分段、文本和分数。

| 路径 | 词错数 / 643 | WER | 命中位置 / 25 | 命中词种 / 13 | 冷门位置 / 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 四路 | 32 | 4.9767% | 5 | 3 | 2 |
| 五路加原稿 | 32 | 4.9767% | 5 | 3 | 2 |
| DeepSeek 关闭思考的纠错稿 | 30 | 4.6656% | 7 | 5 | 2 |
| DeepSeek 关闭思考后五路 | 31 | 4.8212% | 6 | 4 | 2 |
| DeepSeek 默认思考的纠错稿 | 29 | 4.5101% | 8 | 6 | 3 |
| DeepSeek 默认思考后五路 | 31 | 4.8212% | 6 | 4 | 2 |
| Llama 3 8B Instruct 纠错稿 | 31 | 4.8212% | 8 | 5 | 2 |
| Llama 3 8B Instruct 五路 | 30 | 4.6656% | 7 | 5 | 2 |

- LS-clean 12 句，LS-other 10 句，SPGI-val 2 句。一次 `dumas` 和一次 `zemstvos` 同句。按[逐句错误数](flash24-utterances.csv)累计 WER，按[位置对齐](flash24-hits.csv)计目标词。`ds_off` 与 `ds_default` 指思考开关。三处同形异义用 `other_sense` 标记，去掉后四路为 3/22，DeepSeek 两个五路结果均为 4/22。历史人名依语音参考计为 `sharduris`。
- 默认思考有 14 句耗尽输出预算，空结果按协议退回输入。一次超时只补尚未收到结果的请求。关闭思考后 24 句均正常结束。两个配置各有三句实际改写，两份最终五路转写完全一致。每个配置独立统计。
- DeepSeek 两组最终都只多保留 `Invalides`。默认思考组直接修对 LS-clean 的 `Abbe Conti` 和 LS-other 的 `apomorphine`，这两处均被复选淘汰。关闭思考组直接修对 SPGI 的另一处 `apomorphine`。该片段纠错稿声学代价比胜者高 1.0963，加权语言项低 0.4040，长度项无差异，净高 0.6923。
- SPGI 这一句，两个模型的纠错稿仅相邻专名首字母大小写不同。DeepSeek 和 Llama 的对齐片段分别为 [38, 334) 和 [38, 242) 帧，后者保留了正确词。不同边界上的绝对代价不能直接相减。
- 原四个 ASR 至少一路正确的有 19/25。三组都未补回四个 ASR 共同漏掉的 6 处。模型可以凭单句信息修正部分错误，此实验不能区分世界知识、拼写规律和语境推断的独立贡献。此子集按目标词选取，不能估算完整测试集收益。

### 联网验证（历史版本）

思必驰网关对原生 `deepseek_web_search` 返回 HTTP 400，独立搜索端点返回 HTTP 503。实际接入采用模型函数调用与客户端检索。仅在三条公开合成句上单独验证该路径。初版曾查询稳定地名。增加原文时效线索校验后，最终两轮均只有新发布的模型名触发检索，每轮一次、每次五条结果，输出含 `Flash`。巴黎地标的音近词纠正为 `Eiffel Tower`，日常句维持原文。两句都未发起检索。检索确实执行过，样本量不足以说明联网的增量收益或误触发率。需要显式运行 [联网验证](../tmp/audit_flash_web.py) 才会产生这部分请求。

## 限定 24 句的重放步骤

依赖原[重放环境](REPRODUCE.md)中的 `base`、`prompt` 和已完成的 `runC`。使用 Python 3.11 或更新版本。先在仓库根目录设置 `FIFTH_RUN`，让它指向这三个目录的父目录。以下命令只演示这组受限重放，不导出其他测试转写。每个阶段完成后再执行下一步。

```bash
umask 077
here="$PWD/exp/tmp"
source "$here/table2_fifth_env.sh"
out="$FIFTH_RUN"
export FIFTH_FORMAT=C
for name in deepseek24 deepseek24plain llama24; do
    FIFTH_RUN="$out/$name" python3 -IBS "$here/audit_flash24_generate.py" prepare
done
```

`prepare` 从已发布的 25 个词项位置取得 24 个唯一句子 ID，重新核验每个提示与原提示 C 的摘要。Llama 路径直接取回已有模型输出。以下 `send` 只对尚未完成的 DeepSeek 行发起收费请求。只在集群的授权进程导出密钥变量，关闭 shell 跟踪。

```bash
(
    set +x
    export GUXIAOYU_AISPEECH_AIP_KEY
    digest=f3ef484f6f383bb4d99386cd628a0edf6160d778b6aa1c08efbd5392b018a6c5
    for name in deepseek24 deepseek24plain; do
        FIFTH_RUN="$out/$name" python3 -IBS "$here/audit_flash24_generate.py" send --sha256 "$digest" || exit 1
    done
)
unset GUXIAOYU_AISPEECH_AIP_KEY
for name in deepseek24 deepseek24plain; do
    FIFTH_RUN="$out/$name" "$PY" -B "$here/audit_flash24_generate.py" export
done
```

用同类 GPU 和相同镜像对三组分别重放。指定的目录应彼此独立，并共用同一份四路缓存。在原实验的 `FIFTH_IMAGE` 镜像上使用 `pdgpu-4090`。可以把三条打分命令顺序放到同一 GPU 作业里。下例每组一次提交。

```bash
for name in deepseek24 deepseek24plain llama24; do
    tag="t2-$name"
    printf -v cmd '%q ' env "R=$R" "W=$W" "E=$E" "X=$X" "PY=$PY" \
        "FIFTH_FORMAT=C" "FIFTH_RUN=$out/$name" \
        bash "$here/table2_fifth_job.sh" score "$tag" --snapshot LS-clean LS-other SPGI-val
    vc submit -t pytorch -n 1 -p pdgpu-4090 -i "$FIFTH_IMAGE" \
        -j "$tag" -g 1 -c 6 -m 32Gi --nopassenv --cmd "$cmd"
done
```

三组作业都正常结束后运行下列步骤。`--snapshot` 允许打分只读取指定子集，报告仍强制要求所有 24 个 ID、25 个位置、643 个参考词以及候选文本均匹配。比较阶段要求三份四路和原稿五路的所有分段与代价相同。

```bash
for name in deepseek24 deepseek24plain llama24; do
    FIFTH_RUN="$out/$name" "$PY" -Bu "$here/audit_flash24_report.py"
done
FIFTH_RUN="$out" "$PY" -Bu "$here/audit_flash24_report.py" --compare
```

`release/flash24-*.csv` 只有 ID、词项、位置、状态和计数。每个 `report/details.zip` 另含录音参考、生成文本、选中片段和分数，仅用于受控环境中的复核。

### 源码入口的独立验证

离线运行 `python -m unittest discover -s tests`。如有上述模型和数据，另在 GPU 镜像内将 `FIFTH_RUN` 指向关闭思考组，令项目根目录在 Python 导入路径中优先于扩展工作树，运行 [audit_flash24_integration.py](../tmp/audit_flash24_integration.py)。它以同一批 24 份候选调用实际的 `read table2`、`segments` 和 `lm --no-context` 入口，检查每段是否包含五个候选、句子 ID 是否一致以及分歧片段的语言分。本次共检查 38 个分歧片段。该测试不读取 API 密钥，不产生上表的 WER。
