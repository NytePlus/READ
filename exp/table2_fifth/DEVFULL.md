# LS-clean 与 ASRU-test 的全量五路复选

**在 18,772 句上，五路未超过原 Table 2 的四路结果。** 单独比较相同 0.5B 输入下的四路和五路，LS-clean 少 15 个词错，区间跨过零。ASRU-test 多 266 个混合单位错误。五路能提供更多正确片段，当前复选没有稳定利用这些片段。

本页记录已跑完的两套全量。检索默认值已恢复为 DDGS。[24 句、25 个目标位置的独立对照](DDGS25.md)另列了切回 DDGS 的成绩、检索结果变化和第 12 句选错书的原因。

## 两套全量结果（沿用 SearXNG）

两套全量开始时使用 SearXNG。切回 DDGS 时保留了原任务、检索材料与配置。全量与独立小样本分别报告。LS-clean 按英文词计算 WER，ASRU-test 按中英文混合单位计算 MER。

| 系统 | LS-clean，2,620 句 | ASRU-test，16,152 句 |
| --- | ---: | ---: |
| 原 Table 2 四路转写 | 807 / 53,027（1.522%） | 14,620 / 203,878（7.171%） |
| 同上下文的四路 Bayes | 926 / 53,027（1.746%） | 23,979 / 203,878（11.761%） |
| Flash 初稿单路 | 1,331 / 53,027（2.510%） | 21,849 / 203,878（10.717%） |
| Flash 检索核验后单路 | 1,335 / 53,027（2.518%） | 21,852 / 203,878（10.718%） |
| 五路 Bayes | 911 / 53,027（1.718%） | 24,245 / 203,878（11.892%） |
| 前次全量五路，机器历史与训练库 | 879 / 53,027（1.658%） | 17,954 / 203,878（8.806%） |

四路 Bayes 是控制组，在原四路分段上使用了与本轮五路完全相同的 0.5B 输入。原 Table 2 四路转写是送给 Flash 的当前句。前次全量的历史、检索和工具策略不同。五路减去各对照的错误率差如下，负数表示五路更好。

| 数据 | 参照 | 少错句数 | 多错句数 | 错误总数变化 | 差值（百分点） | 95% 配对区间 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LS-clean | 原 Table 2 四路转写 | 129 | 157 | +104 | +0.1961 | [+0.0673, +0.3395] |
| LS-clean | 同上下文的四路 Bayes | 51 | 14 | -15 | −0.0283 | [−0.1065, +0.0777] |
| LS-clean | Flash 检索核验后单路 | 206 | 195 | -424 | −0.7996 | [−1.2939, −0.3714] |
| LS-clean | 前次全量五路，机器历史与训练库 | 92 | 94 | +32 | +0.0604 | [−0.0376, +0.1756] |
| ASRU-test | 原 Table 2 四路转写 | 1349 | 6621 | +9625 | +4.7210 | [+4.5556, +4.8875] |
| ASRU-test | 同上下文的四路 Bayes | 438 | 606 | +266 | +0.1305 | [+0.0736, +0.1859] |
| ASRU-test | Flash 检索核验后单路 | 3561 | 5116 | +2393 | +1.1737 | [+0.9771, +1.3712] |
| ASRU-test | 前次全量五路，机器历史与训练库 | 683 | 4316 | +6291 | +3.0857 | [+2.9437, +3.2231] |

区间使用 10,000 次配对自助抽样，LS-clean 按 87 个章节分组，ASRU-test 按 16,152 个独立 ID 分组。每次以总错误数差除以重采样后的参考单位总数。区间反映本次已冻结输出的语料抽样波动，不包括再次调用模型或检索的差异。

### 全量工具使用与候选选择

| 数据 | 有历史的句子 | 发出查询的句子 | 搜索有返回的句子 | 有检索上下文的句子 | 第五路改写的句子 | 五路分段中选第 5 路 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LS-clean | 2533 | 2534 | 2534 | 2449 | 435 | 1285 / 7377 |
| ASRU-test | 0 | 1798 | 1797 | 667 | 7204 | 2998 / 30780 |

[全量结果与替换、删除、插入计数](devfull-metrics.csv) · [配对差异](devfull-paired.csv) · [各阶段统计](devfull-stages.csv) · [搜索及备用引擎](devfull-search.csv) · [LS-clean 重合的 12 处](devfull-clean-positions.csv)

### 如何区分候选覆盖和最后的选择

- LS-clean 含开发样本的 12 个目标位置。按原始各路转写对齐位置，四路有 11 处至少一路正确，加上 Flash 后 12 处全覆盖。原 Table 2 融合、Flash 初稿、Flash 定稿、同上下文四路、五路依次命中 3、9、10、7、8 处。第 1 句的 `Mingoes` 从原四路中找回。第 3、4、8 句的 `Abbe Conti`、`Quinson`、`Wylder` 在 Flash 中写对，五路却选错。第 10 句的 `Wylder` 只在其他候选中写对。这里的 12 处与独立复测的 25 处分母不同。
- 利用参考答案离线计算各段候选可拼出的最低错误数，LS-clean 从四路的 412 降到五路的 336，ASRU-test 从 8,658 降到 8,274。这是分段候选能达到的上限。复选没有使用当前句或未来句的参考信息。
- 在 ASRU-test 上，五路比原 Table 2 多 9,625 个错误。同样使用 0.5B 和这份上下文的四路就已多 9,359 个，其中删除错误由 858 增到 11,327。再加第五路，替换增加 129，删除减少 65，插入增加 202，净增 266。不能把与原 Table 2 的全部差距归到 Flash 或搜索引擎上。

### 0.5B 是否读到了网页片段

按最终给 LM 的检索材料是否为空对既有输出分组。两组的句子和难度不同。此表用于定位错误发生在哪些句子上，不能衡量同一句增加检索的因果效果。

| 语料 | 有检索片段 | 句数 | 参考单位 | 原 Table 2 错误 | 同上下文四路错误 | 五路错误 | 五路减四路 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LS-clean | 否 | 171 | 2,175 | 59 | 67 | 61 | −6 |
| LS-clean | 是 | 2,449 | 50,852 | 748 | 859 | 850 | −9 |
| ASRU-test | 否 | 15,485 | 195,706 | 14,359 | 23,570 | 23,830 | +260 |
| ASRU-test | 是 | 667 | 8,172 | 261 | 409 | 415 | +6 |

[逐组错误分解](devfull-context.csv)显示 ASRU-test 的 266 个净新增错误中，有 260 个落在没有检索片段的组中。该组还可能调用过搜索或经 Flash 核验，不能等同于关闭了联网。

### 搜索与完整性复核

1. 按用途与查询去重后，LS-clean 的 13,859 个请求中，9,242 个有返回、4,617 个为空，其中 44 个涉及某个引擎不可用。232 个请求的结果包含 Gutenberg，190 个可归一化出书号。ASRU-test 的 5,933 个请求中，3,169 个有返回、2,764 个为空。两批最终都没有在所有可用尝试中持续报错的请求，单次引擎错误与有效空响应仍保留在记录中。
2. 不去重时，ASRU-test 规划 74,012 次查询，筛掉 67,782 次，发出 6,230 次。搜索返回非空只表示有页面，是否经过过滤并被保留为 LM 片段另行统计。第五路分段选中次数包含它与其他路文字相同的段。
3. 评测前核对逐句 ID、候选文件、上下文文件、单句输入指纹、分段回拼及四路与五路解码。LS-clean 中原有分段回拼与原始 ASR 文本有两处差异，ASRU-test 中为零。本次四路、复制对照和五路的前四个通道均按原分段回拼结果核对一致。
4. ASRU-test 两个 READ 分片各写完 8,076 句后，启动脚本在退出时均报告读取脚本文件失败。运行期间该脚本曾增加独立诊断入口。用相同镜像和入口重新逐条校验已有结果，两片均成功退出。确认没有重复或遗漏后才继续语言打分，两个打分分片和完整评测均正常结束。复核未重复调用 Flash 或搜索。

## 评测条件

两套数据共 18,772 句，均以原先的四路融合转写为当前输入。Flash 的直接提示词保持为“结合前文和世界知识纠正转写中的同音或近音错误，只输出修正后的当前句。”当前句或未来句的参考转写、目标词表和候选答案均不进入提示词或搜索计划。

- **LS-clean** 按章内序号取之前最多 20 句的 GT，2,533 句有历史，87 句从空历史开始。Flash 和 0.5B 共用这份历史来源。独立 24 句复测与旧 Dev 使用逐字相同的历史。全量把已经过去的样本也计入前文，所以在重合的 12 句中，第 4、6、9、12 句各比独立复测多一条先前转写，其余八句历史完全相同。
- **ASRU-test** 的清单没有可靠的跨句录音顺序。因此每个 ID 单独起始，历史为空，不拼接其他录音。每句仍执行同样的工具规划，外发检索只允许通过隐私规则、且由工具计划显式标为公开术语的短查询。检索的适用范围与英文公开书籍不同。
- **第五路** 对可用初稿做拼写与出处两项工具规划，按原规则取公开页面、尝试版次补查和同章书目，过滤高度重合的文本，再按证据核验。没有训练语料库检索或低频词触发开关。只复用请求指纹相同的初稿，LS-clean 复用 87 份，ASRU-test 复用 16,146 份。两项工具计划均在本轮重新生成。LS-clean 初稿被拒 7 次，截断 2 次，ASRU-test 被拒 2 次，截断 20 次。所有回退均计入分母。
- **复选** 复用原 Table 2 的四路输入和 READ 分段对齐，再用 [`exp.reflect_bayes05.score`](../reflect_bayes05.py) 给每路替代片段打分。Qwen2-0.5B Base，英文词和汉字合计最多 160 单位，检索优先，剩余预算保留最近的历史。每段取 `READ + 2.5 × NLL` 最小值。未加门限、长度项、投票或额外分路奖励，保留原系统的可选 0.95 逻辑。五路采用同一 LM 输入。
- [原先的四套全量](FULL05.md)使用机器历史、训练库检索和按需联网，与本轮条件不同。新旧全量之间的变化同时包含历史、检索策略和服务变化。同一轮的四路与五路共享检索上下文，差异包括新候选及它引起的对齐变化。历史来自真实先前转写，实际运行时若无法获得，不能直接套用本次成绩。

## 如何复查

本次在 #6 的工作树运行，四路输入和模型文件沿用 [Table 2 的本地运行环境](REPRODUCE.md) 以及[前次全量](FULL05.md)的只读存档。未改四路的生成代码。私有数据、音频、逐句原文、模型凭据、网页片段与完整缓存均不提交到代码库。公开 CSV 足够重算分母、交叉命中和分差，逐句重跑还需要相应语料、模型与缓存。

### 集群端

在工作树根目录准备环境。以下全量命令复现本次显式选择 SearXNG 的运行。新检索默认走 DDGS，在独立的空工作目录准备请求，集群端设置 `DEVFULL_SEARCH=ddgs` 并在联网端省略 `--port`。初稿和工具规划用已配置凭据的集群终端。投影、组装、打分和评价在去除凭据的子进程运行。

```bash
umask 077
here="$PWD/exp/tmp"
source "$here/table2_fifth_env.sh"
cd "$FIFTH"
export FULL05="$FIFTH_RUN/full05" DEVFULL="$FIFTH/exp/results/devfull6"
# 复现已经启动的两套全量时，显式固定当时的检索后端
export DEVFULL_SEARCH=searxng
export PYTHONPATH="$FIFTH:$here:$FIFTH_RUN/verify24/testdeps:$PYTHONPATH"
offline() {
    (unset GUXIAOYU_AISPEECH_AIP_KEY
     "$PY" -Bu "$here/$1.py" "${@:2}")
}
offline audit_devfull_prepare
"$PY" -Bu "$here/audit_devfull_plan.py" LS-clean ASRU-test --workers 12
```

用左闭右开区间处理。LS-clean 的边界为 0、128、512、1024、1536、2048、2620，ASRU-test 为 0、2048、4096、6144、8192、10240、12288、14336、16152。对每个区间分别执行以下各步。用交互式 SFTP 在两端传递 `.req` 和对应的 `.ans.gz`，校验 SHA-256。只导出经筛选的公开搜索请求、用于本地提取书证的最多四个短前缀或规范化书号。搜索服务仅接收查询词，前缀不送到书籍站点。

```bash
ds=LS-clean
lo=0
hi=128
offline audit_devfull_evidence "$ds" "$lo" "$hi" base
# 取回 base 对应的 .ans.gz 后才规划版次补查
offline audit_devfull_evidence "$ds" "$lo" "$hi" ed
# 取回 ed 对应的 .ans.gz 后执行原核验
"$PY" -Bu "$here/audit_devfull_finish.py" "$ds" "$lo" "$hi" --workers 4
# 该数据集所有分批完成后只组装一次
offline audit_devfull_assemble "$ds"
# 如果 $ds-chapter.req 非空，取回其响应再补充同章书证
offline audit_devfull_assemble "$ds" --finish
```

### 独立联网端

客户端只需仓库中的搜索代码和可选依赖。使用独立工作目录保存请求与本地缓存。下例中的 `repo` 为只读代码目录，`batch` 为传入的请求文件名。

```bash
umask 077
unset GUXIAOYU_AISPEECH_AIP_KEY
export PYTHONPATH="$repo:$repo/exp/tmp"
python -m pip install -r "$repo/requirements-search.txt"
# 默认 DDGS 路径不传 --port，复现 SearXNG 全量时使用以下本机容器
export READ_LOCAL_SEARCH_SECRET="$(openssl rand -hex 32)"
config="$repo/exp/table2_fifth/docker-compose.search.yml"
docker compose -f "$config" up -d
port="$(docker compose -f "$config" port search 8080 | cut -d: -f2)"
python "$repo/exp/tmp/audit_devfull_web.py" --port "$port" --workers 16 --max-starts 4 "$batch"
# 所有请求完成后清理服务
docker compose -f "$config" down
```

[引擎探针](../tmp/audit_devfull_engines.py)枚举 DDGS 的所有文本后端。[SearXNG 探针](../tmp/audit_devfull_searxng.py)加 `--port "$port"` 测量本机实例的已启用引擎。正式 Compose 只留通过测试的五个。重测最初的九个时再在 `keep_only` 和 `engines` 中启用 `baidu`、`google`、`qwant`、`sogou`。[并发脚本](../tmp/audit_devfull_bench.py)加 `--port "$port"` 和一次 `--reverse`，每轮使用有足够未缓存查询的同分布 LS-clean 主批次。各轮成功与空响应都用于随后的正式运行。独立 24 句使用 `--fresh25` 和单独的缓存，省略 `--max-starts`，按 16 线程短测。

### GPU 与评价

使用 `vc submit` 提交 5090 镜像任务，禁止转交终端变量。每个阶段使用唯一的日志名。分别完成四路和五路的同步声学对齐，再按同一分片执行 [0.5B 打分](../tmp/audit_devfull_score.py)。LS-clean 用 1 片，ASRU-test 用 2 片。示例在启动时把脚本一次读入，让长任务不依赖同一路径后续是否有变更。以下为单个分片的例子，所有分片本阶段成功退出后才进入下一阶段。

```bash
image=docker.v2.aispeech.com/sjtu/sjtu_wumengyue-baihan.li-qwen35-vllm:20261218-triton-v1
run_part() {
    vc submit -t pytorch -n 1 -p pdgpu-5090 -i "$image" -j "$1" -g 1 -c 6 -m 32Gi --nopassenv \
        --cmd "bash -c \"\$(cat '$here/devfull_job.sh')\" '$here/devfull_job.sh' $*"
}
run_part clread read LS-clean 0 1
# 等待 clread 成功且检索材料就绪
run_part clscore score LS-clean 0 1
# 等待 clscore 成功
offline audit_devfull_eval LS-clean
```

### 同一批 24 句的三组联网实验

统一使用 `FIFTH_FORMAT=D`。在三个独立子进程内各将 `FIFTH_RUN` 指向 `$FIFTH_RUN/verify24`，检索与评分阶段读取相同的四路输入和截至被测句之前的前文。下表的路径相对于 `$FIFTH/exp/results/devfull6`。每组单独设置 `DEVFULL`、`DEVFULL_SEARCH`，对照目录不能覆盖原始存档。

| 分组 | DEVFULL 相对目录 | DEVFULL_SEARCH | [初稿和检索规划](../tmp/audit_devfull_repeat.py) | GPU 参数 |
| --- | --- | --- | --- | --- |
| 重新生成初稿 | `repeat25` | `searxng` | `prepare`，需要网关 | `searxng` |
| 切回 DDGS | `ddgs/repeat25` | `ddgs` | 将上行的 `cache/plans.jsonl` 原样拷贝到空的 `cache` 目录，校验一致 | `ddgs` |
| 原 Dev 初稿与查询计划 | `oldplan/repeat25` | `ddgs` | `archive-plan`，只读取旧初稿和工具计划 | `oldplan` |

准备 DDGS 的对照目录时，创建 `web cache final input chapter resolved run acoustic report` 子目录。每组在续跑前校验请求指纹，并核对候选所用的检索后端。切回 DDGS 时两个 `repeat25-base.req` 完全一致。DDGS 是默认值，`oldplan` 表示同一 DDGS 后端使用更早的工具计划。

1. 在集群中运行 `offline audit_devfull_repeat base`。用 SFTP 将对应 `web/$DEVFULL_SEARCH/repeat25-base.req` 传给独立联网端。默认命令为 `python "$repo/exp/tmp/audit_devfull_web.py" --workers 16 --fresh25 repeat25-base.req`，仅在复现 SearXNG 对照时额外传入 `--port "$port"`。回传同名的 `.ans.gz`。
2. 重复上一步的 `ed` 补查。只在集群执行 `"$PY" -Bu "$here/audit_devfull_repeat.py" verify`，根据各自的检索材料调用 Flash 做证据核验。随后执行 `offline audit_devfull_repeat chapter`。若请求非空，同样在独立联网端得到按章补充的书籍片段。最后用 `offline audit_devfull_repeat cache` 封存。
3. 单独运行一组 DDGS 时也可以在新的独立目录先执行 `prepare` 生成自己的计划，再用上述流程。三组对照使用不同的联网工作目录。主 DDGS 组从空缓存开始。旧计划对照在主组结束后，通过 SQLite 的 `backup` 接口复制刚生成的 `ddgs-fresh25.sqlite`，相同查询固定使用同一次网页返回。保留有效空响应，仅重试连接错误。没有从历史 Dev 检索缓存取回搜索结果，也没有跨后端共享响应。
4. 分别调用 `run_part <唯一作业名> repeat25 <GPU 参数>`，成功后再提交 `run_part <另一唯一作业名> cross <GPU 参数>`。在复现主 DDGS 的交叉打分前，需先完成 SearXNG 的评分。对于两组 DDGS，在交叉打分成功后另提交 `run_part <唯一作业名> history <GPU 参数>` 复查历史长度。每组结束后执行 `offline audit_devfull_repeat_eval` 及 `offline audit_devfull_search_stats --repeat25`。生成私有回放时先在 SearXNG、再在主 DDGS 和旧计划 DDGS 环境运行 `offline audit_devfull_demo`，仅展示 ASR 过程。
5. 切回集群端全量的环境。运行 `offline audit_devfull_tables sample` 生成可公开的对照 CSV。两套全量结束后运行 `offline audit_devfull_search_stats` 和 `offline audit_devfull_tables full`，结果位于 `$DEVFULL/report`。原始语音、输入、参考、检索片段和带音频的回放均不提交。

实时网页内容与服务生成可能变化。要逐字复核某次结果，应使用该次封存的初稿、工具响应、定稿和打分记录。
