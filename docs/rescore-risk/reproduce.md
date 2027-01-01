# 复现与统计口径

[研究报告](README.md)　·　[分析顺序](protocol.md)　·　[数值与分布](results.json)　·　[测试集对照](metrics.csv)

本目录分析固定候选上的重打分决策。研究代码放在 [exp/tmp](../../exp/tmp)，文件前缀为 `audit_rescore_`。上游的模型权重、音频、逐句候选、ASR 分数和识别历史均未随仓库上传。公开的汇总可以独立重画图和核对结论。

## 从汇总检查结论

从工作树根目录运行。表格核对只用标准库，逐项比对 22 张数值表中的 376 个数值以及 CSV 中 104 行的错误总数和错误率。渲染只需 Python 3 与 markdown-it-py。数学式和图均在本地生成，不会加载第三方脚本。打印离线网页时选 A4、原尺寸、开启背景图形、关闭浏览器自带页眉页脚。

```bash
python3 -m exp.tmp.audit_rescore_tables
python3 -m exp.tmp.audit_rescore_render
python3 - <<'PY'
from pathlib import Path
import json
r = json.loads(Path("docs/rescore-risk/results.json").read_text())
for ds in ["LS-clean", "LS-other", "ASRU-test", "TALCS-test"]:
    s = r["summary"][ds]
    g = s["geom"]
    h = [g[k] for k in ("bayes", "opt", "sentence", "segment", "pareto", "full")]
    gap = [a-b for a,b in zip(h,h[1:])]
    assert min(gap) >= 0 and gap == r["checks"][ds]["parts"]
    assert h[0] - h[-1] == sum(gap)
    v = s["paired"]["mix"]
    assert v["saved"] - v["added"] == h[0] - s["scores"]["mix"]
    print(ds, gap, round(100 * gap[0] / sum(gap), 2), v["diff"])
PY
```

## 从实验室缓存重新计算

本次运行基于 `experiment/reflect-mi` 工作树。默认位置为主仓库下的 `.worktrees/reflect-mi`。主仓库另有 `.worktrees/table2-extend-context` 和 `.worktrees/table2-weighted-aligned` 提供历史缓存，解析规则见 [paths 和 prepare](../../exp/table2_kl_aligned.py)。复核前需要已有访问权限。原语料清单和对齐缓存的摘要在 results.json 的 provenance，各路首选输出摘要在 sources，四路打分文件摘要在 asr_sha256。

沿用 [四路同候选评分](../table2-asr-kl.md) 的 `exp/results/asr4` 和 [原 Bayes 决策](../table2-kl-gate.md) 的 `exp/results/klgate`。LS-dev-other 仅检查分域与合并开发集的原始代价，没有新增四路打分。所有正式测试使用原有音频对应的全量缓存。本次无需重做 GPU 解码或训练声学模型。

```bash
cd ~/workspace/wcc_workspace/READ/.worktrees/reflect-mi
export READ_ROOT="$(cd ../.. && pwd)"
export PYTHON_BIN="$READ_ROOT/.whisper312/bin/python"
bash exp/tmp/audit_rescore.sh --synthetic
bash exp/tmp/audit_rescore.sh --verify
```

- `--synthetic` 用 5,000 组含相同截距、相同斜率与多线相交的分数，对比有理数穷举和下包络。再以 1,000 个小候选图对比路径枚举与动态规划。需要项目 Python 依赖，无需语料。
- `--verify` 是默认模式。在新目录 `exp/results/rescore-risk/repeat.*` 重建所有中间结果，逐字节比对发布的 JSON、CSV、SVG 与 HTML，保留本次核对目录。运行环境版本和每个输入摘要也参与比对。PDF 采用浏览器打印，字节不作为科学结果比对项。
- `--refresh` 供维护者在工作树更新聚合结果。正文是人工审阅的 Markdown，输入改变后必须复核叙述与表内数字。该模式不会打印 PDF 或改写历史模型缓存。
- 参考运行环境为 Python 3.12.13、NumPy 2.4.6、Numba 0.65.1、editdistance 0.8.1、openai-whisper 20250625、markdown-it-py 4.2.0。脚本将 BLAS 与 OpenMP 线程数设为 1。

## 决策集合与指标

设每句分歧段的选项分别为 A₁ 至 Aₛ，任意拼接路径属于它们的笛卡尔积。一个路径可按整句归一化后与另一条路径等价。最小化时保留这种等价，不把不同路径数当作概率或支持票数。若没有分歧，唯一空决策也贡献这句话的错误。

- 英文按整句规范化后计词，保留跨段的数字与词形变化，完整枚举。混合语料按汉字和拉丁词计算 MER，拼接边界有空格，沿用 [wer](../../utils/normalizer.py)。对每个片段的候选词串，从上一个片段结束的编辑距离行复制一行，逐个词元执行插入、删除和替换递推。各分支结束后对每个参考前缀逐列取最小，因此下一段可以接续任意最优前缀。
- 混合语料开发和测试共 51,893 句的合法组合不超过 2,048 条，对每句重做穷举，核对全拼接、非支配与逐段可达三个最小值。更大的图由同一动态规划求解。真实英语数据全部枚举。每条短名单路径的编辑数还与独立的历史记录核对。
- 标量交点精确到原缓存的浮点数。并列优先较小截距，再按去重候选的既有顺序。由同一交点引起的多段变化同时生效。第 4 节的 G 是非负连续参数上最小的总编辑数。第 6 节可拟合的策略只用原 λ 网格，0 到 5 间隔 0.01，另含 6、8、10、15、20、50、100。四个开发集的 508 个网格点均对照历史结果，所有开发和测试集均对照交点累加与网格结果。
- 分组重采样时计算的是 100 × Σ cᵢ(eᵢ − bᵢ) / Σ cᵢNᵢ，其中 cᵢ 为第 i 句所属组的抽取次数。全表负号表示新规则错误更少。WER 与 MER 单位不等价，不跨语言汇总成一个总率。区间为百分位区间，未对所有探索性比较控制整体错误率。

## 参数与估计

| 步骤 | 参数空间及选择 |
|:---|:---|
| 原 B | 英文 LS-dev-clean，混合 ASRU-dev 与 TALCS-dev 按总编辑数合并。相同损失取小 λ |
| 相对尺度和长度对照 | t 取 0、±0.125、±0.25、±0.5、±1，γ 另含 ±2、±4、±8。参数一次只加一个。先比较总错，再优先零、绝对值小、同绝对值负值优先、最后小 λ |
| 整句同候选 | 固定 B 拼接句与四条对齐路径，按整句表面文本去重。同一表面文本多个路径时用最小总代价。有限强度并列优先 B，再按原名单顺序。纯 ASR 并列按文本字典序 |
| 单系统温度 | 每路独立最小化开发集所有最少编辑候选的负对数总质量。81 个对数等距点，0.1 至 1,000。所有候选同错时损失恒为零 |
| 融合系数 | α 取 0、2 的 −8 至 8 次方，指数步长 0.5，另含纯 ASR 端点。共 35 项。并列选小系数。F 用四路调温后的等权对数均分，J 仅用 Omni 原序列分数，强度各自拟合 |
| 最终概率 | 有限 α 取 (−C<sub>B</sub> + αA)/(1+α)，纯 ASR 取 A。除以正温度不改排名。对每个 α 在 0.01 至 100,000 的 71 个对数等距点上找最小代理损失。另由总编辑数选择 α |
| 分域相对权重 | 先按域估计逆温度，再把四项和缩放到合并逆温度的和。第 11 节的“只换相对权重”始终固定 α = 22.6274，区别于换权重后另用混合开发集重选 α |
| 历史 KL 对照 | 直接复核已缓存的校准版本。D<sub>KL</sub>(P<sub>ASR</sub> ∥ P<sub>B</sub>) 超预算时完全回退到 ASR 首选。无新增门控策略 |

## 汇总文件导读

| results.json 键 | 核对内容 |
|:---|:---|
| summary → 数据集 → geom | bayes、opt、sentence、segment、pareto、full 对应 B、G、U、S、P、O。four、short 是四路径和短名单的下限。length 为允许逐段自由调整长度项的附加几何检查，不进入正文分解 |
| summary → scores / paired | 测试错误数、配对差、挽回和新增、句数及重采样区间。mix 是 F，single 是 J，asr 是校准后纯 ASR，identity 是 Omni 路径标记对照。含 oracle 的列使用答案 |
| surfaces / grid / dev-choice | 每个语料全部 508 点的损失，三种开发集划分的参数和拟合错误数。original 沿用历史口径，pool 对英文额外合并 LS-dev-other，domain 使用同名开发集 |
| refit / shift | 五折组外和 1,000 次开发组重拟合，混合语种开发到测试的构成与域内分解 |
| controls / evidence / checks | 单路、路径来源、未校准、已校准、两种目标、旧 KL、端点选择和数值验证 |
| transfer / decompose | SS 共享温度和强度，SD 共享温度、分域强度，DS 分域温度、重新合并选强度，DD 分域温度和强度。固定总强度的严格对照在 decompose.fixed |
| diagnostics | edits 按总错、最多替换、此时的插入、删除、最少替换排列。另存不含原文的分数差示例和逐组剔除检查 |
| fit-fusion-en / fit-fusion-zh-en | 固定旧 B 和短名单，按组重估温度和强度 1,000 次。纯 ASR 被视为网格端点 |
| isolate / balance | TALCS 双字段隔离、四路径重建、等量删样和恢复占比。双字段结果按第二、第四、第六字段分别复核区间 |
| value | F 与 J 的相对风险、训练和折外选择分界、两种信息价值、重抽样稳定性。固定历史 B 和候选，五折内重新估计四路温度、F 与 J 各自强度 |

固定策略配对重采样和重估开发参数针对不同随机源。前者条件于已拟合方案，后者条件于既有测试集，均未联合估计所有上游不确定性。LS 用说话人编号，ASRU-dev 用 ID 前五位，ASRU 测试用句 ID，TALCS 主分析用前两个字段。编号无法确认说话人时只作为代理。双字段隔离将第二、第四字段的取值联合分折，测试批次用无序折对，开发集同时排除两个折和第六、第七字段重合值。ASRU-dev 保持完整。恢复原占比只用于敏感性检查。

## 课程方法在这里解决哪些问题

线性模型提供可解释的打分族，基展开与正则化决定可以加入哪些非线性或交互项。用一个额外特征并让系数可退回零，是为了区分调尺度和改变决策边界。局部估计的核心取舍是条件更相似时，能用于估计损失差的独立样本也更少。第 7、13、14 节用分域拟合、恢复权重和折外检验观察这个取舍。

模型选择与推断是主线。编辑损失的预测偏差不能直接照搬平方损失的偏差方差等式，参数重抽样、组外风险和选择稳定性分别报告。原始打分没有给出完整样本似然，不能把错误数直接代入 AIC 或 BIC。下包络和两候选分差解释了线性边界与间隔的作用，无需额外训练一个分类器来证明几何限制。

表示学习、深度网络和潜变量方法对应不同的干预位置。若表示只是现有分数的确定性变换，它不能增加理想决策者看到的信息，但能改变受限函数族的近似难度。若直接使用音频编码或补入新的模型分数，才需在固定候选上检验增量信息。编辑路径最小化与 RNN-T 对隐对齐求和的目标不同，不能混作同一种置信度。更换生成模型可能改变候选覆盖，此时应先重算 O 再比较排序损失。这里没有训练额外的 CNN、VAE、Transformer 或扩散模型，也没有将设想记为结果。

[上一份中文 NeMo 课程实验](../nemo-course/README.md) 只用于单模型概率诊断，数据划分和目标与本报告不同。
