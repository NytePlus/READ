# 逐句 KL 约束的 REFLECT

## 优化目标与求解

对每句 Whisper N-best，令 $p$ 为原始候选文本上重新计算的 Whisper 序列概率，经候选集内归一化。
沿用 [LS-clean 分布实验](reflect-distribution.md) 的 REFLECT 代价 $S=R+2L_C$。
在全部候选上求解

$$
\min_q\;\sum_i q_i S_i,\qquad D_{\rm KL}(q\Vert p)\le\epsilon,\qquad \sum_i q_i=1 .
$$

约束活跃时 $q_i\propto p_i\exp(-S_i/\beta)$，令 $t=1/\beta$，有
$\mathrm d D_{\rm KL}/\mathrm d t=t\operatorname{Var}_{q}(S)\ge0$。
每句独立倍增搜索上界，再二分 48 次，取可行端点。解码取最大概率候选。
这项优化最小化 REFLECT 期望代价，WER 只用于开发集选择预算和事后评测。

- $\epsilon=0$ 时取 $q=p$，记 $\beta=\infty$。
- 设 $M=\arg\min_i S_i$。预算达到 $-\log\sum_{i\in M}p_i$ 时，取 $q=p(\cdot\mid M)$，
  记 $\beta=0$，无需花完预算。只有一个候选的句子也适用。
- 其余句子均求解有限正数 $\beta$。使用自然对数，预算单位为 nats。

## 实验设计

三个集合的说话人互不重叠。只在 LS-dev-clean 上搜索 93 个预算和 69 个固定温度，
按总词错误数最小选取，平局取较小参数。开发集配置写入 policy.json 后，在两个测试集上共用。
LS-clean 曾用于提出该方法，LS-other 提供额外的跨条件检验。
这里报告总编辑距离除以参考总词数的标准语料 WER，不按 ASR 候选质量加权。

- ASR 重评分使用 Whisper large-v3、英文提示和 EOT，区别于原 beam 搜索首选。
- READ 用旧版 read_norm，条件 LM 用 Qwen2.5-7B 及同章历史人工转录。两项均不计 EOS。
- 原始融合在全部候选上最小化 $R+2L_C$。另列权重为 1 的直接概率乘积。
- 门控融合只允许 $R_i\le R_0$ 的候选，首选始终保留，门内仍按 $R+2L_C$ 排序。
- 固定温度和动态 KL 方法均使用全部候选，不叠加声学门控。
- 所有方法都使用同一候选列表，除 ASR 重评分、固定温度和动态 KL 外，其余方法不使用 Whisper 的逐候选概率。
## 结果

选定每句预算 0.70 nats。固定温度对照在开发集独立选得 β = 5.65685。
下表报告 WER %，括号内为编辑错误总数。

| 方法 | LS-dev-clean | LS-clean | LS-other |
|---|---:|---:|---:|
| Whisper 首选 | 2.1844 (1197) | 2.2592 (1198) | 3.7234 (1969) |
| Whisper 序列重评分 | 2.3888 (1309) | 2.1555 (1143) | 3.7782 (1998) |
| REFLECT λ=1 | 1.9946 (1093) | 2.1046 (1116) | 3.4038 (1800) |
| 原始 REFLECT λ=2 | 2.0858 (1143) | 2.1895 (1161) | 3.5551 (1880) |
| 门控融合 λ=2 | 1.8979 (1040) | 2.0348 (1079) | 3.3187 (1755) |
| 固定 β | 1.8377 (1007) | 1.8877 (1001) | 3.1277 (1654) |
| 逐句 KL 约束 | 1.8851 (1033) | 1.9386 (1028) | 3.1712 (1677) |
| Oracle | 1.1771 (645) | 1.2446 (660) | 2.2087 (1168) |

动态 KL 相对各基线的 WER 差，负值表示改善。区间为按说话人配对 bootstrap 的 95% 百分位区间（10000 次，种子 42），单位为百分点，未校正多重比较。

| 集合 | 基线 | 错误数变化 | WER 差 | 95% 区间 | 改善句 / 退化句 |
|---|---|---:|---:|---:|---:|
| LS-clean | 原始 | -133 | -0.2508 | [-0.3761, -0.1149] | 157 / 41 |
| LS-clean | 门控 | -51 | -0.0962 | [-0.1802, +0.0115] | 130 / 72 |
| LS-clean | 固定 β | +27 | +0.0509 | [-0.0245, +0.1515] | 52 / 63 |
| LS-other | 原始 | -203 | -0.3839 | [-0.4934, -0.2744] | 242 / 89 |
| LS-other | 门控 | -78 | -0.1475 | [-0.2542, -0.0318] | 204 / 131 |
| LS-other | 固定 β | +23 | +0.0435 | [-0.0213, +0.1123] | 67 / 83 |

## 逐句求解检查

| 集合 | 总句数 / 参考词 | β>0 需二分 | β=0 | 正 β 的 P10 / P50 / P90 | 平均 KL | 最大 KL | 固定 β 超预算句数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LS-dev-clean | 2703 / 54798 | 841 | 1862 | 0.438 / 2.334 / 9.087 | 0.2934 | 0.7000 | 181 |
| LS-clean | 2620 / 53027 | 782 | 1838 | 0.328 / 2.270 / 8.716 | 0.2831 | 0.7000 | 170 |
| LS-other | 2939 / 52882 | 1206 | 1733 | 0.521 / 3.102 / 9.864 | 0.3783 | 0.7000 | 318 |

固定温度不受逐句 KL 预算限制。以上统计区分了求解器能否满足约束与选出的文本能否减少错误。

逐句动态方案在两个测试集上均优于原始融合。相对门控融合，LS-other 的改善区间未跨零，LS-clean 的区间跨零。
固定 β 在两个测试集上都取得更低的 WER 点估计，但相对动态方案的差异区间均跨零，
而且在两套测试集共 488 句上超出 0.70 nats。实验支持融合 ASR 序列概率的收益，
尚无证据显示逐句求解 β 比固定 β 更能降低 WER。若要求逐句上限，动态方案在本次全部 8262 句中均满足约束。

## 复现

在工作树根目录用项目 Whisper 环境执行。缓存生成需要 GPU，调参和解码仅需 CPU。
原始候选和声学、语言缓存位于主目录 exp/results/reflect-full，见 [概率计算](reflect-distribution.md)。
此次 LS-clean 复用 full_ls.jsonl，LS-dev-clean 按默认批量生成。
LS-other 前 1350 句为节省显存采用编码和解码批量各 3，后续用默认 5 和 8。
不同批量的半精度推理可能有微小数值差异。

```bash
python -m exp.reflect_whisper_probs --split LS-dev-clean
python -m exp.reflect_whisper_probs --split LS-clean
python -m exp.reflect_whisper_probs --split LS-other
python -m exp.reflect_kl tune
python -m exp.reflect_kl test
python -m unittest discover -s tests -p 'test_reflect*.py'
```

[开发集网格与汇总指标](reflect-kl.json) 记录选参和检验结果。
集群工作树下的 `exp/results/kl/<split>.jsonl` 包含逐句 ID、β、实际 KL、
固定温度 KL、动态概率向量、所有方法的候选下标（从 0 起）和错误数。
单独使用求解器时，每行是一条语音，各行候选数应相同，异长列表先按候选数分组。

```python
from eval.scoring import REFLECTScore

scorer = REFLECTScore(lambda_=2.)
result = scorer.kl_posterior(
    reads=[[10., 11.]], language=[[5., 2.]], log_asr=[[-0.1, -2.5]], budget=0.70
)
print(result.probabilities.argmax(axis=1), result.beta, result.divergence)
```
