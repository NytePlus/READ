# Table 2 四系统片段融合与逐句 KL 约束

## 当前结果仅覆盖导出样本

合并 400 句与 1000 句带 LM 分数的 Table 2 导出，按数据集和句子 ID 去重。
下表为整句重新拼接、英文规范化后计算的语料 WER %。这两份导出用于上下文实验，
不能保证是完整测试集的代表性抽样。没有使用这些句子的参考文本调参。

| 方法 | LS-clean 452 句 | LS-other 441 句 |
|---|---:|---:|
| READ | 2.2886 | 5.4071 |
| REFLECT | 1.6238 | 3.0407 |
| 门控 REFLECT | 1.6347 | 3.0530 |
| 四路投票 | 1.3622 | 3.7886 |
| 固定 β = 5.65685 | 1.3187 | 3.0775 |
| 每句 KL ≤ 0.70 nats | 1.5802 | 3.1265 |

这两项温度和预算取自先前的整句实验，尚未用 Table 2 开发集重新选择。
相对门控，动态方案在 clean 改善 5 句、退化 1 句，净少 5 个词错误。
在 other 改善 5 句、退化 7 句，净多 6 个词错误。
[样本统计和错误数](reflect-table2-kl-sample.json) 不能替代全量测试。
原始 READ 和门控输出已与两份导出逐句核对。

## 定义

每段对应 Whisper large-v3、Whisper medium、NeMo、Omni 的输出。以四路系统投票频率作为
归一化片段文本的经验分布 p，无法据此恢复任何单一 ASR 的内部后验。
相同 LM 规范化文本合并，保留代价最低的原始实现。代价相同优先基线系统，再按系统顺序。
无争议段沿用 Table 2 基线输出。代价使用缓存的 from_seg 分数，长度指数 0.1，λ=2。
门控 γ=0.05、τ=0.125，样本的基线系统为 medium。固定 β 和动态方案都不附加门控。

沿用缓存中固定的上下文和草稿，不随候选重新计算 LM。各段代价可加，联合先验按段相乘。
每句只使用一个预算和一个温度，分段最优分布满足

$$
q_s(x)\propto p_s(x)\exp(-S_s(x)/\beta),\qquad
\sum_s D_{KL}(q_s\Vert p_s)\le\epsilon .
$$

对 1/β 二分。若按段选择最优候选已经可行，直接取 β=0 极限。
与枚举所有跨段组合的联合求解进行了单元测试对照。

## 复现

从工作树运行。样本模式需要包含两个原始 zip 的目录。

```bash
python -m exp.reflect_table2_kl --sample "$EXPORTS" --out exp/results/table2-kl-sample
```

全量入口读取 Table 2 分段和 LM 分片，验证 ID 完整性和基线一致性。
仅在 LS-dev-clean 上选预算与固定 β，写入 policy.json 后再评测 LS-clean、LS-other。
指定实际匹配的分片名，避免混用不同版本的对齐、上下文和 EOS 规则。

```bash
python -m exp.reflect_table2_kl --run "$ROOT/exp/results/reflect-table2" \
  --data "$ROOT/data" --segments segments --lm lm_qwen25_7b --out exp/results/table2-kl
python -m unittest discover -s tests -p 'test_reflect*.py'
```
