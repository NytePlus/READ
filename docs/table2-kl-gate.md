# Table 2：KL gate 能否改善 Bayes 重排？

四个测试集共 36,711 句，83,311 段。复用项目的四系统对齐缓存、CosyVoice2 READ 和 Qwen2-0.5B Base 的 hyp 历史 LM 分数，ASRU 无跨句历史。无声学候选筛选，无系统偏置。每个 LM 规范化文本仅保留最低 READ 实现。候选重复出现不会影响概率。无分歧段直接使用最低 READ 文本。

对单段候选，定义

$$p=\operatorname{softmax}(-R),\quad q_t=\operatorname{softmax}(-R-t\lambda L),\quad D_t=D_{KL}(q_t\Vert p).$$

p 为候选集内归一化的声学分数，温度取 1，无法解释为真实 ASR 后验。t=1 复现原 Bayes。
整句使用各段散度之和，共享 t。片段实验每个片段单独判断。硬回退在 D₁ 超预算时使用 t=0。
软限制求满足预算的最大 t∈[0,1]，由散度导数 t Var(λL) 非负可二分求得。
ε=0 对应最低 READ，不使用 LM。没有对任何候选设声学门槛。

## 选参与结果

英文在 LS-dev-clean 上选 λ=1.01。中英混合在 ASRU-dev 和 TALCS-dev 上按合计编辑数选 λ=0.48。
校验缓存哈希并重算 Bayes 开发集错误数。每组在开发集比较 24 个预算及不限制，平局取更宽松方案。
所有结果为全量 WER 或 MER 百分比。

| 配置 | LS-clean | LS-other | ASRU | TALCS |
|---|---:|---:|---:|---:|
| ε=0，无偏 READ | 1.9877 | 4.0089 | 8.1823 | 9.8343 |
| Bayes | 1.5351 | 3.1164 | 7.1788 | 9.0108 |
| 整句硬回退 | 1.5351 | 3.1164 | 7.1867 | 9.0260 |
| 整句软限制 | 1.5351 | 3.1164 | 7.1871 | 9.0251 |
| 片段硬回退 | 1.5351 | 3.1164 | 7.1867 | 9.0260 |
| 片段软限制 | 1.5351 | 3.1164 | 7.1871 | 9.0254 |

英文开发集四种配置均选不限制（804 错）。额外比较达到同样开发集错误数的最小有限预算：
整句硬/软为 30/20 nats，片段硬/软为 30/15 nats。LS-clean 均无净变化，LS-other 依次少 2、1、2、2 错。

混合组硬/软分别选 15/7.5 nats。整句硬回退、软限制在开发集分别少 23、35 错，
但在 ASRU 测试集多 16、17 错，在 TALCS 测试集多 51、48 错。软限制仅在 ASRU 46 句和 TALCS 149 句触发。
分段判断未逆转趋势。当前证据支持保留无门控 Bayes。这个结论限于现有分数尺度、候选集和开发集划分。
TALCS 官方划分有共享录音前缀，开发与测试句 ID 和音频哈希无交集。

## 复现

[完整网格与逐集指标](table2-kl-gate.json) 中 reduced 统计降权的句数或段数。工作树下 exp/results/klgate 和 klgate-seg 保存逐句分数和错误数。
在具有对齐缓存和开发集曲线的集群工作树中执行以下命令。

```bash
ROOT=~/workspace/wcc_workspace/READ
export PYTHONPATH=.:.cache
for phase in tune evaluate; do
  "$ROOT/.whisper312/bin/python" -m exp.table2_kl_aligned "$phase" --root "$ROOT"
  "$ROOT/.whisper312/bin/python" -m exp.table2_kl_aligned "$phase" --root "$ROOT" --segment
done
```
