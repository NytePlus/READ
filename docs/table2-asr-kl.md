# Table 2 四系统 ASR → REFLECT 硬回退

在实验分支 experiment/reflect-mi 运行。旧版 [READ 与 LM 的 KL](table2-kl-gate.md) 使用不同的参考分布与回退输出，不能用于解释本实验。

## 评分

每句先取四个系统的对齐路径与原始 Bayes 最优拼接路径。沿用 Table 2 对齐缓存，每段对 LM 规范化后相同的文本保留最低 READ 的表面形式，无分歧处固定文本。拼接后按整句文本去重。如果不同切分产生同一句，保留最低路径代价。单候选句两分布均为点质量，直接记 KL 为零。差异句的每个候选都交给四个模型重新评分，候选出现次数不参与打分。

对候选 $y$，四路对数似然为 $\ell_m(y)$。ASR 和 REFLECT 分布均在同一句的同一候选集归一化。

$$
p=\mathrm{softmax}\left(\tfrac14\sum_m\ell_m\right),\quad
q=\mathrm{softmax}\left(-\sum_s(R_s+\lambda L_s)\right),\quad
D=\sum_y p_y(\log p_y-\log q_y).
$$

若 $D>\epsilon$，输出 $\arg\max p$，同分按字典序。否则输出原 Bayes。回退时完全去掉 REFLECT 的打分权重。候选集仍含 Bayes 拼接路径，所以四路融合基线衡量的是同一候选集上的重排效果。不能把它当作一个独立解码系统的 WER。没有声学门限，无投票或按出现频率加权。

- Whisper large-v3 和 medium 按候选逐 token 计算到 EOT。英文提示为英语转写，中英混合采用中文转写和“以下是普通话的句子。”。特殊标记按普通文本编码。长于 30 秒按时间比例分配 token 到音频窗，超解码长度的文本分块评分，均为近似处理。
- NeMo 英文 FastConformer Transducer Large 用子词，中文 Conformer Transducer Large 用字符。英文先做 LM 规范化，中文将拉丁字母转大写并过滤词表外字符。对规范化的目标串，用前向算法累加所有 RNN-T 对齐路径概率。
- Qwen2.5-Omni-7B 使用原中英文转录模板，逐 token 评分到回答结束符。模型的文本分词、规范化方式和分数尺度不同，四路等权，未额外校准。
- Bayes 使用 CosyVoice2 READ 和 Qwen2-0.5B Base，保留 hyp 历史，ASRU 不跨句。沿用原开发集选出的英文 $\lambda=1.01$ 和混合 $\lambda=0.48$。

## 预算

LS-dev-clean 单独选英文预算，ASRU-dev 和 TALCS-dev 按总编辑错误数合并选混合预算。单位为 nat。网格含不回退，平局优先大预算。另报告达到有限网格最低错误数的最小阈值，以及 10 nat 的诊断结果。测试集仅用于报告。JSON 中 null 表示无限预算。

## 复现

在工作树根目录使用现有 Table 2 数据、两棵提供缓存的工作树和已安装的模型环境。每个分片在独立 GPU 上运行，任务可以从已成功写入的行续跑。输入或评分算法变化后请使用新输出目录并同步调整启动脚本。混合语言简称 zh-en。

```bash
root=$(cd ../.. && pwd)
out=$PWD/exp/results/asr4
py=$root/.whisper312/bin/python
export PYTHONPATH=.:.cache
"$py" -m exp.asr_gate build "$out" --root "$root"
for m in large-v3 medium nemo omni;do
    n=2
    b=24
    if [[ $m == omni ]];then n=4; b=8; fi
    if [[ $m == nemo ]];then b=12; fi
    for ((i=0;i<n;i++));do
        bash exp/asr_four_run.sh "$root" "$m" "$i" "$n" "$b"
    done
done
for lang in en zh-en;do
    "$py" -m exp.asr_gate "$lang" "$out" >"$out/$lang.json"
done
```

本次 Whisper 最早部分批量为 20，恢复后为 24。NeMo 两分片批量分别为 12、8。不同硬件、浮点精度与批大小可能改变极近的分数。逐句结果保存在输出目录的 decisions-*.jsonl。

## 校准对照与断点恢复

附加选项 `--calibrate` 在各语言对应的开发集上为每个模型独立选温度 T。温度网格为 0.1 到 1000 的 81 个等对数间隔数值。在每句上把达到最低编辑错误数的所有候选归为正确集合，最小化分布赋给该集合的总概率的负对数之和。全同误差的句子不参与拟合。用各路 log 概率除以各自的温度，再等权取几何平均。该对照改变了各系统的有效权重，原始等权方案始终单独报告。

常规分片可从同一输出目录续跑。如共享存储读取小文件较慢，可在原任务结束后对剩余样本打包。以下命令用于四个 Omni 分片中的第 0 片。每份压缩包只创建一次，按清单哈希索引音频。其余分片替换编号即可。打包模式产生的分数和原目录的分数一起加载，若有重复记录，评测直接报错。

```bash
"$py" -m exp.asr_pack "$out" omni 0 4 TALCS-test ASRU-test
bash exp/asr_four_run.sh "$root" omni 0 4 8 packed TALCS-test ASRU-test
```
