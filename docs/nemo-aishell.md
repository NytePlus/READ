# 中文 NeMo 在朗读、会议和中英混合语音上的校准

## 测试结果

|语料|测试句|CER %|MER %|多候选句|开发 T|原始 NLL|校准 NLL|均匀 NLL|固定 T=35.48 NLL|ECE 原始 → 校准|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|AISHELL-1|7176|0.32|0.32|4490|7.08|1.1123|0.1816|0.8239|0.3194|0.036 → 0.014|
|AISHELL-2 iOS|5000|5.38|5.38|2506|35.48|5.6094|0.6808|0.7751|0.6808|0.481 → 0.135|
|AliMeeting|16358|32.93|32.81|14801|398.11|40.2637|0.9407|0.9473|1.5632|0.887 → 0.295|
|ASRU|16152|45.74|20.99|16131|1000.00|170.0704|0.9254|0.8633|4.8229|0.960 → 0.330|
|TALCS|15000|52.32|43.79|14835|1000.00|208.5713|1.1575|1.0864|6.0804|0.977 → 0.312|

[完整指标与子集结果](nemo-aishell.json)。NLL 单位为 nat/句，越低越好。各语料候选难度不同，应优先在同一行与均匀基线比较。温度为 1000 表示达到搜索上界。

AISHELL-1 有训练数据同源风险，详见下文。AISHELL-2 iOS 的原始识别接近官方结果。校准后 NLL 相对均匀基线降低 0.0943，差值的 95% 区间为 [−0.1147, −0.0743]。AliMeeting 仅降低 0.0066，区间为 [−0.01342, 0.00004]，包含零。ASRU 和 TALCS 在搜索范围内校准后仍差于均匀基线。正温度保留排序，无法纠正排错的候选。

AliMeeting 纯中文参考子集 16122 句 CER 为 32.83%，T 为 398.11。TALCS 纯中文参考子集 8109 句 CER 为 37.74%，T 仍达 1000，校准 NLL 1.0459，均匀基线 1.0359。即使排除含英文的参考文本，跨域差异仍然存在。候选质量、解码配置和录音条件也随语料变化，无法单独归因于声学环境或语言混合。建议普通话朗读在目标域开发集校准，其他三个语料暂不直接使用该模型的候选后验。

## 实验口径

使用同一 stt_zh_conformer_transducer_large.nemo 和 RNN-T 前向评分。原始识别使用 NeMo 的默认转写，按语料累计字符编辑错误数除以参考字符数。去除空格和标点并统一大小写，保留汉字及英数字。另报 MER，英文单词算一个单元。普通话子集沿用 [AliMeeting 的 NFKC 筛选规则](nemo-language.md)。

本次为保证候选来源一致，四个系统分别只提供一条原始转写，按项目的 zh-en LM 规范化后转大写并去重。没有加入拼接候选。AISHELL 使用批量解码，Whisper large-v3 和 medium 为中文提示、无时间戳、贪心，Omni-7B 使用中文转写模板，三者最多生成 96 个 token。其他语料复用此前的原始输出，其中部分解码参数与本次不同。每个候选都由中文 NeMo 打分，已有同一语音、同一规范化文本的缓存直接复用，缺失分数通过相同后端补算。不同于此前基于对齐片段的候选集合，不能直接沿用之前拟合出的温度。无投票、无融合。

原始 CER 包括单候选句。校准仅包含不同候选数至少为 2 的句子，以最小 MER 编辑错误候选集合为目标，逐句计算集合负对数概率并平均。温度由各自开发集的 81 个等对数间隔值（0.1 至 1000）中选出，独立测试。均匀分配每个候选 1/K。ECE 和多类 Brier 只用唯一最优句，ECE 采用 10 个等宽区间。分差是句内对数概率极差的跨句中位数。候选命中率包含并列最优。使用原始开发集，不从测试集选参数。

## 数据独立性核查

[NVIDIA 模型卡](https://huggingface.co/nvidia/stt_zh_conformer_transducer_large) 标明训练语料为 AISHELL-2，并给出 iOS 测试 CER 5.3%。本地 AISHELL-1 的 BAC009SxxxxWyyyy 编号与 AISHELL-2 iOS 训练发布包中的 ICxxxxWyyyy 对齐。测试集 7176 条中 7174 条有对应编号，6926 条去空格后文本完全一致。开发集有转写的 14326 条中 14324 条有对应编号，14145 条文本一致，另有 5 条音频无转写已排除。AISHELL-1 开发与测试说话人无交集。

各随机抽取 100 对，比较每 20 ms 对数能量，在 ±200 ms 内取最大相关系数。为与错位对照配对，每组保留 99 对。测试中位数 0.940，错配 0.517，开发集 0.938，错配 0.523。数据存在同源风险，不能从模型卡确认具体训练清单，也不能据此证明逐条参与训练。另用 AISHELL-2 iOS 的独立开发和测试划分检查权重在普通话朗读上的表现。

## 复现

已有仓库中使用对应四路预测缓存。先按下列示例处理 AISHELL-1，环境变量 BASE 指向 data_aishell，A2 指向 AISHELL-DEV-TEST-SET/iOS，TRAIN2 指向包含 iOS/data 的 AISHELL-2 目录。

```bash
root=$(cd ../.. && pwd)
py=$root/.whisper312/bin/python
np=$root/.nemo312/bin/python
export PYTHONPATH=.:.cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export AIS_OUT=exp/results/nemo-aishell
mkdir -p "$AIS_OUT"
"$py" -u -m exp.tmp.audit_aishell_decode "$root" build "$BASE" > "$AIS_OUT/build.log"
"$np" -m exp.tmp.audit_aishell_decode "$root" nemo 0 1 2 3
for m in large-v3 medium omni; do
  "$py" -m exp.tmp.audit_aishell_decode "$root" "$m" 0 1 2 3
done
sets="AISHELL-test AISHELL-dev Ali-dev Ali-test ASRU-dev ASRU-test TALCS-dev TALCS-test"
"$py" -m exp.tmp.audit_aishell_score "$root" build $sets
"$np" -m exp.tmp.audit_aishell_score "$root" 0 1 $sets
"$py" -m exp.tmp.audit_aishell_metrics "$root" AISHELL Ali ASRU TALCS
"$py" -m exp.tmp.audit_aishell_overlap "$TRAIN2"
"$np" -m exp.tmp.audit_aishell_control "$root" "$A2/test"
```

AISHELL-2 对照使用另一目录 exp/results/nemo-aishell2，将 BASE 换成 A2，只跑 AISHELL-test 和 AISHELL-dev，指标命令仅传 AISHELL。对照的标签 AISHELL 指当前输出目录中的语料。实验中另三个语料的补分拆成两片，复现请在空目录执行，避免重复。

两个目录生成报告后，恢复默认 AIS_OUT 再运行以下命令。按说话人（AISHELL）或会议（AliMeeting）做 10000 次有放回重采样，计算测试集校准 NLL 减均匀 NLL 的 95% 区间，固定开发温度。另将 AISHELL-2 iOS 开发温度原样迁移到其余测试集。

```bash
unset AIS_OUT
"$py" -m exp.tmp.audit_aishell_transfer "$root"
```
