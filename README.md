# READ 论文复现

复现 LS-clean、LS-other 和 TEDLIUM3-test。Table 1 输出首选、第二候选、READ 重排和 Oracle 的语料级 WER。Whisper large-v3 用 beam 60 生成候选，去掉标点、大小写和时间戳造成的重复后保留至多五条。READ 和 Oracle 在全部保留候选上选择。Table 2 输出四路 ASR 的 WER 和按 READ 分数合并后的片段级 WER。

项目位于 `d6-xiaoyu.gu` 的 `~/workspace/wcc_workspace/READ`。完整测试的两张表写入 `exp/results/READ-selected.md`。每个阶段将预测写入 `exp/results/predictions-selected` 下的 JSONL 文件，可从已完成的样本继续。

```text
READ/
├── data/                      # 语料链接、清单和 corpora.py
├── model/                     # 模型抽象、ASR/TTS 适配器、CosyVoice 源码
├── eval/                      # READ 打分、片段对齐与合并、WER
├── exp/
│   ├── reproduce.py           # 实验入口与报告生成
│   ├── results/               # 逐条预测、试跑结果和全量报告
│   ├── runs/                  # 任务日志、PID 和锁
│   └── logs/                  # 下载及环境安装日志
├── scripts/                   # 运行脚本、Dockerfile 和依赖
└── weights/                   # ASR 权重、CosyVoice2 权重和 tokenizer
```

从项目根目录运行以下命令。镜像已有时可直接运行脚本，脚本用 `docker run` 启动实验所需的容器。

```bash
python3 -m data.corpora
docker build -f scripts/Dockerfile -t read-repro-core:local .
docker build -f scripts/Dockerfile -t read-repro-nemo:local \
  --build-arg READ_BACKEND=nemo \
  --build-arg READ_PYPI_INDEX=https://mirrors.cloud.tencent.com/pypi/simple .
READ_GPU=1 ./scripts/run_reproduction.sh all
./scripts/run_reproduction.sh report
```

`READ_RUNTIME=cluster` 使用项目内验证过的集群 Python 环境。默认用 `.whisper312/bin/python`。NeMo 优先使用已构建的容器镜像，集群 Python 环境为 `.nemo312/bin/python`。可以用 `READ_PYTHON`、`READ_NEMO_PYTHON` 和 `READ_OMNI_PYTHON` 指定解释器。可通过 `READ_NEMO_DEVICE`、`READ_OMNI_DEVICE` 和 `READ_OMNI_SHARDS` 设置设备和分片数。续跑时使用相同的分片数。`python -m exp.reproduce --help` 列出单阶段运行、数据集、分片和输出目录选项。

Table 1 用 HyPoradise 规范化后的候选给 CosyVoice2 打分，只将 Whisper 第 1 候选的 NLL 乘以 0.95，取最小分数对应的原始候选计算 WER。Table 2 使用 NVIDIA FastConformer Transducer Large 和 Qwen2.5-Omni-7B。Qwen 使用官方英语 ASR 提示词、贪心解码和消融实验中的 512 token 上限。CosyVoice2 默认平均全部注意力头。片段合并按语料上最低平均 READ 选择基础系统，再对该系统的帧级 NLL 乘以 0.95。WER 使用 Whisper 的英语文本归一化。

## 文本规范化

四类文本处理逻辑集中在仓库根目录的 `utils/normalizer.py`。各阶段按用途调用，不会依次执行全部规则。

| 入口 | 用途 |
| --- | --- |
| `normalizer.nbest_candidates` | 生成 Whisper 候选去重键，保留原始候选文本 |
| `CosyVoiceTextFrontend.pre_normalize` | Table 1 的 READ 输入预处理。英文采用 HyPoradise 和数字展开，其他语言统一 Unicode 和空格 |
| `normalizer.lm` | Table 2 的 LM 输入清理。可用 `--raw-text` 跳过 |
| `normalizer.wer` | 生成 WER/MER 和 Segment 对齐共用的比较单元。英文使用 Whisper，混合语料按汉字和英文词切分 |
| `CosyVoiceTextFrontend.normalize` | CosyVoice2 分词前处理，保留独立的 `text_normalizer` 钩子和 `text_frontend` 开关 |

## 概率接口

```text
model/
├── audio.py
├── backends/
│   ├── models/__init__.py     # ASRModel
│   ├── whisper.py
│   ├── nemo.py
│   └── qwen_omni.py
└── probability/
    ├── models/__init__.py     # 六个概率抽象
    ├── whisper.py
    ├── cosyvoice.py
    └── qwen.py
```

约定 $x$ 是文字，$y$ 是音频。`model/probability/models/` 中的六个抽象只声明概率接口，不包含模型加载、计分或 chunk 调度。

| 抽象 | 概率 | 实现 | 实现文件 |
|---|---|---|---|
| `TextGivenAudio` | $p(x \mid y)$ | `WhisperTextGivenAudio` | `model/probability/whisper.py` |
| `NextTokenGivenAudio` | $p(x_i \mid x_{<i},y)$ | `WhisperNextTokenGivenAudio` | `model/probability/whisper.py` |
| `TextPrior` | $p(x)$ | `CosyVoice2TextPrior` | `model/probability/cosyvoice.py` |
| `NextTokenPrior` | $p(x_i \mid x_{<i})$ | `CosyVoice2NextTokenPrior` | `model/probability/cosyvoice.py` |
| `AudioGivenText` | $p(y \mid x)$ | `CosyVoice2AudioGivenText` | `model/probability/cosyvoice.py` |
| `NextFrameGivenText` | $p(y_t \mid y_{<t},x_{\le kN})$ | `CosyVoice2NextFrameGivenText` | `model/probability/cosyvoice.py` |

`log_prob` 返回标量 Tensor，使用自然对数。句级概率包括结束事件，对应逐步对数概率之和。
`Audio(waveform, sample_rate)` 将采样率与单声道波形绑定。
逐步接口使用各自后端的编码，Whisper 和 CosyVoice 的文字 ID 不可混用。

### ASR 概率

Whisper 的两个实现共享已有 ASR 权重，直接对指定文字进行解码器计分。
句级计分包含 EOT，不计固定的语言、转录任务和无时间戳提示，不使用 beam 排名分数或长度归一化。
下一文字概率条件于同一段音频和已经给出的文字历史。

```python
from model.backends.whisper import WhisperASR
from model.probability.whisper import WhisperNextTokenGivenAudio, WhisperTextGivenAudio
from model.audio import Audio

asr = WhisperASR("medium", device="cuda", language="en", download_root="weights/whisper")
next_text = WhisperNextTokenGivenAudio(asr)
posterior = WhisperTextGivenAudio(next_text)
observed = Audio(waveform, sample_rate)
log_p = posterior.log_prob("Hello world.", audio=observed)
terms = posterior.log_probs("Hello world.", audio=observed)
```

概率计分要求明确指定多语种模型的语言，音频不超过 Whisper 的 30 秒窗口，文字不能超过解码器上下文。
超过限制会报错，由调用方显式分段；不会静默截断后继续宣称计算了整段概率。
NeMo 和 Qwen 的现有 ASR 适配器继续提供转录。

### 流式音频概率

`CosyVoice2NextFrameGivenText` 负责模型计算和 chunk 调度。
$N$、$M$ 分别是文字和音频 chunk 长度，$(k-1)M<t\le kM$；默认取 CosyVoice2 的 `mix_ratio`（5、15）。
输入按官方 bistream 方式排列：起始标记、文字 chunk、音频 chunk、下一文字 chunk……
文字结束标记可见时，改为 task 标记后接剩余音频历史。

```python
from model.probability.cosyvoice import CosyVoice2NextFrameGivenText

next_frame = CosyVoice2NextFrameGivenText(
    tts, text_chunk_size=N, audio_chunk_size=M,
)
terms = next_frame.log_probs(audio_frames, text=text_ids)
log_p_stream = terms.sum()
```

`tts` 是已加载的 `CosyVoice2AudioGivenText`。`audio_frames` 是编码后的音频 ID，完整序列末尾显式附加 `next_frame.eos_id`。
`text_ids` 使用同一 tokenizer，文字结束时显式附加 `next_frame.text_end_id`。
逐步 `log_prob` 只接收当前已读到的文字和音频历史；完整的 `text_ids` 只由具体类的 `log_probs` 按 chunk 切片。
EOS 必须在序列末尾，未看到文字结束时，音频 EOS 的概率为零。

这里采用固定 chunk 调度：在 N/M 边界切换文字，不随机预测 fill/control 事件；输出在音频 ID 与允许的 EOS 上重新归一化。
因此它表示固定调度下的流式分布，不等同于 CosyVoice 自由选择 fill 时机的解码过程。
`CosyVoice2AudioGivenText` 则保留完整文字的 unistream 计分，两种条件方式不会混用。
音频概率针对编码后的音频序列，不是原始波形密度。

### READ 分数与验证

`eval/scoring.py` 中的 `READScore.frame_scores` 将模型的逐步对数概率转为逐帧 NLL，并排除 EOS；`READScore.score` 累加这些分数。
`CosyVoice2AudioGivenText.log_probs` 包含 EOS，`log_prob` 返回这些项的总和。

测试使用小型 Whisper、Qwen 网络检查原生解码器概率、句级与逐步等价、结束事件和 chunk 因果性，不下载权重：

```bash
docker compose -f scripts/docker-compose.yml run --rm --no-deps -T core \
  python -c 'import unittest; r = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests")); raise SystemExit(not r.wasSuccessful())'
```

### CosyVoice2 文字先验

`model/probability/cosyvoice.py` 提供两个实现，共用 CosyVoice2 检查点 `llm.pt` 中的 Qwen 文字语言模型：

- `CosyVoice2NextTokenPrior`：$\log p(x_i \mid x_{<i})$。
- `CosyVoice2TextPrior`：$\log p(x)=\sum_i\log p(x_i\mid x_{<i})$，包括 EOS。

使用文字输出层 `llm.model.lm_head`，不使用音频输出层 `llm_decoder`。
文字前固定加入配置中的 BOS；EOS 使用 CosyVoice 官方分词器定义的 `<|endoftext|>`，而不是配置文件中的 `<|im_end|>`。
BOS 只是固定上下文，不计分；空文本只计算 EOS 的概率。输入文字不套用聊天模板。
这是 CosyVoice2 `llm.pt` 中经过语音任务训练的 Qwen2 权重所定义的文字先验，并非原始 Qwen base。
`model/probability/qwen.py` 的 `Qwen2BaseTextPrior` 使用架构完全相同的官方 `Qwen/Qwen2-0.5B` base 权重；两者均为 24 层、hidden size 896、14 个注意力头和 2 个 KV 头。

```python
from model.probability.cosyvoice import CosyVoice2NextTokenPrior, CosyVoice2TextPrior

next_prior = CosyVoice2NextTokenPrior(
    "weights/CosyVoice2-0.5B", device="cuda"
)
prior = CosyVoice2TextPrior(next_prior)

log_p = prior.log_prob("Hello world.")       # 标量，包含 EOS
terms = prior.log_probs("Hello world.")     # 每个文字 ID 一项，最后为 EOS

ids = next_prior.tokenizer(
    "Hello world.", add_special_tokens=False, return_tensors="pt"
).input_ids[0]
first = next_prior.log_prob(int(ids[0]), text_prefix=ids[:0])
end = next_prior.log_prob(next_prior.eos_id, text_prefix=ids)
```

如果已经加载 `CosyVoice2AudioGivenText`，可直接复用其权重和分词器：

```python
next_prior = CosyVoice2NextTokenPrior.from_audio_given_text(tts)
prior = CosyVoice2TextPrior(next_prior)
```

两个先验类共享同一个模型，不复制权重；独立加载先验时也不加载音频 tokenizer 或音频生成组件。
逐步接口的 `text_prefix` 是一维整数 Tensor，不含自动加入的 BOS，也不能包含已经结束序列的 EOS。
返回结果均为 CPU 上的标量或一维 Tensor，使用自然对数。

## 同音词局部 READ 实验

`eval/homophones.py` 提供 `get_tongyinci` 和 `tongyin_freq`，支持组合后的词级读音检查、轻声编码和有限数值检查。
可选词表放在 `eval/lexicons/`；未提供时使用 pypinyin、wordfreq 和 jieba 自带词表。
`eval/homophones.py` 的 `make_homophone_pairs(text, start, end)` 做等长替换并复核整句声调。

`exp/homophone_read.py` 从 LibriSpeech test-clean 人工转录中固定选择 5 条，不运行 ASR。
每条替换一个词，并从 CMU 发音词典选择 5 个音素完全一致的候选。
只在 GT 对齐出的同一局部区间计算六个 READ 分数，报告样本 CV：`std(READ) / mean(READ)`。
注意力边界及罕见人名、拼写变体仍需人工复核。

```bash
export READ_ASSETS_ROOT=/mnt/cloudstorfs/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ
docker compose -f scripts/docker-compose.homophones.yml --progress plain build homophones
docker compose -f scripts/docker-compose.homophones.yml run --rm --no-deps -T homophones \
  python -c 'from exp.homophone_read import main; main([])'
```

输出目录为 `exp/results/homophone-local-read-librispeech/`：`cases.json`、`results.jsonl` 和按 5 条 GT 分节的 `report.md`。

## REFLECT 架构

灰色函数名对应[文本规范化](#文本规范化)中的处理步骤。两种实验都用 [`REFLECTScore.select()`](eval/scoring.py) 选择候选。

### Table 1 · 整句重排

[Table 1](exp/reflect_table1.py) 对 Whisper 的 N-best 整句候选分别计算 READ 和 LM 分数，选择融合分数最低的整句。`pre_normalize()` 由 `--normalize` 开启。

![Table 1 整句重排流程，从 Whisper 候选经 CosyVoice2 和 Qwen 评分到最终转写](docs/reflect-table1.svg)

### Table 2 · 分段融合

[Table 2](exp/reflect_table2.py) 先计算四套 ASR 系统的逐帧 READ 分数，再按共同边界分段。图中展示默认的 `gated-bayesian` 模式。每个有分歧的片段先经过声学门控，再按候选的声学和语言分数加权排序，最后拼接各段。`--raw-text` 可跳过 `lm()`。

Table 2 的 `lm` 默认使用 `weights/Qwen2.5-7B`，与 `evaluate` 共用 `lm_qwen25_7b` 阶段名。切换模型时，两步指定相同的 `--lm-stage`，并在 `lm` 阶段用 `--qwen-dir` 指定权重路径。

ASRU-test 的编号不包含会话信息，Table 1 和 Table 2 均按独立音频处理，不使用上一条音频的文本。ASRU 的 LM 缓存名增加 `_isolated` 后缀，需重跑 LM 评分和评测，已有分段可复用。

中英混合语料按汉字和英文词对齐。每个单元的帧区间由覆盖它的 CosyVoice 文本 token 决定，同一个 token 内的多个汉字共享帧区间。为避免复用旧分段，混合语料的 `segments` 和 LM 缓存阶段名增加 `_mer` 后缀。已有 ASR 结果可复用，需依次重跑 `segments`、`lm` 和 `evaluate`。

![Table 2 分段融合流程，从四套 ASR 系统经声学评分、分段对齐、门控和语言评分到最终转写](docs/reflect-table2.svg)

## REFLECT 分数

`TextPrior.normalize_nll(nll, length, alpha)` 按 token 数对语言模型的负对数似然做长度归一化，计算 `nll / max(1, length) ** alpha`。当 `alpha = 0` 时保留原始分数。调参时直接使用缓存的 NLL 和 token 数，无需重新运行语言模型。

`eval/scoring.py` 的 `REFLECTScore` 计算逐帧 `READ - lambda log p(x_i | C, x_<i)`。Qwen token 的语言 NLL 先按字符跨度映射到 CosyVoice 文字 token，再按单调注意力路径分配到音频帧；映射保持语言 NLL 总和不变。`C` 是同一 LibriSpeech chapter 中目标音频之前的连续人工转录。

`exp/reflect_smoke.py` 在 5 条同音替换样本上搜索 lambda，并将结果写入 `exp/results/reflect-smoke/`。该 smoke 实验在同一数据上调参与评估，只验证方法是否能修正构造候选，不估计独立测试集泛化能力。
