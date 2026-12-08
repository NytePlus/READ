# READ 论文复现

复现 LS-clean、LS-other 和 TEDLIUM3-test。Table 1 输出首选、第二候选、READ 重排和 Oracle 的语料级 WER。Whisper large-v3 用 beam 60 生成候选，去掉标点、大小写和时间戳造成的重复后保留至多五条。READ 和 Oracle 在全部保留候选上选择。Table 2 输出四路 ASR 的 WER 和按 READ 分数合并后的片段级 WER。

项目位于 `d6-xiaoyu.gu` 的 `~/workspace/wcc_workspace/READ`。完整测试的两张表写入 `exp/results/READ.md`。每个阶段写入独立的 JSONL 文件，可从已完成的样本继续。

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
├── scripts/                   # 运行脚本、Docker Compose 和依赖
└── weights/                   # ASR 权重、CosyVoice2 权重和 tokenizer
```

从项目根目录运行以下命令。

```bash
python3 -m data.corpora
docker compose -f scripts/docker-compose.yml build
READ_GPU=1 ./scripts/run_reproduction.sh all
./scripts/run_reproduction.sh report
```

`READ_RUNTIME=cluster` 使用项目内验证过的集群 Python 环境。默认用 `.whisper312/bin/python`。NeMo 优先使用已构建的 Compose 镜像，集群 Python 环境为 `.nemo312/bin/python`。可以用 `READ_PYTHON`、`READ_NEMO_PYTHON` 和 `READ_OMNI_PYTHON` 指定解释器。当前全量运行采用 `READ_NEMO_DEVICE=cpu READ_OMNI_DEVICE=cpu READ_OMNI_SHARDS=2`，续跑使用相同的设备配置和分片数。`python -m exp.reproduce --help` 列出单阶段运行、数据集、分片和输出目录选项。

论文没有列出 NeMo checkpoint、Qwen2.5-Omni 规格与提示词、用于对齐的注意力头。本次选择 Parakeet TDT 0.6B v2、Qwen2.5-Omni 3B 和直接转录提示词。CosyVoice2 默认平均全部注意力头。片段合并按语料上最低平均 READ 选择基础系统，再对该系统的帧级 NLL 乘以 0.95。CosyVoice2 和 Whisper 对超过 30 秒的录音按相邻窗口处理。WER 使用 Whisper 的英语文本归一化。
