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
