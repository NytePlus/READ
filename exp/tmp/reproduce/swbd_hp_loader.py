"""
实验目的：作为 SWBD-test-HP 复现实验的共享分片音频加载器，按起止时间戳从 SWBD1 切分并重采样至 16kHz 单声道波形。

数据回配结果（SWBD-test-HP.jsonl）：
| 数据项 | 数值 | 说明 |
| --- | ---: | --- |
| HyPoradise 源条目（HP-v0/test/test_swbd.json） | 2000 | 论文 Table 1 / Table 2 SWBD-test 同源文本集 |
| 精确回配 SWBD1 (swb1) 音频条数 | 1842 | 92.1% 匹配率，输出 16kHz 单声道，支持按分片迭代 |
"""

import json
from pathlib import Path
import soundfile as sf, torch
from torchaudio.functional import resample

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
DATA_ROOT = ROOT / "data"
MANIFEST = ROOT / ".worktrees/audit-notion-discrepancies/exp/swbd_align/SWBD-test-HP.jsonl"

def iter_swbd_hp(shard_index=0, num_shards=1):
    last_path = None
    recording = None
    with MANIFEST.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i % num_shards != shard_index:
                continue
            row = json.loads(line)
            path = DATA_ROOT / row["audio"]
            if path != last_path:
                vals, rate = sf.read(path, dtype="float32", always_2d=True)
                mono = torch.from_numpy(vals.mean(axis=1))
                recording = mono if rate == 16000 else resample(mono, rate, 16000)
                last_path = path
            s = max(0, int(round(row["start"] * 16000)))
            e = min(len(recording), int(round(row["end"] * 16000)))
            if e <= s:
                continue
            yield row["id"], recording[s:e].clone(), 16000, row["text"], row["raw_swbd_text"]
