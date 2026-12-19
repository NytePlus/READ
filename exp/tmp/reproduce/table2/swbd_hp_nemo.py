"""
实验目的：在精确回配的全量 SWBD-test-HP（1,842 条）上运行 stt_en_fastconformer_transducer_large.nemo，复现 Table 2 的 SWBD-test NeMo 单模型指标。

原始实验结果（swbd_align/preds/t2_nemo.jsonl，n=1842）：
| 评估参考文本 | 样本数 | NeMo WER (%) |
| --- | ---: | ---: |
| HyPoradise text (reference) | 1842 | 6.07 |
| SWBD1 raw_swbd_text | 1842 | 5.88 |
"""

import json, sys
from pathlib import Path
import soundfile as sf, torch
from torchaudio.functional import resample

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from model.backends.asr import NeMoASR

MANIFEST = ROOT / ".worktrees/audit-notion-discrepancies/exp/swbd_align/SWBD-test-HP.jsonl"
OUT = ROOT / ".worktrees/audit-notion-discrepancies/exp/swbd_align/preds/t2_nemo.jsonl"
model = NeMoASR("weights/nemo/stt_en_fastconformer_transducer_large.nemo", device="cuda")
last_p = rec = None
with MANIFEST.open() as fin, OUT.open("w", encoding="utf-8") as fout:
    for idx, line in enumerate(fin, 1):
        row = json.loads(line)
        p = ROOT / "data" / row["audio"]
        if p != last_p:
            vals, rate = sf.read(p, dtype="float32", always_2d=True)
            mono = torch.from_numpy(vals.mean(axis=1))
            rec = mono if rate == 16000 else resample(mono, rate, 16000)
            last_p = p
        s = max(0, int(round(row["start"] * 16000)))
        e = min(len(rec), int(round(row["end"] * 16000)))
        if e <= s: continue
        hyp = model.asr(rec[s:e], sample_rate=16000, n_best=1)[0]
        fout.write(json.dumps({"id": row["id"], "reference": row["text"], "texts": [hyp]}, ensure_ascii=False) + "\n")
        if idx % 300 == 0:
            print(f"  nemo_hp: {idx}/1842", flush=True)
print("DONE NEMO HP", flush=True)
