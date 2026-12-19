"""
实验目的：在 Docker NeMo 环境中用 parakeet-tdt-0.6b-v2.nemo 推理全量 SWBD-test（hub5e_00，1,766 条），排查 Table 2 SWBD-test NeMo WER 差异是否源于模型版本不同。

原始实验结果（audit_results/swbd_parakeet.jsonl，SWBD-test hub5e_00，指标为 WER%）：
| 模型 | 样本数 | orig WER (%) | no_partial WER (%) |
| --- | ---: | ---: | ---: |
| parakeet-tdt-0.6b-v2.nemo | 1766 | 8.47 | 8.45 |
"""

import json, sys
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from data.corpora import load_corpus
from model.backends.asr import NeMoASR
model = NeMoASR("weights/nemo/parakeet-tdt-0.6b-v2.nemo", device="cuda-fp16")
out = ROOT / ".worktrees/audit-notion-discrepancies/exp/audit_results/swbd_parakeet.jsonl"
with out.open("w", encoding="utf-8") as fh:
    for idx, (uid, audio, sr, ref) in enumerate(load_corpus("SWBD-test", ROOT / "data"), 1):
        hyp = model.asr(audio, sample_rate=sr, n_best=1)[0]
        fh.write(json.dumps({"id": uid, "reference": ref, "texts": [hyp]}, ensure_ascii=False) + "\n")
        if idx % 300 == 0:
            print(f"parakeet: {idx}/1766", flush=True)
print("DONE PARAKEET", flush=True)
