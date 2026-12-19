"""
实验目的：在全量 ASRU-test（16,152 条）上运行 NVIDIA 中文模型 stt_zh_conformer_transducer_large.nemo，全量对齐 Table 2 的 ASRU-test NeMo 指标。

原始实验结果（audit_results/exp4b_asru_zh_nemo_full.jsonl 与 exp4b_asru_zh_nemo_full.log）：
| 模型 | 样本数 | MER (%) | 推理耗时 (s) |
| --- | ---: | ---: | ---: |
| stt_zh_conformer_transducer_large.nemo | 16152 | 20.99 | 1273.9 |
"""

import json, sys, time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from data.corpora import load_corpus
from model.backends.asr import NeMoASR

def main():
    t0 = time.time()
    out = ROOT / ".worktrees/audit-notion-discrepancies/exp/audit_results/exp4b_asru_zh_nemo_full.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    model = NeMoASR("weights/nemo/stt_zh_conformer_transducer_large.nemo", device="cuda")
    n = 0
    with out.open("w", encoding="utf-8") as fh:
        for uid, audio, sr, ref in load_corpus("ASRU-test", ROOT / "data"):
            hyp = model.asr(audio, sample_rate=sr, n_best=1)[0]
            fh.write(json.dumps({"id": uid, "reference": ref, "texts": [hyp]}, ensure_ascii=False) + "\n")
            n += 1
            if n % 1000 == 0:
                print(f"  asru_zh_nemo: {n}/16152 ({time.time()-t0:.1f}s)", flush=True)
    print(f"DONE asru_zh_nemo_full: n={n} elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
