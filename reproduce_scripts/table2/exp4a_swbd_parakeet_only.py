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
