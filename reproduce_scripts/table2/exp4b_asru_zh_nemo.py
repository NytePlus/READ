"""Run Mandarin NeMo (stt_zh_conformer_transducer_large.nemo) on 500 random ASRU-test utterances (seed=42)."""
import json, random, sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from data.corpora import load_corpus
from model.backends.asr import NeMoASR

def main():
    manifest_ids = [json.loads(l)["id"] for l in (ROOT / "data/ASRU-test.jsonl").open()]
    rng = random.Random(42)
    picked = set(rng.sample(manifest_ids, 500))
    exclude = set(manifest_ids) - picked
    model = NeMoASR("weights/nemo/stt_zh_conformer_transducer_large.nemo", device="cuda")
    out = ROOT / ".worktrees/audit-notion-discrepancies/exp/audit_results/exp4b_asru_zh_nemo_500.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for idx, (uid, audio, sr, ref) in enumerate(load_corpus("ASRU-test", ROOT / "data", exclude_ids=exclude), 1):
            hyp = model.asr(audio, sample_rate=sr, n_best=1)[0]
            fh.write(json.dumps({"id": uid, "reference": ref, "texts": [hyp]}, ensure_ascii=False) + "\n")
            if idx % 100 == 0:
                print(f"  asru_zh_nemo: {idx}/500", flush=True)
    print("DONE ASRU ZH NEMO", flush=True)

if __name__ == "__main__":
    main()
