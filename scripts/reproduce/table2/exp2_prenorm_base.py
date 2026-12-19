"""Verify whether text pre-normalization (*_prenormed) fixes CosyVoice2 base system selection on SPGI-val and LS-other."""
import json, math, random, re, sys
from pathlib import Path
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model/vendor/CosyVoice"))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))

from data.corpora import load_corpus
from eval.wer import wer
from utils.normalizer import wer_normalizer
from model.cosyvoice_backend import CosyVoice2AudioGivenText

SYSTEMS = ("large-v3", "medium", "nemo", "omni")

def load_stage(ds, stage):
    rows = {}
    for f in sorted((ROOT / "exp/results/predictions-selected" / ds).glob(f"{stage}.*.jsonl")):
        with f.open() as fh:
            for line in fh:
                if line.endswith("\n"):
                    r = json.loads(line)
                    rows[r["id"]] = r
    return rows

def strip_punct_lower(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[^\w\s\x27]", " ", t)
    return " ".join(t.split())

def main():
    device = "cuda:0"
    model = CosyVoice2AudioGivenText(str(ROOT / "weights/CosyVoice2-0.5B"), device=device)
    norm = wer_normalizer()
    out_summary = {}

    for ds in ("SPGI-val", "LS-other"):
        sys_rows = {s: load_stage(ds, s) for s in SYSTEMS}
        all_ids = sorted(sys_rows["large-v3"].keys())
        rng = random.Random(42)
        sample_ids = set(rng.sample(all_ids, min(300, len(all_ids))))

        modes = ("raw", "lower_nopunct", "whisper_norm")
        totals = {m: {s: 0.0 for s in SYSTEMS} for m in modes}
        count = 0
        exclude = set(all_ids) - sample_ids
        for uid, audio, sr, ref in load_corpus(ds, ROOT / "data", exclude_ids=exclude):
            if uid not in sample_ids:
                continue
            for s in SYSTEMS:
                raw_t = sys_rows[s][uid]["texts"][0]
                texts_by_mode = {
                    "raw": raw_t,
                    "lower_nopunct": strip_punct_lower(raw_t) or raw_t,
                    "whisper_norm": norm(raw_t) or raw_t,
                }
                cache = {}
                for m, txt in texts_by_mode.items():
                    if txt not in cache:
                        nll = float(model.frame_scores(audio, text=txt, sample_rate=sr, align=False)[0].sum())
                        cache[txt] = nll
                    totals[m][s] += cache[txt]
            count += 1
            if count % 50 == 0:
                print(f"[{ds}] scored {count}/{len(sample_ids)}", flush=True)

        print(f"\n=== {ds} (n={count}, seed=42) ===", flush=True)
        ds_res = {"n": count, "single_wer": {}, "modes": {}}
        for s in SYSTEMS:
            ds_res["single_wer"][s] = wer(
                ((sys_rows[s][uid]["reference"], sys_rows[s][uid]["texts"][0]) for uid in sample_ids),
                language="en",
            )
        print("  Single WER:", ds_res["single_wer"], flush=True)
        for m in modes:
            means = {s: round(totals[m][s] / count, 2) for s in SYSTEMS}
            best = min(SYSTEMS, key=lambda s: totals[m][s])
            ds_res["modes"][m] = {"mean_nll": means, "chosen_base": best}
            print(f"  {m:14s}: mean_NLL={means}  -> chosen_base={best}", flush=True)
        out_summary[ds] = ds_res

    out_path = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/.worktrees/audit-notion-discrepancies/exp/audit_results/exp2_prenorm_base.json")
    out_path.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False))
    print("\nSaved:", out_path, flush=True)

if __name__ == "__main__":
    main()
