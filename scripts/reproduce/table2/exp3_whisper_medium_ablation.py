"""Controlled ablation of Whisper medium decoding parameters on LS-other, TEDLIUM3-test, SPGI-val."""
import json, random, sys
from pathlib import Path
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))

from data.corpora import load_corpus
from eval.wer import wer
from model.backends.asr import _audio_16k
import whisper
from whisper.model import LayerNorm

@torch.inference_mode()
def main():
    device = "cuda:0"
    model = whisper.load_model("medium", device="cpu", download_root=str(ROOT / "weights/whisper"))
    model.half()
    for layer in model.modules():
        if isinstance(layer, LayerNorm):
            layer.float()
    model.to(device).eval()

    results = {}
    for ds in ("LS-other", "TEDLIUM3-test", "SPGI-val"):
        manifest_ids = [json.loads(l)["id"] for l in (ROOT / "data" / f"{ds}.jsonl").open()]
        rng = random.Random(42)
        picked = set(rng.sample(manifest_ids, min(200, len(manifest_ids))))
        exclude = set(manifest_ids) - picked
        sample = []
        for uid, audio, sr, ref in load_corpus(ds, ROOT / "data", exclude_ids=exclude):
            sample.append((uid, _audio_16k(audio, sr), ref))
        print(f"\n=== {ds} (n={len(sample)}, seed=42) ===", flush=True)

        configs = [
            ("beam5_en", lambda w: model.transcribe(w, language="en", task="transcribe", fp16=True, beam_size=5, verbose=None)["text"].strip()),
            ("greedy_en", lambda w: model.transcribe(w, language="en", task="transcribe", fp16=True, beam_size=None, verbose=None)["text"].strip()),
            ("greedy_auto", lambda w: model.transcribe(w, language=None, task="transcribe", fp16=True, beam_size=None, verbose=None)["text"].strip()),
            ("greedy_t0_en", lambda w: model.transcribe(w, language="en", task="transcribe", fp16=True, temperature=0.0, beam_size=None, verbose=None)["text"].strip()),
            ("greedy_t0_auto", lambda w: model.transcribe(w, language=None, task="transcribe", fp16=True, temperature=0.0, beam_size=None, verbose=None)["text"].strip()),
        ]
        ds_out = {"n": len(sample), "wer": {}}
        for cname, fn in configs:
            pairs = [(ref, fn(w)) for _, w, ref in sample]
            w_val = wer(pairs, language="en")
            ds_out["wer"][cname] = w_val
            print(f"  {cname:16s}: WER={w_val}", flush=True)
        results[ds] = ds_out

    out_path = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/.worktrees/audit-notion-discrepancies/exp/audit_results/exp3_whisper_medium.json")
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\nSaved:", out_path, flush=True)

if __name__ == "__main__":
    main()
