"""Full / large-sample Whisper medium decode alignment on TEDLIUM3-test, LS-other, SPGI-val."""
import argparse, json, random, sys, time
from pathlib import Path
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
WT = ROOT / ".worktrees/audit-notion-discrepancies"
sys.path.insert(0, str(WT))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))

from data.corpora import load_corpus
from eval.wer import wer, edits
from utils import normalizer
from model.backends.asr import _audio_16k
from model.models import Audio
import whisper
from whisper.model import LayerNorm

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=["greedy_auto", "decode_auto"])
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    model = whisper.load_model("medium", device="cpu", download_root=str(ROOT / "weights/whisper"))
    model.half()
    for layer in model.modules():
        if isinstance(layer, LayerNorm):
            layer.float()
    model.to(device).eval()

    manifest_ids = [json.loads(l)["id"] for l in (ROOT / "data" / f"{args.dataset}.jsonl").open()]
    exclude = None
    if args.max_samples > 0 and args.max_samples < len(manifest_ids):
        rng = random.Random(42)
        picked = set(rng.sample(manifest_ids, args.max_samples))
        exclude = set(manifest_ids) - picked

    items = []
    for uid, audio, sr, ref in load_corpus(args.dataset, ROOT / "data", exclude_ids=exclude):
        items.append((uid, _audio_16k(Audio(audio, sr)), ref))
    print(f"Loaded {args.dataset}: n={len(items)} ({time.time()-t0:.1f}s)", flush=True)

    def run_mode(mode, w):
        if mode == "greedy_auto":
            return model.transcribe(w, language=None, task="transcribe", fp16=True, beam_size=None, verbose=None)["text"].strip()
        if mode == "greedy_t0_auto":
            return model.transcribe(w, language=None, task="transcribe", fp16=True, temperature=0.0, beam_size=None, verbose=None)["text"].strip()
        if mode == "no_ts_auto":
            return model.transcribe(w, language=None, task="transcribe", fp16=True, beam_size=None, without_timestamps=True, verbose=None)["text"].strip()
        if mode == "decode_auto":
            audio_pad = whisper.pad_or_trim(w)
            mel = whisper.log_mel_spectrogram(audio_pad, n_mels=model.dims.n_mels).to(device)
            return whisper.decode(model, mel, whisper.DecodingOptions(language=None, fp16=True)).text.strip()
        if mode == "decode_en":
            audio_pad = whisper.pad_or_trim(w)
            mel = whisper.log_mel_spectrogram(audio_pad, n_mels=model.dims.n_mels).to(device)
            return whisper.decode(model, mel, whisper.DecodingOptions(language="en", fp16=True)).text.strip()
        raise ValueError(mode)

    summary = {"dataset": args.dataset, "n": len(items), "wer": {}}
    for mode in args.modes:
        tm = time.time()
        pairs = []
        top_errs = []
        for idx, (uid, w, ref) in enumerate(items, 1):
            hyp = run_mode(mode, w)
            pairs.append((ref, hyp))
            rw, hw = normalizer.wer(ref), normalizer.wer(hyp)
            e = edits(rw, hw)
            if e >= 10:
                top_errs.append((e, len(rw), uid, ref[:60], hyp[:60]))
            if idx % 400 == 0:
                print(f"  [{args.dataset} {mode}] {idx}/{len(items)} ({time.time()-tm:.1f}s)", flush=True)
        w_val = wer(pairs)
        summary["wer"][mode] = w_val
        top_errs.sort(reverse=True)
        print(f"=== {args.dataset} (n={len(items)}) {mode}: WER={w_val} (elapsed={time.time()-tm:.1f}s, big_err>=10: {len(top_errs)}) ===", flush=True)
        for x in top_errs[:5]:
            print("   ", x, flush=True)

    out_path = WT / "exp/audit_results" / f"exp3b_medium_{args.dataset}_{len(items)}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved:", out_path, flush=True)

if __name__ == "__main__":
    main()
