"""Diagnose why paper Table 1 gets -20% READ gain on TEDLIUM3 / SWBD-test-HP (beam=60, ts, ranker, text_frontend=True)."""
import argparse, json, random, sys, time
from pathlib import Path
from types import MethodType
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
WT = ROOT / ".worktrees/audit-notion-discrepancies"
sys.path.insert(0, str(WT))
sys.path.insert(0, str(ROOT / "model/vendor/CosyVoice"))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))

from data.corpora import load_corpus
from eval.wer import wer, edits
from utils import normalizer
from model.backends.asr import _audio_16k, _update_whisper_beams, _unique_ranked
from model.cosyvoice_backend import CosyVoice2AudioGivenText
from model.models import Audio
from exp.swbd_align.loader import iter_swbd_hp
import whisper
from whisper import DecodingOptions, log_mel_spectrogram, pad_or_trim
from whisper.decoding import DecodingTask
from whisper.model import LayerNorm

def decode_all_beams(model, waveform, *, language, without_timestamps, beam_size=60):
    mel = log_mel_spectrogram(pad_or_trim(waveform), n_mels=model.dims.n_mels).to(model.device)
    options = DecodingOptions(
        language=language,
        task="transcribe",
        fp16=True,
        temperature=0.0,
        beam_size=beam_size,
        without_timestamps=without_timestamps,
    )
    task = DecodingTask(model, options)
    task.decoder.update = MethodType(_update_whisper_beams, task.decoder)
    ranker = task.sequence_ranker
    captured = []

    class Capture:
        def rank(self, groups, group_scores):
            tokens, scores = groups[0], group_scores[0]
            for seq, lp in zip(tokens, scores, strict=True):
                txt = task.tokenizer.decode(seq.tolist()).strip()
                captured.append((float(lp), len(seq), txt))
            return ranker.rank(groups, group_scores)

    def share_audio(module, args):
        q, enc = args
        return q, enc[:1]

    task.sequence_ranker = Capture()
    hooks = [b.cross_attn.register_forward_pre_hook(share_audio) for b in model.decoder.blocks]
    try:
        task.run(mel.unsqueeze(0))
    finally:
        for h in hooks:
            h.remove()
    return captured

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["TEDLIUM3-test", "SWBD-test-HP"])
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    if args.dataset == "SWBD-test-HP":
        all_items = [(uid, audio, sr, ref) for uid, audio, sr, ref, _ in iter_swbd_hp()]
        rng = random.Random(42)
        items = rng.sample(all_items, min(args.n, len(all_items)))
    else:
        ids = [json.loads(l)["id"] for l in (ROOT / "data" / f"{args.dataset}.jsonl").open()]
        rng = random.Random(42)
        picked = set(rng.sample(ids, min(args.n, len(ids))))
        items = [(uid, audio, sr, ref) for uid, audio, sr, ref in load_corpus(args.dataset, ROOT / "data", exclude_ids=set(ids) - picked)]
    # Keep <=30s for clean single-window comparison
    items = [(u, _audio_16k(Audio(a, sr)), sr, r) for u, a, sr, r in items if len(a) / sr <= 30.0]
    print(f"Loaded {args.dataset}: n={len(items)} <=30s ({time.time()-t0:.1f}s)", flush=True)

    wmodel = whisper.load_model("large-v3", device="cpu", download_root=str(ROOT / "weights/whisper"))
    wmodel.half()
    for m in wmodel.modules():
        if isinstance(m, LayerNorm):
            m.float()
    wmodel.to("cuda:0").eval()

    decoded = {}
    for cfg_name, lang, no_ts in [("no_ts_auto", None, True), ("with_ts_auto", None, False)]:
        tc = time.time()
        decoded[cfg_name] = []
        for idx, (uid, wav, sr, ref) in enumerate(items, 1):
            beams = decode_all_beams(wmodel, wav, language=lang, without_timestamps=no_ts, beam_size=60)
            decoded[cfg_name].append(beams)
            if idx % 50 == 0:
                print(f"  [{cfg_name}] decode {idx}/{len(items)} ({time.time()-tc:.1f}s)", flush=True)

    del wmodel
    torch.cuda.empty_cache()

    cv = CosyVoice2AudioGivenText(str(ROOT / "weights/CosyVoice2-0.5B"), device="cuda:0", text_frontend=True)
    for cfg_name in ("no_ts_auto", "with_ts_auto"):
        for rank_mode in ("avg_lp", "sum_lp"):
            for sel_mode in ("raw5", "uniq5"):
                refs, hyps_list, scores_list = [], [], []
                for (uid, wav, sr, ref), beams in zip(items, decoded[cfg_name]):
                    if rank_mode == "avg_lp":
                        scored = [(lp / max(1, ln), txt) for lp, ln, txt in beams]
                    else:
                        scored = [(lp, txt) for lp, ln, txt in beams]
                    scored.sort(key=lambda x: x[0], reverse=True)
                    if sel_mode == "raw5":
                        cands = [t for _, t in scored[:5]]
                    else:
                        cands = [t for _, t in _unique_ranked(scored, 5)]
                    if not cands:
                        cands = [""]
                    sc = [float(cv.frame_scores(Audio(wav, 16000), text=c)[0].sum()) for c in cands]
                    refs.append(ref); hyps_list.append(cands); scores_list.append(sc)

                w1 = wer((r, h[0]) for r, h in zip(refs, hyps_list))
                w2 = wer((r, h[1] if len(h) > 1 else h[0]) for r, h in zip(refs, hyps_list))
                ora_e = sum(min(edits(normalizer.wer(r), normalizer.wer(t)) for t in h) for r, h in zip(refs, hyps_list))
                tot_w = sum(len(normalizer.wer(r)) for r in refs)
                ora = f"{100*ora_e/tot_w:.2f}"
                read_str = []
                for w in (1.00, 0.99, 0.98, 0.95):
                    sel = []
                    for h, sc in zip(hyps_list, scores_list):
                        adj = [sc[0] * w] + sc[1:]
                        sel.append(h[min(range(len(adj)), key=adj.__getitem__)])
                    read_str.append(f"w{w:.2f}={wer(zip(refs, sel))}")
                print(f"=== {args.dataset} {cfg_name:12s} {rank_mode:6s} {sel_mode:5s} | 1st={w1} 2nd={w2} ora={ora} | " + " ".join(read_str) + " ===", flush=True)

if __name__ == "__main__":
    main()
