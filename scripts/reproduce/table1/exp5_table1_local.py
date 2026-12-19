"""Paired Table 1 N-best ablation across LS-other, TEDLIUM3-test, SWBD-test, SPGI-val (n=100 each, seed=42) with exact paired baseline."""
import json, random, sys
from pathlib import Path
from types import MethodType
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))

from data.corpora import load_corpus
from eval.wer import edits, wer
from utils import normalizer
from model.backends.asr import _audio_16k, _unique_ranked, _update_whisper_beams
import whisper
from whisper import DecodingOptions, log_mel_spectrogram, pad_or_trim
from whisper.decoding import DecodingTask
from whisper.model import LayerNorm

def load_saved_nbest(ds):
    for sub in ("predictions-selected", "predictions"):
        p = ROOT / "exp/results" / sub / ds
        files = sorted(p.glob("nbest.*.jsonl"))
        if files:
            rows = {}
            for f in files:
                for line in f.open():
                    if line.endswith("\n"):
                        r = json.loads(line)
                        rows[r["id"]] = r
            return rows, sub
    return {}, None

def decode_nbest(model, waveform, *, beam_size=60, language="en", without_timestamps=False):
    mel = log_mel_spectrogram(pad_or_trim(waveform), n_mels=model.dims.n_mels)
    mel = mel.to(model.decoder.token_embedding.weight.device)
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
    raw_cands = []

    class Capture:
        def rank(self, groups, group_scores):
            tokens, scores = groups[0], group_scores[0]
            for seq, lp in zip(tokens, scores, strict=True):
                tids = seq.tolist()
                txt = task.tokenizer.decode(tids).strip()
                raw_cands.append((float(lp) / max(1, len(tids)), txt))
            return ranker.rank(groups, group_scores)

    def share_audio(module, args):
        q, xa = args
        return q, xa[:1]

    task.sequence_ranker = Capture()
    hooks = [b.cross_attn.register_forward_pre_hook(share_audio) for b in model.decoder.blocks]
    try:
        task.run(mel.unsqueeze(0))
    finally:
        for h in hooks:
            h.remove()

    uniq = _unique_ranked(raw_cands, 5)
    raw_top5 = [t for _, t in sorted(raw_cands, key=lambda x: x[0], reverse=True)[:5]]
    return [t for _, t in uniq], raw_top5

def eval_rows(rows):
    has2 = [r for r in rows if len(r["texts"]) >= 2]
    has5 = [r for r in rows if len(r["texts"]) >= 5]
    return {
        "n": len(rows),
        "has_ge2": len(has2),
        "has_5": len(has5),
        "1st": wer(((r["ref"], r["texts"][0]) for r in rows), language="en"),
        "2nd_has2": wer(((r["ref"], r["texts"][1]) for r in has2), language="en"),
        "2nd_fb": wer(((r["ref"], r["texts"][1] if len(r["texts"]) >= 2 else r["texts"][0]) for r in rows), language="en"),
        "oracle": wer(((r["ref"], min(r["texts"], key=lambda t: edits(normalizer.wer(r["ref"], "en"), normalizer.wer(t, "en")))) for r in rows), language="en"),
    }

@torch.inference_mode()
def main():
    device = "cuda:0"
    model = whisper.load_model("large-v3", device="cpu", download_root=str(ROOT / "weights/whisper"))
    model.half()
    for layer in model.modules():
        if isinstance(layer, LayerNorm):
            layer.float()
    model.to(device).eval()

    summary = {}
    for ds in ("LS-other", "TEDLIUM3-test", "SWBD-test", "SPGI-val"):
        saved, saved_src = load_saved_nbest(ds)
        manifest_ids = [json.loads(l)["id"] for l in (ROOT / "data" / f"{ds}.jsonl").open()]
        rng = random.Random(42)
        picked = set(rng.sample(manifest_ids, min(100, len(manifest_ids))))
        exclude = set(manifest_ids) - picked
        sample = []
        for uid, audio, sr, ref in load_corpus(ds, ROOT / "data", exclude_ids=exclude):
            w = _audio_16k(audio, sr)
            if w.numel() <= 30 * 16000:
                sample.append((uid, w, ref))
        base_rows = [{"id": uid, "ref": ref, "texts": saved[uid]["texts"]} for uid, _, ref in sample if uid in saved]
        base_stat = eval_rows(base_rows)
        print(f"\n=== {ds} (n={len(sample)}, seed=42) ===", flush=True)
        print(f"  saved_baseline : {base_stat}", flush=True)
        ds_res = {"n": len(sample), "saved_baseline": base_stat, "configs": {}}
        for cname, cfg in [("with_ts_en", dict(language="en", without_timestamps=False)), ("no_ts_en", dict(language="en", without_timestamps=True))]:
            d_rows, r_rows = [], []
            for uid, w, ref in sample:
                u5, r5 = decode_nbest(model, w, beam_size=60, **cfg)
                d_rows.append({"id": uid, "ref": ref, "texts": u5})
                r_rows.append({"id": uid, "ref": ref, "texts": r5})
            d_stat = eval_rows(d_rows)
            r_stat = eval_rows(r_rows)
            ds_res["configs"][cname] = {"dedup": d_stat, "raw_top5": r_stat}
            print(f"  {cname:10s} dedup   : {d_stat}", flush=True)
            print(f"  {cname:10s} raw_top5: {r_stat}", flush=True)
        summary[ds] = ds_res
        out_path = ROOT / ".worktrees/audit-notion-discrepancies/exp/audit_results/exp5_table1_local.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nALL DONE!", flush=True)

if __name__ == "__main__":
    main()
