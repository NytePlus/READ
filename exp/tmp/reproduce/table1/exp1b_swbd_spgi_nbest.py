"""
实验目的：在 SWBD-test（hub5e_00）和 SPGI-val（各 n=80，<=30s，seed=42）上配对消融 Whisper large-v3 beam=60 的时间戳/语种开关与去重方式对 Table 1 指标的影响。

原始实验结果（audit_results/exp1b_swbd_spgi_nbest.json，指标为 WER%）：
| 数据集 | 配置 | >=2 占比 | ==5 占比 | 1st | 2nd (has>=2) | 2nd (fb) | 2nd (raw5) | Oracle (dedup) | Oracle (raw5) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SWBD-test (n=80) | with_ts_en | 66/80 | 44/80 | 17.74 | 17.53 | 16.21 | 14.90 | 11.83 | 12.92 |
| SWBD-test (n=80) | no_ts_en | 80/80 | 80/80 | 16.54 | 21.14 | 21.14 | 18.40 | 11.06 | 11.83 |
| SWBD-test (n=80) | no_ts_auto | 80/80 | 80/80 | 16.54 | 21.14 | 21.14 | 18.40 | 11.06 | 11.83 |
| SPGI-val (n=80) | with_ts_en | 74/80 | 35/80 | 3.15 | 5.19 | 4.75 | 3.30 | 1.65 | 2.13 |
| SPGI-val (n=80) | no_ts_en | 80/80 | 80/80 | 2.96 | 4.99 | 4.99 | 3.01 | 1.45 | 1.79 |
| SPGI-val (n=80) | no_ts_auto | 80/80 | 80/80 | 2.96 | 4.99 | 4.99 | 3.01 | 1.45 | 1.79 |
"""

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

@torch.inference_mode()
def main():
    device = "cuda:0"
    model = whisper.load_model("large-v3", device="cpu", download_root=str(ROOT / "weights/whisper"))
    model.half()
    for layer in model.modules():
        if isinstance(layer, LayerNorm):
            layer.float()
    model.to(device).eval()

    configs = [
        ("with_ts_en", dict(language="en", without_timestamps=False)),
        ("no_ts_en", dict(language="en", without_timestamps=True)),
        ("no_ts_auto", dict(language=None, without_timestamps=True)),
    ]
    results = {}

    for ds in ("SWBD-test", "SPGI-val"):
        manifest_ids = [json.loads(l)["id"] for l in (ROOT / "data" / f"{ds}.jsonl").open()]
        rng = random.Random(42)
        picked = set(rng.sample(manifest_ids, min(80, len(manifest_ids))))
        exclude = set(manifest_ids) - picked
        sample = []
        for uid, audio, sr, ref in load_corpus(ds, ROOT / "data", exclude_ids=exclude):
            w = _audio_16k(audio, sr)
            if w.numel() <= 30 * 16000:
                sample.append((uid, w, ref))
        print(f"\n=== {ds} (n={len(sample)}, <=30s, seed=42) ===", flush=True)
        ds_out = {"n": len(sample), "configs": {}}
        for cname, cfg in configs:
            dedup_rows = []
            raw_rows = []
            for uid, w, ref in sample:
                uniq5, raw5 = decode_nbest(model, w, beam_size=60, **cfg)
                dedup_rows.append({"id": uid, "ref": ref, "texts": uniq5})
                raw_rows.append({"id": uid, "ref": ref, "texts": raw5})
            has2 = [r for r in dedup_rows if len(r["texts"]) >= 2]
            has5 = [r for r in dedup_rows if len(r["texts"]) >= 5]
            w1 = wer(((r["ref"], r["texts"][0]) for r in dedup_rows), language="en")
            w2_h = wer(((r["ref"], r["texts"][1]) for r in has2), language="en")
            w2_fb = wer(((r["ref"], r["texts"][1] if len(r["texts"]) >= 2 else r["texts"][0]) for r in dedup_rows), language="en")
            w_ora = wer(((r["ref"], min(r["texts"], key=lambda t: edits(normalizer.wer(r["ref"], "en"), normalizer.wer(t, "en")))) for r in dedup_rows), language="en")
            w2_raw = wer(((r["ref"], r["texts"][1] if len(r["texts"]) >= 2 else r["texts"][0]) for r in raw_rows), language="en")
            w_ora_raw = wer(((r["ref"], min(r["texts"], key=lambda t: edits(normalizer.wer(r["ref"], "en"), normalizer.wer(t, "en")))) for r in raw_rows), language="en")
            stat = {
                "has_ge2": len(has2),
                "has_5": len(has5),
                "1st": w1,
                "2nd_has2": w2_h,
                "2nd_fb": w2_fb,
                "2nd_raw_nodedup": w2_raw,
                "oracle_dedup": w_ora,
                "oracle_raw": w_ora_raw,
            }
            ds_out["configs"][cname] = stat
            print(f"  {cname:12s}: >=2={len(has2):2d}/{len(sample)} ==5={len(has5):2d}/{len(sample)} | 1st={w1} 2nd(has2)={w2_h} 2nd(fb)={w2_fb} 2nd(raw)={w2_raw} ora(dedup)={w_ora} ora(raw)={w_ora_raw}", flush=True)
        results[ds] = ds_out

    out_path = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ/.worktrees/audit-notion-discrepancies/exp/audit_results/exp1b_swbd_spgi_nbest.json")
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\nSaved:", out_path, flush=True)

if __name__ == "__main__":
    main()
