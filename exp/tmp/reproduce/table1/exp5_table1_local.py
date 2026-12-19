"""
实验目的：在 LS-other、TEDLIUM3-test、SWBD-test（hub5e_00）和 SPGI-val（各 n=100，seed=42）上以同子集 saved_baseline 为基线，配对消融时间戳开关（with_ts_en / no_ts_en）与候选去重（dedup / raw_top5）对 Table 1 的影响。

原始实验结果（audit_results/exp5_table1_local.json，指标为 WER%）：
| 数据集 (n=100) | 配置 | >=2 占比 | ==5 占比 | 1st | 2nd (has>=2) | 2nd (fb) | Oracle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LS-other | saved_baseline | 84/100 | 63/100 | 3.43 | 10.76 | 9.68 | 2.14 |
| LS-other | with_ts_en dedup | 84/100 | 63/100 | 3.43 | 10.76 | 9.68 | 2.14 |
| LS-other | with_ts_en raw_top5 | 100/100 | 100/100 | 3.43 | 4.41 | 4.41 | 2.82 |
| LS-other | no_ts_en dedup | 100/100 | 99/100 | 3.49 | 7.41 | 7.41 | 2.14 |
| LS-other | no_ts_en raw_top5 | 100/100 | 100/100 | 3.49 | 4.47 | 4.47 | 2.39 |
| TEDLIUM3-test | saved_baseline | 81/100 | 38/100 | 3.48 | 7.52 | 5.98 | 2.49 |
| TEDLIUM3-test | with_ts_en dedup | 81/100 | 38/100 | 3.48 | 7.52 | 5.98 | 2.49 |
| TEDLIUM3-test | with_ts_en raw_top5 | 100/100 | 100/100 | 3.48 | 3.60 | 3.60 | 3.05 |
| TEDLIUM3-test | no_ts_en dedup | 100/100 | 92/100 | 3.88 | 6.10 | 6.10 | 2.38 |
| TEDLIUM3-test | no_ts_en raw_top5 | 100/100 | 100/100 | 3.88 | 4.24 | 4.24 | 2.77 |
| SWBD-test | saved_baseline | 82/100 | 51/100 | 15.74 | 16.89 | 15.56 | 10.66 |
| SWBD-test | with_ts_en dedup | 82/100 | 51/100 | 15.82 | 16.58 | 15.31 | 10.58 |
| SWBD-test | with_ts_en raw_top5 | 100/100 | 100/100 | 15.82 | 14.02 | 14.02 | 11.44 |
| SWBD-test | no_ts_en dedup | 100/100 | 100/100 | 15.31 | 19.26 | 19.26 | 9.80 |
| SWBD-test | no_ts_en raw_top5 | 100/100 | 100/100 | 15.31 | 16.94 | 16.94 | 10.66 |
| SPGI-val | saved_baseline | 90/100 | 46/100 | 3.08 | 4.90 | 4.48 | 1.60 |
| SPGI-val | with_ts_en dedup | 91/100 | 46/100 | 3.08 | 5.00 | 4.59 | 1.60 |
| SPGI-val | with_ts_en raw_top5 | 100/100 | 100/100 | 3.08 | 3.27 | 3.27 | 2.22 |
| SPGI-val | no_ts_en dedup | 100/100 | 100/100 | 2.92 | 5.14 | 5.14 | 1.44 |
| SPGI-val | no_ts_en raw_top5 | 100/100 | 100/100 | 2.92 | 3.04 | 3.04 | 1.91 |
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
