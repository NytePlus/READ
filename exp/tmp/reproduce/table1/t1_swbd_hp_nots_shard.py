"""
实验目的：在全量 SWBD-test-HP（1,842 条）上分片运行 Whisper large-v3 beam=60（no_ts_auto），同时生成 avg_lp（raw5 / uniq5）与 sum_lp（sum_raw5）三组候选并用 CosyVoice2（text_frontend=True）打分，全量验证 Table 1 对齐效果。

原始实验结果（t1_full/preds/SWBD-test-HP.no_ts_auto.{0..3}-of-4.jsonl，n=1842，指标为 WER%）：
| 候选模式 | 排序方式 | 1st | 2nd | Oracle | w=1.00 | w=0.99 | w=0.98 | w=0.97 | w=0.95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw5 | avg_lp | 15.51 | 15.85 | 11.54 | 13.97 | 13.89 | 14.06 | 14.35 | 14.73 |
| uniq5 | avg_lp | 15.51 | 17.10 | 10.40 | 14.05 | 13.62 | 13.71 | 13.93 | 14.47 |
| sum_raw5 | sum_lp | 17.60 | 17.73 | 11.96 | 14.07 | 14.06 | 14.27 | 14.60 | 15.05 |
"""

import argparse, json, sys, time
from pathlib import Path
from types import MethodType
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
WT = ROOT / ".worktrees/audit-notion-discrepancies"
sys.path.insert(0, str(WT))
sys.path.insert(0, str(ROOT / "model/vendor/CosyVoice"))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))

from exp.swbd_align.loader import iter_swbd_hp
from model.backends.asr import _audio_16k, _update_whisper_beams, _unique_ranked
from model.cosyvoice_backend import CosyVoice2AudioGivenText
from model.models import Audio
import whisper
from whisper import DecodingOptions, log_mel_spectrogram, pad_or_trim
from whisper.audio import N_SAMPLES
from whisper.decoding import DecodingTask
from whisper.model import LayerNorm

def decode_chunk_both(model, wav, beam_size=60):
    mel = log_mel_spectrogram(pad_or_trim(wav), n_mels=model.dims.n_mels).to(model.device)
    options = DecodingOptions(language=None, task="transcribe", fp16=True, temperature=0.0, beam_size=beam_size, without_timestamps=True)
    task = DecodingTask(model, options)
    task.decoder.update = MethodType(_update_whisper_beams, task.decoder)
    ranker = task.sequence_ranker
    captured = []

    class Capture:
        def rank(self, groups, group_scores):
            tokens, scores = groups[0], group_scores[0]
            for seq, lp in zip(tokens, scores, strict=True):
                captured.append((float(lp), len(seq), task.tokenizer.decode(seq.tolist()).strip()))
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
    avg_sorted = sorted(((lp / max(1, ln), txt) for lp, ln, txt in captured), key=lambda x: x[0], reverse=True)
    sum_sorted = sorted(((lp, txt) for lp, ln, txt in captured), key=lambda x: x[0], reverse=True)
    return avg_sorted, sum_sorted

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    args = ap.parse_args()

    t0 = time.time()
    items = [(uid, _audio_16k(Audio(a, sr)), ref) for uid, a, sr, ref, _ in iter_swbd_hp(args.shard_index, args.num_shards)]
    print(f"[SWBD-test-HP shard {args.shard_index}/{args.num_shards}] loaded {len(items)} items ({time.time()-t0:.1f}s)", flush=True)

    wmodel = whisper.load_model("large-v3", device="cpu", download_root=str(ROOT / "weights/whisper"))
    wmodel.half()
    for m in wmodel.modules():
        if isinstance(m, LayerNorm):
            m.float()
    wmodel.to("cuda:0").eval()

    decoded = []
    for idx, (uid, wav, ref) in enumerate(items, 1):
        chunks = list(wav.split(N_SAMPLES))
        avg_cands, sum_cands = decode_chunk_both(wmodel, chunks[0], beam_size=60)
        raw5 = [t for _, t in avg_cands[:5]]
        uniq5 = [t for _, t in _unique_ranked(avg_cands, 5)]
        sum_raw5 = [t for _, t in sum_cands[:5]]
        decoded.append((uid, ref, raw5, uniq5, sum_raw5))
        if idx % 100 == 0:
            print(f"  [SWBD s{args.shard_index}] decode {idx}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    del wmodel
    torch.cuda.empty_cache()

    cv = CosyVoice2AudioGivenText(str(ROOT / "weights/CosyVoice2-0.5B"), device="cuda:0", text_frontend=True)
    out_path = WT / "exp/t1_full/preds" / f"SWBD-test-HP.no_ts_auto.{args.shard_index}-of-{args.num_shards}.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, ((uid, wav, _), (_, ref, raw5, uniq5, sum_raw5)) in enumerate(zip(items, decoded), 1):
            cache = {}
            def score_txt(t):
                if t not in cache:
                    cache[t] = float(cv.frame_scores(Audio(wav, 16000), text=t)[0].sum())
                return cache[t]
            fh.write(json.dumps({
                "id": uid, "reference": ref,
                "raw5": raw5, "raw_scores": [score_txt(t) for t in raw5],
                "uniq5": uniq5, "uniq_scores": [score_txt(t) for t in uniq5],
                "sum_raw5": sum_raw5, "sum_raw_scores": [score_txt(t) for t in sum_raw5],
            }, ensure_ascii=False) + "\n")
            if idx % 100 == 0:
                print(f"  [SWBD s{args.shard_index}] score {idx}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"DONE SWBD-test-HP shard {args.shard_index}/{args.num_shards} elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
