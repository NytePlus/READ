"""
实验目的：在全量英文数据集（LS-clean、LS-other、TEDLIUM3-test、SPGI-val）上分片运行 Whisper large-v3 beam=60（no_ts_auto，同时输出 raw5/uniq5）与 CosyVoice2（text_frontend=True）打分，全量对齐 Table 1。

原始实验结果（t1_full/preds/*.no_ts_auto.*.jsonl 全量汇总，指标为 WER%）：
| 数据集 (全量) | 候选模式 | 1st | 2nd | Oracle | w=1.00 | w=0.99 | w=0.98 | w=0.97 | w=0.95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LS-clean (n=2620) | raw5 | 2.00 | 2.85 | 1.21 | 2.46 | 1.98 | 1.94 | 1.94 | 2.00 |
| LS-clean (n=2620) | uniq5 | 2.00 | 5.53 | 1.09 | 3.56 | 2.38 | 2.08 | 2.03 | 2.02 |
| LS-other (n=2939) | raw5 | 3.85 | 4.80 | 2.43 | 4.46 | 3.88 | 3.83 | 3.84 | 3.84 |
| LS-other (n=2939) | uniq5 | 3.85 | 7.13 | 2.14 | 5.60 | 4.26 | 3.95 | 3.88 | 3.85 |
| TEDLIUM3-test (n=1155) | raw5 | 4.10 | 4.42 | 3.05 | 3.92 | 3.80 | 3.87 | 3.98 | 4.05 |
| TEDLIUM3-test (n=1155) | uniq5 | 4.10 | 6.51 | 2.47 | 4.47 | 3.75 | 3.76 | 3.90 | 4.02 |
| SPGI-val (n=39341) | raw5 | 3.52 | 3.97 | 2.21 | 3.56 | 3.27 | 3.30 | 3.35 | 3.44 |
| SPGI-val (n=39341) | uniq5 | 3.52 | 5.68 | 1.91 | 4.60 | 3.56 | 3.41 | 3.40 | 3.45 |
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

from data.corpora import load_corpus
from model.backends.asr import _audio_16k, _update_whisper_beams, _unique_ranked
from model.cosyvoice_backend import CosyVoice2AudioGivenText
from model.models import Audio
import whisper
from whisper import DecodingOptions, log_mel_spectrogram, pad_or_trim
from whisper.audio import N_SAMPLES
from whisper.decoding import DecodingTask
from whisper.model import LayerNorm

def decode_chunk(model, wav, beam_size=60):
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
                captured.append((float(lp) / max(1, len(seq)), task.tokenizer.decode(seq.tolist()).strip()))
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
    captured.sort(key=lambda x: x[0], reverse=True)
    return captured

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    args = ap.parse_args()

    t0 = time.time()
    all_ids = [json.loads(l)["id"] for l in (ROOT / "data" / f"{args.dataset}.jsonl").open()]
    my_ids = {uid for i, uid in enumerate(all_ids) if i % args.num_shards == args.shard_index}
    items = [(uid, _audio_16k(Audio(a, sr)), r) for uid, a, sr, r in load_corpus(args.dataset, ROOT / "data", exclude_ids=set(all_ids) - my_ids)]
    print(f"[{args.dataset} shard {args.shard_index}/{args.num_shards}] loaded {len(items)} items ({time.time()-t0:.1f}s)", flush=True)

    wmodel = whisper.load_model("large-v3", device="cpu", download_root=str(ROOT / "weights/whisper"))
    wmodel.half()
    for m in wmodel.modules():
        if isinstance(m, LayerNorm):
            m.float()
    wmodel.to("cuda:0").eval()

    decoded = []
    for idx, (uid, wav, ref) in enumerate(items, 1):
        chunks = list(wav.split(N_SAMPLES))
        if len(chunks) == 1:
            cands = decode_chunk(wmodel, chunks[0], beam_size=60)
            raw5 = [t for _, t in cands[:5]]
            uniq5 = [t for _, t in _unique_ranked(cands, 5)]
        else:
            raw_acc, uniq_acc = [(0.0, "")], [(0.0, "")]
            for ch in chunks:
                cands = decode_chunk(wmodel, ch, beam_size=60)
                raw_comb = [(s + cs, f"{p} {t}".strip()) for s, p in raw_acc for cs, t in cands[:10]]
                raw_comb.sort(key=lambda x: x[0], reverse=True)
                raw_acc = raw_comb[:10]
                uniq_comb = [(s + cs, f"{p} {t}".strip()) for s, p in uniq_acc for cs, t in _unique_ranked(cands, 10)]
                uniq_acc = _unique_ranked(uniq_comb, 10)
            raw5 = [t for _, t in raw_acc[:5]]
            uniq5 = [t for _, t in uniq_acc[:5]]
        decoded.append((uid, ref, raw5, uniq5))
        if idx % 200 == 0:
            print(f"  [{args.dataset} s{args.shard_index}] decode {idx}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    del wmodel
    torch.cuda.empty_cache()

    cv = CosyVoice2AudioGivenText(str(ROOT / "weights/CosyVoice2-0.5B"), device="cuda:0", text_frontend=True)
    out_path = WT / "exp/t1_full/preds" / f"{args.dataset}.no_ts_auto.{args.shard_index}-of-{args.num_shards}.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, ((uid, wav, _), (_, ref, raw5, uniq5)) in enumerate(zip(items, decoded), 1):
            cache = {}
            def score_txt(t):
                if t not in cache:
                    cache[t] = float(cv.frame_scores(Audio(wav, 16000), text=t)[0].sum())
                return cache[t]
            raw_sc = [score_txt(t) for t in raw5]
            uniq_sc = [score_txt(t) for t in uniq5]
            fh.write(json.dumps({"id": uid, "reference": ref, "raw5": raw5, "raw_scores": raw_sc, "uniq5": uniq5, "uniq_scores": uniq_sc}, ensure_ascii=False) + "\n")
            if idx % 200 == 0:
                print(f"  [{args.dataset} s{args.shard_index}] score {idx}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"DONE {args.dataset} shard {args.shard_index}/{args.num_shards} elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
