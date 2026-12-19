import json, sys
from pathlib import Path
from types import MethodType
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
DIR = ROOT / ".worktrees/audit-notion-discrepancies/exp/swbd_align"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model/vendor/CosyVoice"))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))
sys.path.insert(0, str(DIR))

from loader import iter_swbd_hp
from model.backends.asr import _unique_ranked, _update_whisper_beams
from eval.scoring import READScore
from utils.normalizer import wer_normalizer
from model.cosyvoice_backend import CosyVoice2AudioGivenText
import whisper
from whisper import DecodingOptions, log_mel_spectrogram, pad_or_trim
from whisper.decoding import DecodingTask
from whisper.model import LayerNorm

def decode_nbest(model, waveform, *, beam_size=60):
    mel = log_mel_spectrogram(pad_or_trim(waveform), n_mels=model.dims.n_mels).to("cuda:0")
    options = DecodingOptions(language="en", task="transcribe", fp16=True, temperature=0.0, beam_size=beam_size, without_timestamps=False)
    task = DecodingTask(model, options)
    task.decoder.update = MethodType(_update_whisper_beams, task.decoder)
    ranker = task.sequence_ranker
    raw_cands = []
    class Capture:
        def rank(self, groups, group_scores):
            tokens, scores = groups[0], group_scores[0]
            for seq, lp in zip(tokens, scores, strict=True):
                tids = seq.tolist()
                raw_cands.append((float(lp) / max(1, len(tids)), task.tokenizer.decode(tids).strip()))
            return ranker.rank(groups, group_scores)
    def share_audio(module, args): return args[0], args[1][:1]
    task.sequence_ranker = Capture()
    hooks = [b.cross_attn.register_forward_pre_hook(share_audio) for b in model.decoder.blocks]
    try:
        task.run(mel.unsqueeze(0))
    finally:
        for h in hooks: h.remove()
    uniq = [t for _, t in _unique_ranked(raw_cands, 5)]
    raw5 = [t for _, t in sorted(raw_cands, key=lambda x: x[0], reverse=True)[:5]]
    return raw5, uniq

@torch.inference_mode()
def main():
    si, ns = int(sys.argv[1]), int(sys.argv[2])
    items = list(iter_swbd_hp(si, ns))
    print(f"Shard {si}/{ns}: {len(items)} items", flush=True)
    m = whisper.load_model("large-v3", device="cpu", download_root=str(ROOT / "weights/whisper"))
    m.half()
    for layer in m.modules():
        if isinstance(layer, LayerNorm): layer.float()
    m.to("cuda:0").eval()

    nb_rows = []
    for idx, (uid, audio, sr, ref, _) in enumerate(items, 1):
        raw5, uniq5 = decode_nbest(m, audio, beam_size=60)
        nb_rows.append((uid, audio, sr, ref, raw5, uniq5))
        if idx % 100 == 0:
            print(f"  shard {si} decode: {idx}/{len(items)}", flush=True)
    del m
    torch.cuda.empty_cache()

    cv = CosyVoice2AudioGivenText(str(ROOT / "weights/CosyVoice2-0.5B"), device="cuda:0")
    scorer = READScore(cv)
    norm_en = wer_normalizer()
    out = DIR / f"preds/t1_nbest_read.{si}-of-{ns}.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for idx, (uid, audio, sr, ref, raw5, uniq5) in enumerate(nb_rows, 1):
            cache = {}
            def score_list(lst):
                res = []
                for t in lst:
                    nt = norm_en(t) or t
                    if nt not in cache:
                        cache[nt] = float(scorer.score(audio, text=nt, sample_rate=sr))
                    res.append(cache[nt])
                return res
            raw_scores = score_list(raw5)
            uniq_scores = score_list(uniq5)
            fh.write(json.dumps({
                "id": uid, "reference": ref,
                "raw5": raw5, "raw_scores": raw_scores,
                "uniq5": uniq5, "uniq_scores": uniq_scores,
            }, ensure_ascii=False) + "\n")
            if idx % 100 == 0:
                print(f"  shard {si} score: {idx}/{len(nb_rows)}", flush=True)
    print(f"Shard {si}/{ns} DONE!", flush=True)

if __name__ == "__main__":
    main()
