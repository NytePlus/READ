"""
实验目的：在本地 GPU 上先配对评测 SWBD1 (swb1, n=100) 中 NeMo 与 Whisper large-v3 的 WER，再对四个英文数据集运行带同子集基线对照的 Table 1 N-best 消融。

原始实验结果（audit_results/exp5_local_runner.log；Part 2 在打印 LS-other 消融结果时因 NameError: name 'd_stat' is not defined 中断，后续由 exp5_table1_local.py 补跑完成）：

Part 1 — SWBD1 (swb1) 配对评测（n=100，seed=42）：
| 模型 | 样本数 | WER (%) |
| --- | ---: | ---: |
| NeMo (stt_en_fastconformer_transducer_large) | 100 | 4.49 |
| Whisper large-v3 (beam=5, lang="en") | 100 | 11.33 |

Part 2 — 中断前已输出基线（LS-other，n=100，seed=42，指标为 WER%）：
| 数据集 | 配置 | >=2 占比 | ==5 占比 | 1st | 2nd (has>=2) | 2nd (fb) | Oracle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LS-other (n=100) | saved_baseline | 84/100 | 63/100 | 3.43 | 10.76 | 9.68 | 2.14 |
"""

import json, random, re, sys
from pathlib import Path
from types import MethodType
import soundfile as sf, torch
from torchaudio.functional import resample

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))

from data.corpora import load_corpus
from eval.wer import edits, wer
from utils import normalizer
from model.backends.asr import WhisperASR, _audio_16k, _unique_ranked, _update_whisper_beams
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

    # Part 1: Paired SWBD1 (swb1) n=100 Whisper large-v3 vs NeMo
    SWBD_RAW = Path("/mnt/gpfs_dataset_hdd/sjtu/data/asr/rawdata/SWBD1")
    trans_root = SWBD_RAW / "transcriptions/swb_ms98_transcriptions"
    wav_root = SWBD_RAW / "audio/swb1"
    segs = []
    trans_files = sorted(trans_root.rglob("*trans.text"))
    rng = random.Random(42)
    rng.shuffle(trans_files)
    for tf in trans_files:
        m = re.match(r"(sw\d+)([AB])-ms98", tf.name)
        if not m: continue
        wp = wav_root / f"{m.group(1)}_{m.group(2).lower()}.wav"
        if not wp.is_file(): continue
        for line in tf.open():
            parts = line.strip().split(maxsplit=3)
            if len(parts) < 4: continue
            uid, s, e, txt = parts
            cleaned = " ".join(re.sub(r"\{[^}]+\}", " ", re.sub(r"\[[^\]]+\]", " ", txt)).split())
            if len(cleaned.split()) < 4: continue
            start, end = float(s), float(e)
            if 1.0 <= end - start <= 15.0:
                segs.append((uid, wp, start, end, cleaned))
                if len(segs) >= 100: break
        if len(segs) >= 100: break

    nemo_rows = [json.loads(l) for l in open(ROOT / ".worktrees/audit-notion-discrepancies/exp/audit_results/exp6_swb1_nemo.jsonl")][:100]
    nemo_w = wer(((r["reference"], r["texts"][0]) for r in nemo_rows), language="en")
    cache_p = cache_a = None
    pairs = []
    for uid, wp, start, end, ref in segs:
        if wp != cache_p:
            vals, rate = sf.read(wp, dtype="float32", always_2d=True)
            mono = torch.from_numpy(vals.mean(axis=1))
            cache_a = mono if rate == 16000 else resample(mono, rate, 16000)
            cache_p = wp
        s_i, e_i = int(round(start * 16000)), min(len(cache_a), int(round(end * 16000)))
        if e_i <= s_i: continue
        res = model.transcribe(cache_a[s_i:e_i], language="en", task="transcribe", fp16=True, beam_size=5, verbose=None)
        pairs.append((ref, res["text"].strip()))
    lv3_w = wer(pairs, language="en")
    summary = {"swb1_paired_100": {"nemo_wer": nemo_w, "whisper_large_v3_wer": lv3_w}, "table1": {}}
    print(f"=== PART 1: PAIRED SWBD1 (swb1, n={len(pairs)}) === NeMo={nemo_w} vs Whisper large-v3={lv3_w}", flush=True)

    # Part 2: Paired Table 1 N-best (with_ts_en raw_top5 & dedup, no_ts_en raw_top5 & dedup)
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
        ds_res = {"n": len(sample), "saved_baseline": base_stat, 'configs': {}}
        for cname, cfg in [("with_ts_en", dict(language="en", without_timestamps=False)), ("no_ts_en", dict(language="en", without_timestamps=True))]:
            d_rows, r_rows = [], []
            for uid, w, ref in sample:
                u5, r5 = decode_nbest(model, w, beam_size=60, **cfg)
                d_rows.append({"id": uid, "ref": ref, "texts": u5})
                r_rows.append({"id": uid, "ref": ref, "texts": r5})
            ds_res['configs'][cname] = {'dedup': eval_rows(d_rows), 'raw_top5': eval_rows(r_rows)}
            print(f"  {cname:10s} dedup   : {d_stat}", flush=True)
            print(f"  {cname:10s} raw_top5: {r_stat}", flush=True)
        summary["table1"][ds] = ds_res
        out_path = ROOT / ".worktrees/audit-notion-discrepancies/exp/audit_results/exp5_local_summary.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nALL DONE!", flush=True)

if __name__ == "__main__":
    main()
