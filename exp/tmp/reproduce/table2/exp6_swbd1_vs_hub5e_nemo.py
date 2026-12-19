"""
实验目的：在 SWBD1 (swb1) 和 RT03S (rt03sw)（各 n=300）上测试 stt_en_fastconformer_transducer_large.nemo，验证论文 Table 2 SWBD-test NeMo 低 WER 是否源于评测集采自训练语料 SWBD1。

原始实验结果（audit_results/exp6_swb1_nemo.jsonl 与 exp6_rt03sw_nemo.jsonl）：
| 数据划分 | 样本数 | NeMo WER (%) |
| --- | ---: | ---: |
| SWBD1 (swb1，位于 NeMo 训练集内) | 300 | 4.48 |
| RT03S (rt03sw) | 300 | 13.80 |
"""

import json, random, re, sys
from pathlib import Path
import soundfile as sf
import torch
from torchaudio.functional import resample

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from model.backends.asr import NeMoASR

SWBD_RAW = Path("/mnt/gpfs_dataset_hdd/sjtu/data/asr/rawdata/SWBD1")

def load_swb1_segments(limit=300):
    trans_root = SWBD_RAW / "transcriptions/swb_ms98_transcriptions"
    wav_root = SWBD_RAW / "audio/swb1"
    segs = []
    # Sample from several conversations in swb_ms98_transcriptions
    trans_files = sorted(trans_root.rglob("*trans.text"))
    rng = random.Random(42)
    rng.shuffle(trans_files)
    for tf in trans_files:
        # Filename like sw2001A-ms98-a-trans.text -> sw2001_a.wav
        m = re.match(r"(sw\d+)([AB])-ms98", tf.name)
        if not m:
            continue
        wav_path = wav_root / f"{m.group(1)}_{m.group(2).lower()}.wav"
        if not wav_path.is_file():
            continue
        for line in tf.open():
            parts = line.strip().split(maxsplit=3)
            if len(parts) < 4:
                continue
            uid, s, e, txt = parts
            # Skip pure noise/silence tags like [silence], [noise], [laughter]
            cleaned = re.sub(r"\[[^\]]+\]", " ", txt)
            cleaned = re.sub(r"\{[^}]+\}", " ", cleaned)
            cleaned = " ".join(cleaned.split())
            if len(cleaned.split()) < 4:
                continue
            start, end = float(s), float(e)
            if 1.0 <= end - start <= 15.0:
                segs.append((uid, wav_path, start, end, cleaned))
                if len(segs) >= limit:
                    return segs
    return segs

def load_rt03sw_segments(limit=300):
    txt_file = SWBD_RAW / "audio/rt03s/text.rt03sw"
    wav_root = SWBD_RAW / "audio/rt03s/wav"
    segs = []
    for line in txt_file.open():
        parts = line.strip().split(maxsplit=2)
        if len(parts) < 3:
            continue
        rec, uid, txt = parts
        # uid like rt3sw_45097_A_5604_5772 -> wav sw_45097_a.wav, start=56.04, end=57.72
        m = re.match(r"rt3sw_(\d+)_([AB])_(\d+)_(\d+)", uid)
        if not m:
            continue
        wav_path = wav_root / f"sw_{m.group(1)}_{m.group(2).lower()}.wav"
        if not wav_path.is_file():
            continue
        start, end = int(m.group(3)) / 100.0, int(m.group(4)) / 100.0
        if len(txt.split()) >= 4 and 1.0 <= end - start <= 15.0:
            segs.append((uid, wav_path, start, end, txt))
            if len(segs) >= limit:
                return segs
    return segs

def run_split(model, name, segs, out_jsonl):
    cache_path = None
    cache_audio = None
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for idx, (uid, wp, start, end, ref) in enumerate(segs, 1):
            if wp != cache_path:
                vals, rate = sf.read(wp, dtype="float32", always_2d=True)
                mono = torch.from_numpy(vals.mean(axis=1))
                cache_audio = mono if rate == 16000 else resample(mono, rate, 16000)
                cache_path = wp
            s_i, e_i = int(round(start * 16000)), min(len(cache_audio), int(round(end * 16000)))
            if e_i <= s_i:
                continue
            hyp = model.asr(cache_audio[s_i:e_i], sample_rate=16000, n_best=1)[0]
            fh.write(json.dumps({"id": uid, "reference": ref, "texts": [hyp]}, ensure_ascii=False) + "\n")
            if idx % 100 == 0:
                print(f"  {name}: {idx}/{len(segs)}", flush=True)

def main():
    swb1_segs = load_swb1_segments(300)
    rt03_segs = load_rt03sw_segments(300)
    print(f"Loaded swb1={len(swb1_segs)}, rt03sw={len(rt03_segs)}", flush=True)
    model = NeMoASR("weights/nemo/stt_en_fastconformer_transducer_large.nemo", device="cuda")
    out_dir = ROOT / ".worktrees/audit-notion-discrepancies/exp/audit_results"
    run_split(model, "swb1", swb1_segs, out_dir / "exp6_swb1_nemo.jsonl")
    run_split(model, "rt03sw", rt03_segs, out_dir / "exp6_rt03sw_nemo.jsonl")
    print("DONE EXP6", flush=True)

if __name__ == "__main__":
    main()
