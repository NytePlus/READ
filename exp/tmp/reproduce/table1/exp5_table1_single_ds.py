"""
实验目的：作为 Exp 5 的单数据集命令行版本，用于在指定单个数据集（默认 n=200，seed=42）上配对对比 saved_baseline 与 no_ts_en / with_ts_auto 的 dedup 和 raw_top5 指标。

原始运行记录（已归档会话 #2，因集群 pdgpu-4090-minijob 队列 GPU 配额占满取消，无独立输出文件，实际结果见 exp5_table1_local.py）：
| 提交任务名 | 目标数据集 | 采样数 | 运行状态 |
| --- | --- | ---: | --- |
| read-exp5-LS-other | LS-other | 200 | 未运行（WaitQuotaGPU 后取消，改由 exp5_table1_local.py 执行） |
| read-exp5-TEDLIUM3-test | TEDLIUM3-test | 200 | 未运行（WaitQuotaGPU 后取消，改由 exp5_table1_local.py 执行） |
| read-exp5-SWBD-test | SWBD-test | 200 | 未运行（WaitQuotaGPU 后取消，改由 exp5_table1_local.py 执行） |
| read-exp5-SPGI-val | SPGI-val | 200 | 未运行（WaitQuotaGPU 后取消，改由 exp5_table1_local.py 执行） |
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
    ds = sys.argv[1]
    n_target = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    saved, saved_src = load_saved_nbest(ds)

    manifest_ids = [json.loads(l)["id"] for l in (ROOT / "data" / f"{ds}.jsonl").open()]
    rng = random.Random(42)
    picked = set(rng.sample(manifest_ids, min(n_target, len(manifest_ids))))
    exclude = set(manifest_ids) - picked
    sample = []
    for uid, audio, sr, ref in load_corpus(ds, ROOT / "data", exclude_ids=exclude):
        w = _audio_16k(audio, sr)
        if w.numel() <= 30 * 16000:
            sample.append((uid, w, ref))

    print(f"=== {ds} (n={len(sample)} <=30s, seed=42, saved_src={saved_src}) ===", flush=True)
    base_rows = [{"id": uid, "ref": ref, "texts": saved[uid]["texts"]} for uid, _, ref in sample if uid in saved]
    base_stat = eval_rows(base_rows)
    print(f"  saved_baseline : {base_stat}", flush=True)

    device = "cuda:0"
    model = whisper.load_model("large-v3", device="cpu", download_root=str(ROOT / "weights/whisper"))
    model.half()
    for layer in model.modules():
        if isinstance(layer, LayerNorm):
            layer.float()
    model.to(device).eval()

    out = {"dataset": ds, "n": len(sample), "saved_baseline": base_stat, "configs": {}}
    configs = [
        ("no_ts_en", dict(language="en", without_timestamps=True)),
        ("with_ts_auto", dict(language=None, without_timestamps=False)),
    ]
    for cname, cfg in configs:
        dedup_rows, raw_rows = [], []
        for idx, (uid, w, ref) in enumerate(sample, 1):
            uniq5, raw5 = decode_nbest(model, w, beam_size=60, **cfg)
            dedup_rows.append({"id": uid, "ref": ref, "texts": uniq5})
            raw_rows.append({"id": uid, "ref": ref, "texts": raw5})
        d_stat = eval_rows(dedup_rows)
        r_stat = eval_rows(raw_rows)
        out["configs"][cname] = {"dedup": d_stat, "raw_top5": r_stat}
        print(f"  {cname:14s} dedup   : {d_stat}", flush=True)
        print(f"  {cname:14s} raw_top5: {r_stat}", flush=True)

    out_path = ROOT / f".worktrees/audit-notion-discrepancies/exp/audit_results/exp5_{ds}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("Saved:", out_path, flush=True)

if __name__ == "__main__":
    main()
