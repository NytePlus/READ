"""
实验目的：在全量 SWBD-test-HP（1,842 条）上运行 Whisper large-v3 与 Whisper medium（beam5_en 及 greedy_auto），复现 Table 2 的 SWBD-test Whisper 单模型指标。

原始实验结果（swbd_align/logs/t2_whisper.log，n=1842）：
| 模型与解码配置 | 样本数 | WER (%) |
| --- | ---: | ---: |
| large-v3 (beam=5, lang="en") | 1842 | 13.38 |
| medium (beam5_en: beam=5, lang="en") | 1842 | 13.20 |
| medium (greedy_auto: beam=None, lang=None) | 1842 | 14.31 |
"""

import json, sys
from pathlib import Path
import torch

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
DIR = ROOT / ".worktrees/audit-notion-discrepancies/exp/swbd_align"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".deps-cosyvoice"))
sys.path.insert(0, str(DIR))

from loader import iter_swbd_hp
from eval.wer import wer
import whisper
from whisper.model import LayerNorm

def load_w(name):
    m = whisper.load_model(name, device="cpu", download_root=str(ROOT / "weights/whisper"))
    m.half()
    for layer in m.modules():
        if isinstance(layer, LayerNorm): layer.float()
    return m.to("cuda:0").eval()

@torch.inference_mode()
def main():
    items = list(iter_swbd_hp())
    print(f"Loaded {len(items)} SWBD-test-HP items", flush=True)
    for name, cfg_list in [
        ("large-v3", [("large-v3", dict(language="en", beam_size=5))]),
        ("medium", [("medium_beam5_en", dict(language="en", beam_size=5)), ("medium_greedy_auto", dict(language=None, beam_size=None))]),
    ]:
        m = load_w(name)
        for tag, cfg in cfg_list:
            out = DIR / f"preds/t2_{tag}.jsonl"
            pairs = []
            with out.open("w", encoding="utf-8") as fh:
                for idx, (uid, audio, sr, ref, _) in enumerate(items, 1):
                    txt = m.transcribe(audio, task="transcribe", fp16=True, verbose=None, **cfg)["text"].strip()
                    fh.write(json.dumps({"id": uid, "reference": ref, "texts": [txt]}, ensure_ascii=False) + "\n")
                    pairs.append((ref, txt))
                    if idx % 400 == 0:
                        print(f"  {tag}: {idx}/{len(items)}", flush=True)
            w = wer(pairs, language="en")
            print(f"=== T2 {tag}: n={len(pairs)} WER={w} ===", flush=True)
        del m
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
