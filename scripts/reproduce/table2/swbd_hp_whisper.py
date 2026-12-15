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
