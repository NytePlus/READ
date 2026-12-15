import json
from pathlib import Path
import soundfile as sf, torch
from torchaudio.functional import resample

ROOT = Path("/hpc_stor03/sjtu_home/xiaoyu.gu/workspace/wcc_workspace/READ")
DATA_ROOT = ROOT / "data"
MANIFEST = ROOT / ".worktrees/audit-notion-discrepancies/exp/swbd_align/SWBD-test-HP.jsonl"

def iter_swbd_hp(shard_index=0, num_shards=1):
    last_path = None
    recording = None
    with MANIFEST.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i % num_shards != shard_index:
                continue
            row = json.loads(line)
            path = DATA_ROOT / row["audio"]
            if path != last_path:
                vals, rate = sf.read(path, dtype="float32", always_2d=True)
                mono = torch.from_numpy(vals.mean(axis=1))
                recording = mono if rate == 16000 else resample(mono, rate, 16000)
                last_path = path
            s = max(0, int(round(row["start"] * 16000)))
            e = min(len(recording), int(round(row["end"] * 16000)))
            if e <= s:
                continue
            yield row["id"], recording[s:e].clone(), 16000, row["text"], row["raw_swbd_text"]
