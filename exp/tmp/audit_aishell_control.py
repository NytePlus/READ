# Check Chinese NeMo CER on the separate AISHELL-2 iOS test set as a decoding control.
# Set | utterances | character errors | characters | CER
# AISHELL-2 iOS test | 5000 | 2663 | 49531 | 5.3764%
import sys
import torch
import soundfile as sf
import json
from pathlib import Path
from model.backends.nemo import NeMoASR

root, base = map(Path, sys.argv[1:3])
m = NeMoASR(str(root / "weights/nemo/stt_zh_conformer_transducer_large.nemo")).model
ref = {
    s.split()[0]: "".join(s.split()[1:])
    for s in (base / "trans.txt").read_text().splitlines()
}
rows = [s.split() for s in (base / "wav.scp").read_text().splitlines()]
assert set(ref) == {i for i, p in rows} and len(rows) == 5000
with Path("exp/results/nemo-aishell/a2.jsonl").open("w") as f, torch.inference_mode():
    for j in range(0, len(rows), 8):
        group = rows[j : j + 8]
        waves = []
        for i, p in group:
            w, s = sf.read(base / p, dtype="float32")
            assert s == 16000 and w.ndim == 1
            waves.append(w)
        for (i, p), h in zip(
            group,
            m.transcribe(waves, batch_size=8, num_workers=0, verbose=False),
            strict=True,
        ):
            print(
                json.dumps(
                    dict(id=i, text=ref[i], native=h if isinstance(h, str) else h.text)
                ),
                file=f,
            )
        f.flush()
        if j % 800 == 0:
            print(j, flush=True)
