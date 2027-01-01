# Check NeMo RNN-T likelihoods against torchaudio and ablate whitespace on held-out samples.
# Split | valid | cached top changes | no-space changes | best before/after
# ASRU-dev 400 0 6 49/50
# ASRU-test 400 0 6 44/44
# TALCS-dev 396 0 15 22/18
# TALCS-test 392 0 12 15/11
import json
import sys
import torch
import torchaudio
import random
from pathlib import Path
from exp.asr_four_score import audio, rnnt_forward
from model.backends.nemo import NeMoASR
from utils.normalizer import lm
import numpy as np

root = Path(sys.argv[1])
d = Path("exp/results/asr4")
torch.set_grad_enabled(False)
m = NeMoASR(str(root / "weights/nemo/stt_zh_conformer_transducer_large.nemo")).model
m.joint.set_fuse_loss_wer(False)
v = {s: i for i, s in enumerate(m.joint.vocabulary)}
b = m.decoder.blank_idx
print("CHECK", len(v), b, list(v)[:30], list(m.cfg.labels) == list(v))
(d / "labels.json").write_text(json.dumps(v))
for ds in ["ASRU-dev", "TALCS-dev", "ASRU-test", "TALCS-test"]:
    data = [
        r for r in map(json.loads, (d / f"{ds}.jsonl").open()) if len(r["texts"]) > 1
    ]
    score = {
        r["id"]: r["scores"]
        for p in d.glob(f"nemo.*.{ds}.jsonl")
        for r in map(json.loads, p.open())
    }
    random.Random(42).shuffle(data)
    with (d / f"check-{ds}.jsonl").open("w") as f:
        for j, r in enumerate(data[:400]):
            wave = audio(r).cuda()[None]
            enc, lens = m(
                input_signal=wave,
                input_signal_length=torch.tensor([wave.shape[1]], device="cuda"),
            )

            def lp(t, verify):
                ids = [v[c] for c in t if c in v]
                if len(ids) > 120:
                    return None, None
                target = torch.tensor([ids or [b]], device="cuda", dtype=torch.long)
                length = torch.tensor([len(ids)], device="cuda")
                dec = m.decoder(targets=target, target_length=length)[0][
                    :, :, : len(ids) + 1
                ]
                z = m.joint(
                    encoder_outputs=enc[:, :, : int(lens[0])], decoder_outputs=dec
                ).float()
                logp = z[0].log_softmax(-1)
                val = rnnt_forward(
                    logp[:, :, b].cpu().numpy(),
                    logp[:, torch.arange(len(ids)), ids].cpu().numpy(),
                )
                diff = None
                if verify and ids:
                    loss = torchaudio.functional.rnnt_loss(
                        z.contiguous(),
                        target.int(),
                        lens.int(),
                        length.int(),
                        blank=b,
                        reduction="sum",
                    )
                    diff = val + loss.item()
                return val, diff

            out = []
            for s, old in zip(r["texts"], score[r["id"]]):
                t = lm(s, "zh-en").upper()
                raw, err = lp(t, j < 32)
                clean = lp(t.replace(" ", ""), False)[0] if " " in t else raw
                out.append([old, raw, clean, err])
            print(json.dumps([r["id"], r["errors"], out]), file=f, flush=True)
            if j % 100 == 0:
                print("progress", ds, j)


allerrs = []
for p in sorted(Path("exp/results/asr4").glob("check-*.jsonl")):
    stats = []
    errors = []
    diff = []
    for uid, e, s in map(json.loads, p.open()):
        errors.extend(abs(i[3]) for i in s if i[3] is not None)
        if any(i[1] is None for i in s):
            continue
        a, b, c = np.array(s, dtype=object)[:, :3].astype(float).T
        diff.extend(abs(a - b))
        stats.append(
            [
                np.argmax(a) != np.argmax(b),
                np.argmax(b) != np.argmax(c),
                e[np.argmax(b)] == min(e),
                e[np.argmax(c)] == min(e),
                np.ptp(b),
                np.ptp(c),
            ]
        )
    print(
        p.name,
        len(stats),
        np.sum(stats, 0)[:4],
        np.median(stats, 0)[4:],
        len(errors),
        max(errors),
        np.percentile(diff, [50, 95, 100]),
    )
    allerrs.extend(errors)
print(len(allerrs), max(allerrs))
