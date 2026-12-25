"""Teacher-force Whisper on the same N-best strings used by REFLECT."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from whisper.audio import N_SAMPLES, log_mel_spectrogram, pad_or_trim

from exp import config
from exp.data import load_manifest, rows_at
from model.backends.whisper import WhisperASR
from model.probability.whisper import WhisperNextTokenGivenAudio


@torch.inference_mode()
def score(step, features, strings):
    # The beam exporter strips the initial space. Restore Whisper's word boundary.
    sequences = [list(step.prompt) + step.tokenizer.encode((" " + s.strip()) if s.strip() else "") + [step.eos_id]
                 for s in strings]
    width = max(map(len, sequences))
    ids = torch.tensor([s + [0] * (width - len(s)) for s in sequences],
                       device=features.device)
    logits = step.model.logits(ids[:, :-1], features).float()
    logp = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return [row[len(step.prompt)-1:len(s)-1].double().sum().item()
            for row, s in zip(logp.cpu(), sequences, strict=True)]


def splits(text):
    # The exporter joins windows with a space, stripping empty boundaries.
    return [("", text), *((text[:i], text[i+1:]) for i, c in enumerate(text)
                           if c == " " and text[i-1] != " " and text[i+1] != " "),
            (text, "")] if text else [("", "")]


def two_windows(step, features, candidates):
    paths = [splits(s) for s in candidates]
    caches = []
    for side in (0, 1):
        strings = sorted({pair[side] for choices in paths for pair in choices}, key=len)
        cache = {}
        for j in range(0, len(strings), 4):
            batch = strings[j:j+4]
            scores = score(step, features[side:side+1].expand(len(batch), -1, -1), batch)
            cache.update(zip(batch, scores, strict=True))
        caches.append(cache)
    return [float(np.logaddexp.reduce([caches[0][a] + caches[1][b] for a, b in choices]))
            for choices in paths]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=config.DEFAULT_DATA_ROOT.parent)
    parser.add_argument("--only-ids", type=Path, help="One ID per line for a separate shard")
    parser.add_argument("--decoder-batch", type=int, default=8)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--split", choices=("LS-clean", "LS-dev-clean", "LS-other"),
                        default="LS-clean")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        filename = "full_ls.jsonl" if args.split == "LS-clean" else f"whisper_{args.split}.jsonl"
        args.out = Path("exp/results") / filename
    data = args.root / "data"
    nb = rows_at(args.root / "exp/results/reflect-full", args.split, "nbest")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    done = {}
    if args.out.exists():
        with args.out.open() as f:
            done = {r["id"]: r["texts"] for r in map(json.loads, f)}
    if any(nb[k]["texts"] != v for k, v in done.items()):
        raise ValueError("Stale cache")
    rows = [r for r in load_manifest(args.split, data) if r["id"] not in done]
    if args.only_ids:
        ids = {line.split()[0] for line in args.only_ids.read_text().splitlines()}
        rows = [r for r in rows if r["id"] in ids]
    asr = WhisperASR("large-v3", language="en", download_root=args.root / "weights/whisper")
    step = WhisperNextTokenGivenAudio(asr)
    with args.out.open("a") as f:
        for start in range(0, len(rows), args.batch):
            batch = rows[start:start + args.batch]
            waves, texts, owners = [], [], []
            long_rows = {}
            for i, r in enumerate(batch):
                samples, rate = sf.read(data / r["audio"], dtype="float32")
                if rate != 16000 or samples.ndim != 1 or len(samples) > 2 * N_SAMPLES:
                    raise ValueError(r["id"])
                waves.append(pad_or_trim(torch.from_numpy(samples)))
                if len(samples) > N_SAMPLES:
                    long_rows[i] = pad_or_trim(torch.from_numpy(samples[N_SAMPLES:]))
                candidates = nb[r["id"]]["texts"]
                texts.extend(candidates)
                owners.extend([i] * len(candidates))
            mels = torch.stack([log_mel_spectrogram(w, n_mels=asr.model.dims.n_mels)
                                for w in waves])
            features = asr.model.embed_audio(mels.cuda().half())
            scores = []
            width = args.decoder_batch
            for j in range(0, len(texts), width):
                scores.extend(score(step, features[owners[j:j+width]], texts[j:j+width]))
            offset = 0
            for i, r in enumerate(batch):
                uid = r["id"]
                candidates = nb[uid]["texts"]
                part = scores[offset:offset + len(candidates)]
                if i in long_rows:
                    mel = log_mel_spectrogram(long_rows[i], n_mels=asr.model.dims.n_mels)
                    tail = asr.model.embed_audio(mel[None].cuda().half())
                    part = two_windows(step, torch.cat((features[i:i+1], tail)), candidates)
                offset += len(candidates)
                print(json.dumps(dict(id=uid, texts=candidates, logp=part),
                                 allow_nan=False), file=f)
            f.flush()
            if start % 100 == 0:
                print(start, len(rows), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
