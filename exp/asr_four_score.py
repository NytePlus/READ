"""Compute aligned full-path ASR log probabilities, with resumable shards."""

import hashlib
import io
import zipfile
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

from model.audio import Audio, audio_16k

SPLITS = (
    "LS-dev-clean",
    "LS-clean",
    "LS-other",
    "ASRU-dev",
    "TALCS-dev",
    "ASRU-test",
    "TALCS-test",
)


def audio(row):
    x, sr = sf.read(row["audio"], dtype="float32")
    return audio_16k(Audio(torch.from_numpy(x), sr))


def whisper_backend(root, name):
    from model.backends.whisper import WhisperASR
    from model.probability.whisper import WhisperNextTokenGivenAudio
    from whisper.audio import log_mel_spectrogram, pad_or_trim, N_SAMPLES

    asr = WhisperASR(name, language="en", download_root=root / "weights/whisper")
    model = asr.model

    def run(rows, lang):
        asr.language = lang
        step = WhisperNextTokenGivenAudio(asr)
        tok = step.tokenizer
        prompt = list(step.prompt)
        if lang == "zh":
            prompt = [tok.sot_prev] + tok.encode(" 以下是普通话的句子。") + prompt
        waves, tasks, values = [], [], []
        for i, row in enumerate(rows):
            chunks = audio(row).split(N_SAMPLES)
            base = len(waves)
            waves.extend(pad_or_trim(c) for c in chunks)
            values.append(np.zeros(len(row["texts"])))
            for j, s in enumerate(row["texts"]):
                ids = (
                    tok.encode(" " + s.strip(), disallowed_special=())
                    if s.strip()
                    else []
                )
                # Fixed monotone alignment for multi-window audio.
                bounds = [
                    round(len(ids) * min(k * N_SAMPLES / sum(map(len, chunks)), 1))
                    for k in range(len(chunks) + 1)
                ]
                for k, (a, b) in enumerate(zip(bounds, bounds[1:])):
                    seq = ids[a:b] + [tok.eot]
                    width = model.dims.n_text_ctx - len(prompt)
                    for start in range(0, len(seq), width):
                        end = min(len(seq), start + width)
                        left = max(0, end - width)
                        tasks.append(
                            (base + k, i, j, prompt + seq[left:end], start - left)
                        )
        mel = torch.stack(
            [log_mel_spectrogram(w, n_mels=model.dims.n_mels) for w in waves]
        )
        feats = model.embed_audio(mel.cuda().half())
        tasks.sort(key=lambda x: len(x[3]))
        while tasks:
            size = min(48, 2304 // len(tasks[-1][3]))
            group, tasks = tasks[-size:], tasks[:-size]
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(t[3]) for t in group], batch_first=True
            ).cuda()
            logits = model.logits(ids[:, :-1], feats[[t[0] for t in group]]).float()
            lp = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1).cpu()
            for p, (_, i, j, seq, skip) in zip(lp, group):
                values[i][j] += (
                    p[len(prompt) - 1 + skip : len(seq) - 1].double().sum().item()
                )
        return [v.tolist() for v in values]

    return run


@torch.inference_mode()
def main():
    root, out = map(Path, sys.argv[1:3])
    name, rank, count = sys.argv[3:6]
    size = int(sys.argv[6])
    run = (
        nemo_backend(root)
        if name == "nemo"
        else omni_backend(root)
        if name == "omni"
        else whisper_backend(root, name)
    )
    packed = len(sys.argv) > 7 and sys.argv[7] == "packed"
    for ds in (sys.argv[8:] or ["TALCS-test", "ASRU-test"]) if packed else SPLITS:
        target = out / f"{name}.{rank}.{ds}.jsonl"
        seen = (
            {json.loads(line)["key"] for line in target.open()}
            if target.exists()
            else set()
        )
        archive = None
        if packed:
            source = out / f"{name}.{rank}.{ds}.zip"
            archive = zipfile.ZipFile(io.BytesIO(source.read_bytes()))
            original = out.parent / target.name
            if original.exists():
                with original.open() as f:
                    seen.update(
                        json.loads(line)["key"] for line in f if line.endswith("\n")
                    )
        todo = []
        manifest = (out.parent if packed else out) / f"{ds}.jsonl"
        for index, line in enumerate(manifest.open()):
            if index % int(count) != int(rank):
                continue
            row = json.loads(line)
            row["key"] = hashlib.sha256(line.encode()).hexdigest()
            if len(row["texts"]) > 1 and row["key"] not in seen:
                todo.append(row)
        with target.open("a") as f:
            for i in range(0, len(todo), size):
                batch = todo[i : i + size]
                if archive is not None:
                    for r in batch:
                        r["audio"] = io.BytesIO(archive.read(r["key"]))
                results = run(batch, "en" if ds.startswith("LS-") else "zh")
                for r, scores in zip(batch, results, strict=True):
                    assert len(scores) == len(r["texts"])
                    print(
                        json.dumps(
                            dict(key=r["key"], id=r["id"], scores=scores),
                            allow_nan=False,
                        ),
                        file=f,
                    )
                f.flush()
                if i % (size * 25) == 0:
                    print(ds, i, len(todo), flush=True)
        if archive is not None:
            archive.close()
        print("done", ds, flush=True)


def rnnt_forward(blank, label):
    """Sum all monotone alignments ending in a blank in log space."""
    state = np.full(blank.shape[1], -np.inf)
    state[0] = 0.0
    for b, y in zip(blank, label, strict=True):
        prefix = np.concatenate(([0.0], np.cumsum(y, dtype=float)))
        state = np.logaddexp.accumulate(state - prefix) + prefix + b
    return float(state[-1])


def nemo_backend(root):
    from model.backends.nemo import NeMoASR
    from utils.normalizer import lm

    state = {}

    def run(rows, lang):
        if lang not in state:
            state.clear()
            fname = (
                "stt_en_fastconformer_transducer_large"
                if lang == "en"
                else "stt_zh_conformer_transducer_large"
            )
            state[lang] = NeMoASR(str(root / f"weights/nemo/{fname}.nemo")).model
            state[lang].joint.set_fuse_loss_wer(False)
        model = state[lang]
        waves = [audio(r) for r in rows]
        lens = torch.tensor(list(map(len, waves)), device="cuda")
        enc, lengths = model(
            input_signal=torch.nn.utils.rnn.pad_sequence(
                waves, batch_first=True
            ).cuda(),
            input_signal_length=lens,
        )
        labels = {s: i for i, s in enumerate(model.joint.vocabulary)}
        blank = model.decoder.blank_idx
        result = []
        for i, r in enumerate(rows):
            scores = []
            for t in r["texts"]:
                if lang == "en":
                    ids = model.tokenizer.text_to_ids(lm(t))
                else:
                    ids = [labels[c] for c in lm(t, "zh-en").upper() if c in labels]
                target = torch.tensor([ids or [blank]], device="cuda", dtype=torch.long)
                dec = model.decoder(
                    targets=target,
                    target_length=torch.tensor([target.shape[1]], device="cuda"),
                )[0][:, :, : len(ids) + 1]
                blanks, emits = [], []
                for chunk in dec.split(64, dim=2):
                    logits = (
                        model.joint(
                            encoder_outputs=enc[i : i + 1, :, : int(lengths[i])],
                            decoder_outputs=chunk,
                        )[0]
                        .float()
                        .log_softmax(-1)
                    )
                    index = sum(a.shape[1] for a in blanks)
                    n = min(chunk.shape[2], len(ids) - index)
                    blanks.append(logits[:, :, blank].cpu().numpy())
                    emits.append(
                        logits[
                            :,
                            torch.arange(n, device="cuda"),
                            target[0, index : index + n],
                        ]
                        .cpu()
                        .numpy()
                    )
                scores.append(rnnt_forward(np.hstack(blanks), np.hstack(emits)))
            result.append(scores)
        return result

    return run


def omni_backend(root):
    from model.backends.qwen_omni import (
        QwenOmniASR,
        OMNI_CHINESE_ASR_PROMPT,
        OMNI_ENGLISH_ASR_PROMPT,
    )

    model = QwenOmniASR(str(root / "weights/qwen-omni-7b"))
    proc = model.processor
    tok = proc.tokenizer
    tok.padding_side = "left"

    def run(rows, lang):
        model.set_prompt(
            OMNI_ENGLISH_ASR_PROMPT if lang == "en" else OMNI_CHINESE_ASR_PROMPT
        )
        result = [[] for row in rows]
        pairs = []
        for i, row in enumerate(rows):
            wave = audio(row).numpy()
            for t in row["texts"]:
                ids = tok.encode(t, add_special_tokens=False) + [
                    tok.convert_tokens_to_ids("<|im_end|>")
                ]
                pairs.append((i, wave, ids))
        while pairs:
            group = pairs[:1] if max(len(p[2]) for p in pairs) > 256 else pairs[:12]
            pairs = pairs[len(group) :]
            wavs = [p[1] for p in group]
            inputs = (
                proc(
                    text=[model.template] * len(group),
                    audio=wavs,
                    audio_kwargs=dict(
                        sampling_rate=16000,
                        truncation=False,
                        max_length=max(map(len, wavs)) + proc.feature_extractor.n_fft,
                    ),
                    padding=True,
                    return_tensors="pt",
                )
                .to("cuda")
                .to(model.model.dtype)
            )
            targets = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(p[2]) for p in group],
                batch_first=True,
                padding_value=-100,
            ).cuda()
            extra = targets[:, :-1]
            inputs["input_ids"] = torch.cat(
                [inputs.input_ids, extra.clamp_min(0)], dim=1
            )
            inputs["attention_mask"] = torch.cat(
                [inputs.attention_mask, (extra != -100).long()], dim=1
            )
            logits = model.model.thinker(**inputs, use_cache=False).logits[
                :, -targets.shape[1] :
            ]
            loss = torch.nn.functional.cross_entropy(
                logits.float().transpose(1, 2), targets, reduction="none"
            )
            for (i, _, _), val in zip(group, (-loss.double().sum(1)).tolist()):
                result[i].append(val)
            del logits
        return result

    return run


if __name__ == "__main__":
    main()
