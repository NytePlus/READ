# Decode AISHELL-1 for native CER and a common four-output candidate set.
# Set | dev transcribed | test transcribed
# AISHELL-1 | 14326 | 7176
# AISHELL-2 iOS | 2500 | 5000
import json
import os
import sys
import zipfile
import io
from pathlib import Path

root = Path(sys.argv[1])
out = Path(os.environ.get("AIS_OUT", "exp/results/nemo-aishell"))
out.mkdir(exist_ok=True, parents=True)


def prepare():
    base = Path(sys.argv[3])
    if (base / "test/wav.scp").exists():
        seen = set()
        for split in ("test", "dev"):
            d = base / split
            refs = {
                s.split()[0]: "".join(s.split()[1:])
                for s in (d / "trans.txt").read_text().splitlines()
            }
            rows = [
                dict(id=i, text=refs[i], audio=str(d / p), ds=split)
                for i, p in (
                    s.split() for s in (d / "wav.scp").read_text().splitlines()
                )
            ]
            assert len(rows) == len(refs) and not seen.intersection(refs)
            seen.update(refs)
            with (out / f"{split}.jsonl").open("w") as f:
                for r in rows:
                    print(json.dumps(r, ensure_ascii=False), file=f)
            for rank in range(4):
                with zipfile.ZipFile(out / f"{split}.{rank}.zip", "w") as z:
                    for r in rows[rank::4]:
                        z.write(r["audio"], r["id"])
                print("packed", split, rank, flush=True)
        return
    refs = {}
    for line in (
        (base / "transcript/aishell_transcript_v0.8.txt").read_text().splitlines()
    ):
        if line.strip():
            key, *words = line.split()
            refs[key] = "".join(words)
    speakers = set()
    for split in ["test", "dev"]:
        fs = sorted((base / "wav" / split).glob("*/*.wav"))
        current = {f.parent.name for f in fs}
        assert not current & speakers
        speakers.update(current)
        rows = [
            dict(id=p.stem, text=refs[p.stem], audio=str(p), ds=split)
            for p in fs
            if p.stem in refs
        ]
        assert len(rows) == len(set(r["id"] for r in rows))
        print(split, len(current), len(fs), len(rows), flush=True)
        with (out / f"{split}.jsonl").open("w") as f:
            for r in rows:
                print(json.dumps(r, ensure_ascii=False), file=f)
        for rank in range(4):
            with zipfile.ZipFile(out / f"{split}.{rank}.zip", "w") as z:
                for r in rows[rank::4]:
                    z.write(r["audio"], r["id"])
            print("packed", split, rank, flush=True)


def decode():
    import torch
    import soundfile as sf
    from model.backends.nemo import NeMoASR

    name = sys.argv[2]
    ranks = list(map(int, sys.argv[3:]))
    if name == "nemo":
        m = NeMoASR(
            str(root / "weights/nemo/stt_zh_conformer_transducer_large.nemo")
        ).model

        def run(w):
            hyp = m.transcribe(w, batch_size=len(w), num_workers=0, verbose=False)
            return [(i if isinstance(i, str) else i.text).strip() for i in hyp]

        batch = 16
    elif name == "omni":
        from model.backends.qwen_omni import QwenOmniASR, OMNI_CHINESE_ASR_PROMPT

        m = QwenOmniASR(
            str(root / "weights/qwen-omni-7b"), prompt=OMNI_CHINESE_ASR_PROMPT
        )
        proc = m.processor
        proc.tokenizer.padding_side = "left"

        def run(w):
            data = (
                proc(
                    text=[m.template] * len(w),
                    audio=w,
                    audio_kwargs=dict(
                        sampling_rate=16000,
                        truncation=False,
                        max_length=max(map(len, w)) + proc.feature_extractor.n_fft,
                    ),
                    padding=True,
                    return_tensors="pt",
                )
                .to("cuda")
                .to(m.model.dtype)
            )
            ids = m.model.generate(
                **data,
                return_audio=False,
                thinker_do_sample=False,
                thinker_max_new_tokens=96,
            )
            return [
                t.strip()
                for t in proc.batch_decode(
                    ids[:, data.input_ids.shape[1] :],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            ]

        batch = 16
    else:
        from model.backends.whisper import WhisperASR
        import whisper

        m = WhisperASR(
            name, language="zh", download_root=root / "weights/whisper"
        ).model
        opt = whisper.DecodingOptions(
            language="zh",
            prompt="以下是普通话的句子。",
            without_timestamps=True,
            temperature=0.0,
            sample_len=96,
        )

        def run(w):
            mel = torch.stack(
                [
                    whisper.log_mel_spectrogram(
                        whisper.pad_or_trim(x), n_mels=m.dims.n_mels
                    )
                    for x in w
                ]
            )
            return [r.text.strip() for r in m.decode(mel.cuda().half(), opt)]

        batch = 32
    with torch.inference_mode():
        for ds in ["test", "dev"]:
            for rank in ranks:
                import time

                while not (out / f"{ds}.jsonl").exists() or (
                    name != "nemo"
                    and f"packed {ds} {rank}" not in (out / "build.log").read_text()
                ):
                    time.sleep(5)
                target = out / f"{name}.{rank}.{ds}.jsonl"
                seen = (
                    {json.loads(lin)["id"] for lin in target.open()}
                    if target.exists()
                    else set()
                )
                rows = [
                    r
                    for r in list(map(json.loads, (out / f"{ds}.jsonl").open()))[
                        rank::4
                    ]
                    if r["id"] not in seen
                ]
                pack = (
                    zipfile.ZipFile(io.BytesIO((out / f"{ds}.{rank}.zip").read_bytes()))
                    if name != "nemo"
                    else None
                )
                with target.open("a") as f:
                    for j in range(0, len(rows), batch):
                        group = rows[j : j + batch]
                        wavs = []
                        for r in group:
                            x, sr = sf.read(
                                io.BytesIO(pack.read(r["id"])) if pack else r["audio"],
                                dtype="float32",
                            )
                            assert sr == 16000 and x.ndim == 1 and len(x) < 480000
                            wavs.append(x)
                        for r, text in zip(group, run(wavs), strict=True):
                            print(
                                json.dumps(
                                    dict(id=r["id"], texts=[text]), ensure_ascii=False
                                ),
                                file=f,
                            )
                        f.flush()
                        if j % (batch * 20) == 0:
                            print(ds, rank, j, len(rows), flush=True)
                print("done", ds, rank, flush=True)


if sys.argv[2] == "build":
    prepare()
else:
    decode()
