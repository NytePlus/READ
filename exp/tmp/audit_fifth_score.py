# 实验目的：把原稿或纠错稿作为第五路，重算声学帧、共识分段和无偏语言分。
# Main prompt C | Utterances | Four errors | Unedited fifth | Corrected fifth
# English       |     47,821 |      35,536 |         35,534 |          35,273
# ASRU + TALCS  |     31,152 |      44,253 |         44,157 |          44,132
# AliMeeting    |     16,358 |      16,267 |         16,252 |          16,262
"""Score paired paths without access to any reference transcript or list of target words."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_fifth_base import (
    LM,
    RUN,
    TESTS,
    R,
    corpus_dir,
    join,
    language,
    line,
    pick,
    read,
    rows,
    sha,
)
from audit_fifth_parse import available
from data.corpora import load_corpus
from eval.scoring import READScore, REFLECTScore
from eval.segments import extract_segments, word_spans
from model.audio import Audio
from model.probability.cosyvoice import CosyVoice2AudioGivenText
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.normalizer import lm


def saved(original):
    return [dict(s, losses=v) for s, v in zip(original["segments"], original["losses"], strict=True)]


def acoustic_segments(tracks, lang):
    segments = extract_segments(tracks, language=lang)
    assert segments and segments[0].start == 0
    assert segments[-1].end == len(tracks[0][0])
    assert all(a.end == b.start for a, b in zip(segments, segments[1:], strict=False))
    for j, (frame_loss, _) in enumerate(tracks):
        assert math.isclose(
            float(frame_loss.sum()), sum(s.reads[j] for s in segments), rel_tol=5e-5, abs_tol=0.01
        )
    return [dict(start=int(s.start), end=int(s.end), reads=s.reads, texts=s.texts) for s in segments]


def geometry(segments):
    return [(s["start"], s["end"], s["texts"]) for s in segments]


def lm_inputs(segments, lang):
    """Causal prefix from the minimum-READ draft. No ASR index or 0.95 prior."""
    draft = []
    for s in segments:
        names = [lm(t, lang) for t in s["texts"]]
        yield s, join(draft), names
        _, raw = min(zip(s["reads"], s["texts"], strict=True))
        draft.append(lm(raw, lang))


class Engine:
    def __init__(self):
        self.voice = CosyVoice2AudioGivenText(R / "weights/CosyVoice2-0.5B", device="cuda")
        self.read = REFLECTScore(audio_given_text=READScore(self.voice))
        self.tokenizer = AutoTokenizer.from_pretrained(LM, local_files_only=True)
        self.net = (
            AutoModelForCausalLM.from_pretrained(LM, dtype=torch.float16, local_files_only=True).cuda().eval()
        )
        self.bos = self.net.config.bos_token_id
        if self.bos is None:
            self.bos = self.tokenizer.eos_token_id

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prefill(self, ids):
        cache = None
        for i in range(0, len(ids), 2048):
            x = torch.tensor([ids[i : i + 2048]], device="cuda", dtype=torch.long)
            out = self.net.model(input_ids=x, past_key_values=cache, use_cache=True)
            cache, last = out.past_key_values, out.last_hidden_state[0, -1:]
        return cache, last

    def language_scores(self, variants, old, hist, lang, check=False):
        # Scores are reusable only for exactly the same prefix, history and normalized text.
        # An all-agree segment's zeros are placeholders, not real scores.
        known = {}
        for s, prefix, names in lm_inputs(old, lang):
            if len(set(names)) > 1:
                for text, loss in zip(names, s["losses"], strict=True):
                    known[prefix, text] = loss
        assigned = {}
        cache = None
        delta = 0.0
        for seq in variants:
            for s, prefix, names in lm_inputs(seq, lang):
                if len(set(names)) == 1:
                    s["losses"] = [0.0] * len(names)
                    continue
                for text in sorted(set(names)):
                    key = (prefix, text)
                    if key in assigned:
                        continue
                    if key in known and not check:
                        assigned[key] = known[key]
                        continue
                    tokens = self.encode(join([prefix, text]))
                    n = len(tokens) - len(self.encode(prefix))
                    loss = 0.0
                    if n > 0:
                        if cache is None:
                            cache, last = self.prefill([self.bos] + hist)
                        cache.crop(len(hist) + 1)
                        x = torch.tensor([tokens], device="cuda", dtype=torch.long)
                        hidden = self.net.model(
                            input_ids=x, past_key_values=cache, use_cache=True
                        ).last_hidden_state
                        h = torch.cat([last, hidden[0, :-1]], dim=0)[-n:]
                        y = x[0, -n:]
                        loss = sum(
                            torch.nn.functional.cross_entropy(
                                self.net.lm_head(a).float(), b, reduction="sum"
                            ).item()
                            for a, b in zip(h.split(128), y.split(128), strict=True)
                        )
                    if key in known:
                        delta = max(delta, abs(loss - known[key]))
                    assigned[key] = known.get(key, loss)
                s["losses"] = [assigned[prefix, t] for t in names]
        return delta

    def score(self, z, post, audio, hist, lang, check):
        base, edited = z["hyp"], post["text"]
        old = saved(z)
        assert audio is not None
        diag = dict(fresh=True, recut=False, delta=0.0, checked=check, lm_delta=0.0)
        streams = {}
        with torch.inference_mode():
            for text in [*z["sources"], base, edited]:
                if text not in streams:
                    values, attn, pieces = self.read.acoustic_frames(audio, text=text)
                    streams[text] = (values, word_spans(pieces, attn, language=lang))
                    del attn
            tracks = [streams[t] for t in z["sources"]]
            four = acoustic_segments(tracks, lang)
            placebo = acoustic_segments(tracks + [streams[base]], lang)
            fifth = placebo if base == edited else acoustic_segments(tracks + [streams[edited]], lang)
            diag["recut"] = geometry(old) != geometry(four)
            if not diag["recut"]:
                diag["delta"] = max(
                    abs(x - y)
                    for a, b in zip(old, four, strict=True)
                    for x, y in zip(a["reads"], b["reads"], strict=True)
                )
            variants = [four, placebo] + ([] if fifth is placebo else [fifth])
            diag["lm_delta"] = self.language_scores(variants, old, hist, lang, check)
        # Preserve a paired four-way determination if the GPU replay differs from the archive.
        rep = join(s["texts"][pick(s, s["losses"], lang)] for s in four)
        diag["different"] = rep != base
        return dict(
            id=z["id"],
            row_hash=post["row_hash"],
            reason=post["reason"],
            edited=edited,
            diag=diag,
            four=four,
            placebo=placebo,
            fifth=None if fifth is placebo else fifth,
        )


def reuse(peer, ds, todo, data, choice, meta):
    """Reuse only identical text paths on the same audio, history and four candidate streams.

    No recognition or reference information from a different utterance is used. A run
    can be read while it is appending rows. A missing row just gets rescored as usual.
    """
    assert peer.resolve() != RUN.resolve()
    assert read(peer / "base" / (ds + ".meta.json")) == meta
    for path in sorted((peer / "score").glob(ds + ".*-of-*.jsonl")):
        with path.open("rb") as stream:
            for buf in stream:
                if not buf.endswith(b"\n"):
                    break
                row = json.loads(buf)
                u = row["id"]
                if u not in todo or not row["diag"]["fresh"]:
                    continue
                post = choice[u]
                if post["text"] == data[u]["hyp"]:
                    row["fifth"] = None
                elif post["text"] != row["edited"]:
                    continue
                else:
                    assert row["fifth"] is not None
                row.update(edited=post["text"], reason=post["reason"], row_hash=post["row_hash"])
                row["diag"]["reused"] = True
                yield row


def replay(engine, ds, args):
    flag = language(ds)
    choice = available(ds, partial=args.snapshot)
    if not choice:
        return 0
    source = RUN / "base" / (ds + ".jsonl")
    meta = read(source.with_suffix(".meta.json"))
    assert meta["rows_sha"] == sha(source)
    assert meta["binary_sha"] == sha(source.with_suffix(".bin"))
    data = rows(source)
    assert choice.keys() <= data.keys()
    ids = {u: i for i, u in enumerate(data) if i % args.parts == args.rank}
    n = 0
    diag = Counter()
    dest = RUN / "score" / f"{ds}.{args.rank}-of-{args.parts}.jsonl"
    with dest.open("ab+") as file, source.with_suffix(".bin").open("rb") as ctx:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file.seek(0)
        done = set()
        while raw := file.readline():
            if not raw.endswith(b"\n"):
                file.truncate(file.tell() - len(raw))
                file.seek(0, 2)
                break
            row = json.loads(raw)
            u = row["id"]
            assert u in ids and u not in done and choice[u]["row_hash"] == row["row_hash"]
            assert row["diag"]["fresh"]
            done.add(u)
        todo = (ids.keys() & choice.keys()) - done
        if args.limit:
            todo = set(sorted(todo)[: args.limit])
        reused = 0
        for peer in args.peer:
            if not todo:
                break
            for existing in reuse(peer, ds, todo, data, choice, meta):
                uid = existing["id"]
                assert uid in todo and uid not in done
                file.write(line(existing).encode())
                done.add(uid)
                todo.remove(uid)
                reused += 1
        if reused:
            file.flush()
            print("matched", ds, args.rank, reused, "identical candidates")
        checks = {u for u in todo if ids[u] // args.parts % 151 == 0}
        print(
            "plan",
            ds,
            args.rank,
            "total",
            len(ids),
            "complete",
            len(done),
            "available",
            len(todo),
            "acoustic",
            len(todo),
            time.ctime(),
        )
        start = time.monotonic()

        def record(u, audio):
            nonlocal n
            z = data[u]
            ctx.seek(z["offset"])
            hist = np.frombuffer(ctx.read(z["size"] * 4), dtype="<i4").tolist()
            assert len(hist) == z["size"]
            try:
                result = engine.score(z, choice[u], audio, hist, flag, u in checks)
            except Exception:
                print("failed", ds, u)
                raise
            assert u not in done
            done.add(u)
            diag.update({k: int(result["diag"][k]) for k in ("different", "fresh", "recut")})
            file.write(line(result).encode())
            n += 1
            if n <= 3 or n % 100 == 0 or diag["fresh"] in (1, 5, 10, 20):
                file.flush()
                print("step", ds, args.rank, n, len(todo), dict(diag), round(time.monotonic() - start, 2))

        if todo:
            for uid, wav, sr, _ in load_corpus(ds, corpus_dir(ds), exclude_ids=data.keys() - todo):
                assert uid in todo and sr == 16000
                record(uid, Audio(wav, sr))
        assert n == len(todo)
        if not args.snapshot and not args.limit:
            assert done == ids.keys()
        print("done", ds, args.rank, len(done), "/", len(ids), dict(diag), time.ctime())
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=TESTS)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--peer",
        type=Path,
        action="append",
        default=[],
        help="Reuse a previously rescored identical path, checked against the input hashes",
    )
    parser.add_argument("--snapshot", action="store_true", help="Consume a partial generation file")
    args = parser.parse_args()
    assert 0 <= args.rank < args.parts
    print("start", args, torch.__version__, torch.cuda.get_device_name())
    engine = Engine()
    for dataset in args.datasets:
        replay(engine, dataset, args)
