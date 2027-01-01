# 实验目的：不重新访问网络或模型服务，隔离添加原稿、采用纠错稿和使用网页证据三种变化。
# Rows    | tool changed fifth path | require new alignment | fresh API calls
# 36,711  |                    148 |                  134 | 0
"""Use the same 5090, four paths, token budget and lambda. No references or target words."""

import json
import os
import sys
from pathlib import Path

from audit_fifth_base import LM, RUN, corpus_dir, language, line, rows, sha

ROOT = Path(os.environ["FULL05"])
C = ROOT / "controls"
C.mkdir(exist_ok=True)


def changed(ds):
    from audit_full05_draft import get
    from audit_full05_plan import draft

    data, hist = get(ds)
    cache = draft(ds, data, hist)
    final = ROOT / "final" / (ds + ".jsonl")
    frozen = rows(final)
    assert cache.keys() == data.keys() == frozen.keys()
    changed = {}
    for u, r in frozen.items():
        text = cache[u][0]
        if text != r["texts"][0]:
            assert r["integration"] and r["web_prior"]
            changed[u] = text
    return final, data, hist, frozen, changed


def project(ds):
    final, data, _, _, changes = changed(ds)
    subset = {u: t for u, t in changes.items() if t != data[u]}
    manifest = dict(final=sha(final), changed=len(changes), align=subset)
    dest = C / (ds + "-delta.json")
    if dest.exists():
        assert json.loads(dest.read_text()) == manifest
    else:
        dest.write_text(line(manifest))
    print("delta", ds, len(changes), len(subset))


def align(ds, engine):
    import torch
    from audit_fifth_score import Audio, acoustic_segments, load_corpus, word_spans

    # This process runs with the same Table 2 audio imports as the main read job.
    manifest = json.loads((C / (ds + "-delta.json")).read_text())
    assert manifest["final"] == sha(ROOT / "final" / (ds + ".jsonl"))
    targets = manifest["align"]
    base = rows(RUN / "base" / (ds + ".jsonl"))
    lang = language(ds)
    path = C / (ds + "-audio.jsonl")
    seen = set()
    with path.with_suffix(".tmp").open("w") as out, torch.inference_mode():
        for u, wav, sr, _ in load_corpus(ds, corpus_dir(ds), exclude_ids=base.keys() - targets.keys()):
            assert u in targets and u not in seen and sr == 16000
            audio = Audio(wav, sr)
            streams = {}
            texts = [*base[u]["sources"], targets[u]]
            assert len(texts) == 5
            for text in dict.fromkeys(texts):
                losses, attn, pieces = engine.read.acoustic_frames(audio, text=text)
                streams[text] = (losses, word_spans(pieces, attn, language=lang))
                del attn
            tracks = [streams[t] for t in texts]
            out.write(
                line(
                    dict(
                        id=u,
                        four=acoustic_segments(tracks[:4], lang),
                        draft=targets[u],
                        five=acoustic_segments(tracks, lang),
                    )
                )
            )
            seen.add(u)
        assert seen == targets.keys()
    path.with_suffix(".tmp").replace(path)
    print("aligned", ds, len(seen))


def acoustic(ds):
    for path in sorted((ROOT / "acoustic").glob(ds + ".*-of-*.jsonl")):
        with path.open() as f:
            yield from map(json.loads, f)


def check_four(old, new):
    for a, b in zip(old, new, strict=True):
        assert all(a[k] == b[k] for k in ("start", "end", "texts", "reads"))


def rescore(ds, prior):
    from exp.reflect_bayes05 import score
    from model.probability.bayes05 import context

    final, data, hist, frozen, changes = changed(ds)
    digest = sha(final)
    audio = {r["id"]: r for r in map(json.loads, (C / (ds + "-audio.jsonl")).open())}
    assert audio.keys() == {u for u, t in changes.items() if t != data[u]}
    path = C / (ds + "-scores.jsonl")
    seen = set()
    with path.with_suffix(".tmp").open("w") as out:
        for a in acoustic(ds):
            u = a["id"]
            r = frozen[u]
            assert a["row_hash"] == digest and a["edited"] == r["texts"][0] and u not in seen
            seen.add(u)
            different = data[u] != a["edited"]
            assert different == (a["fifth"] is not None)
            if not different and u not in changes:
                continue
            record = dict(id=u, row_hash=digest)
            if different:
                # A fifth copy of the frozen fusion, with the actual main-run LM context.
                prompt = context(hist[u][1], r["public_prior"])
                record["placebo"] = score(prior, a["placebo"], prompt)
            if u in changes:
                # Without the web, use the validated direct draft and local training snippets only.
                seq = a["placebo"]
                if u in audio:
                    assert audio[u]["draft"] == changes[u]
                    check_four(a["four"], audio[u]["four"])
                    seq = audio[u]["five"]
                record["offline5"] = score(prior, seq, context(hist[u][1], r["local_prior"]))
            out.write(line(record))
            if len(seen) % 1000 == 0:
                print(ds, len(seen), len(data))
        assert seen == data.keys()
    path.with_suffix(".tmp").replace(path)
    print("controls", ds, len(seen), len(changes), len(audio))


class Controls:
    """Offline consistency checks. The full runner can reuse the identical five paths per row."""

    def __init__(self, ds, digest):
        self.manifest = json.loads((C / (ds + "-delta.json")).read_text())
        assert self.manifest["final"] == digest
        self.audio = self.load(ds, "audio")
        self.scores = self.load(ds, "scores")
        assert self.audio.keys() == self.manifest["align"].keys()
        self.changed = 0

    @staticmethod
    def load(ds, name):
        with (C / (ds + "-" + name + ".jsonl")).open() as f:
            result = {}
            for r in map(json.loads, f):
                assert r["id"] not in result
                result[r["id"]] = r
            return result

    @staticmethod
    def verify(result, path, ctx):
        from model.probability.bayes05 import decode

        assert result["context_sha256"] == ctx["sha"] and result["weight"] == 2.5
        assert (result["context_tokens"], result["context_units"]) == (ctx["tokens"], ctx["units"])
        losses = [s["losses"] for s in result["segments"]]
        text, parts = decode(path, losses)
        assert parts == result["segments"] and result["texts"] == [text]
        return text

    def evaluate(self, orig, draft, acoustic_row, outputs):
        u = acoustic_row["id"]
        final = acoustic_row["edited"]
        extra = acoustic_row["placebo"]
        predictions = self.scores.pop(u, {})
        if predictions:
            assert predictions["row_hash"] == self.manifest["final"]
        assert ("placebo" in predictions) == (orig != final)
        assert ("offline5" in predictions) == (draft != final)
        placebo = outputs["160"]["text"]
        offline = outputs["no_web"]["text"]
        if orig != final:
            placebo = self.verify(predictions["placebo"], extra, outputs["160"])
        if draft != final:
            self.changed += 1
            seq = extra
            if draft != orig:
                new = self.audio.pop(u)
                assert new["draft"] == draft
                check_four(acoustic_row["four"], new["four"])
                seq = new["five"]
            offline = self.verify(predictions["offline5"], seq, outputs["no_web"])
        return placebo, offline

    def check(self):
        assert not self.audio and not self.scores
        assert self.changed == self.manifest["changed"]


if __name__ == "__main__":
    os.umask(0o077)
    mode, *datasets = sys.argv[1:]
    if mode == "project":
        for ds in datasets:
            project(ds)
    elif mode == "align":
        from audit_fifth_score import Engine

        e = Engine()
        for ds in datasets:
            align(ds, e)
    elif mode == "rescore":
        from model.probability.bayes05 import validate_checkpoint
        from model.probability.segment_prior import SegmentPrior

        model = SegmentPrior(str(LM))
        validate_checkpoint(model.model.config)
        for ds in datasets:
            rescore(ds, model)
    else:
        raise ValueError("Expected project, align or rescore")
