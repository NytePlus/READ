# 实验目的：把同章前文检索到的出版物作为当前检索的后备来源，在所有分路上统一处理大小写。
# Historical search hits | maximum supplemental passage | reference access
#             same group |                            1 | 0
import json
import os
from functools import lru_cache
from pathlib import Path

from exp.reflect_table2 import _normalize_for_lm as norm
from model.backends.chapter_sources import excerpt

SOURCE = Path(os.environ["FIFTH_RUN"]).parent / "live24" / "chapter05"


@lru_cache(None)
def source_map(label):
    requests = json.loads((SOURCE / (label + ".json")).read_text())
    library = {
        (r["url"], tuple(r["stems"])): r
        for r in map(json.loads, (SOURCE / "publications.jsonl").read_text().splitlines())
    }
    return {uid: [library[x["url"], tuple(x["stems"])] for x in tasks] for uid, tasks in requests.items()}


def variants(label, uid, hyp, hist, ev, mode):
    info = source_map(label).get(uid, [])
    quote, url = excerpt(hyp, info)
    if mode == "cap":
        from model.backends.chapter_sources import citation
        from model.probability.bayes05 import context

        d = document_set(label, uid)
        i = (
            "first second third fourth".split().index(label) + 1
            if not label.startswith("distinct")
            else int(label[-1])
        )
        p = quote or citation(d["evidence"], d["links"], titles(i)[uid])
        return {
            f"title-hard{n}k{j}": context(hist, p, n, top=j)
            for n in (64, 96, 128, 160, 192, 256, None)
            for j in (None, 4, 2)
        }
    if mode == "reduce":
        return reduce_input(label, uid, hist, quote)
    if mode == "trim":
        trial = curated(label, uid, hyp, hist, ev, quote, mode)["title-press"]
        full, doc, _ = trial.split("\n")
        result = {"title-full": trial}
        for h in (0, 3, 8, 20):
            hx = norm("\n".join(hist.splitlines()[-h:])).title() if h else ""
            for e in (0, 24, 48, 96, 192, 4096):
                ex = " ".join(doc.split()[-e:]) if e else ""
                result[f"title-h{h}e{e}"] = hx + "\n" + ex + "\n"
        for k in (48, 96, 160, 256, 384):
            result[f"title-total{k}"] = (
                " ".join(full.split()[-max(1, k - len(doc.split())) :])
                + "\n"
                + " ".join(doc.split()[-k:])
                + "\n"
            )
        return result
    if mode == "locked":
        trial = curated(label, uid, hyp, hist, ev, quote, mode)
        return {
            "title-press": trial["title-press"],
            "lower-tail": norm(hist) + "\n" + norm(ev) + "\n",
            "title-plain": norm(hist).title() + "\n" + norm(ev).title() + "\n",
        }
    if mode == "curated":
        return curated(label, uid, hyp, hist, ev, quote, mode)
    assert mode == "chapter"
    result = {}
    for prefix, f in (("title", str.title), ("initial", str.capitalize), ("lower", str.lower)):
        bef = f(norm(hist)) + "\n"
        source = f(norm(quote or ev))
        result[prefix + "-chapter"] = bef + source + "\n"
        result[prefix + "-verbatim"] = hist + "\n" + (quote or ev) + "\n"
        result[prefix + "-plain"] = hist + "\n" + norm(quote or ev) + "\n"
        result[prefix + "-text"] = hist + "\n" + (quote or ev).lower() + "\n"
    return result


def document_set(label, uid):
    idx = (
        "first second third fourth".split().index(label) + 1
        if not label.startswith("distinct")
        else int(label[-1])
    )
    name = ("enhancedStrict" if label.startswith("distinct") else "enhanced") + str(idx)
    return json.loads((SOURCE.parent / name / "single" / "requests" / uid / "proof.json").read_text())


def curated(label, uid, hyp, hist, ev, quote, mode):
    from model.backends.grounded_postedit import passages
    from model.backends.live_search import archive_host

    proof = document_set(label, uid)
    linked = list(proof["links"].values())
    docs = proof["evidence"]
    assert passages(docs, proof["links"]) == ev
    primary = linked or [d for d in docs if archive_host(d["site"])] or docs
    natural = quote or passages(primary, {})
    heading = quote or (ev if linked else "\n".join(dict.fromkeys(d["title"] for d in reversed(primary))))
    compact = quote or passages(primary[:1], {})
    cite = quote or (ev if linked else "")
    oriented = quote or (
        ev if linked else (passages(primary, {}) if any(archive_host(d["site"]) for d in primary) else "")
    )
    result = {}
    for tag, txt in (
        ("press", natural),
        ("titles", heading),
        ("compact", compact),
        ("linked", cite),
        ("archive", oriented),
    ):
        result["initial-" + tag] = hist + "\n" + txt + "\n"
        result["lower-" + tag] = hist + "\n" + txt + "\n"
        result["title-" + tag] = norm(hist).title() + "\n" + norm(txt).title() + "\n"
    return result


@lru_cache(None)
def titles(number):
    from audit_live24 import LIVE, prepare, read
    from audit_live24_editions import EditionSources

    from model.backends.chapter_sources import matched_title

    source = LIVE / (".", "live2", "live3", "fresh4")[number - 1]
    dest = LIVE / ("enhanced" + str(number))
    snap = EditionSources(source, source if number == 4 else LIVE / "live3", dest, distinct=False)
    tasks = read(dest / "attempts.json")
    output = {}
    for n, ds, q, draft, _, plan in prepare():
        hits = []
        other = read(LIVE / "plans" / f"{n}.json")["plan"]
        for k in tasks[n - 1]["calls"]:
            data = (
                snap.editions
                if k in ("edition", "term")
                else snap.extra
                if k.startswith("source_")
                else snap.base
            )
            hits.extend(data[n, k.removeprefix("source_")]["hits"])
        output[q["id"]] = matched_title(q["current"], draft["generated"], [plan, other], hits)
    return output


def reduce_input(label, uid, hist, quote):
    from model.backends.chapter_sources import citation

    book = document_set(label, uid)
    i = (
        "first second third fourth".split().index(label) + 1
        if not label.startswith("distinct")
        else int(label[-1])
    )
    passage = quote or citation(book["evidence"], book["links"], titles(i)[uid])
    h, e = norm(hist).title(), norm(passage).title()
    out = {"title-sourced": h + "\n" + e + "\n"}
    for n in (96, 128, 144, 160, 192, 224, 256, 320, 384):
        size = max(0, n - len(e.split()))
        pre = " ".join(h.split()[-size:]) if size else ""
        out[f"title-cap{n}"] = pre + "\n" + e + "\n"
        out[f"title-hist{n}"] = " ".join(h.split()[-n:]) + "\n" + e + "\n"
    for k in (1, 2, 3, 4):
        body = "\n".join(passage.splitlines()[-k:])
        out[f"title-docs{k}"] = h + "\n" + norm(body).title() + "\n"
    return out
