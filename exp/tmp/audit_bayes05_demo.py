# 实验目的：把冻结的初稿、工具请求、检索结果、实际五路分数与原始语音配对，生成仅供本地打开的回放。
# Scope                 | audio | positions | original | Flash initial | fifth | selected
# Strict snapshot 4     |    24 |        25 |        5 |            16 |    25 |       25
# Full overlap, cap 160 |    22 |        23 |        5 |            15 |    15 |       10
"""Private playback for previously completed runs. Keep generated files out of Git."""

import base64
import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
from audit_bayes05_variants import source_map, titles
from audit_live24 import LIVE, prepare, read
from audit_live24_editions import EditionSources
from audit_verify24 import DIRECT

from model.backends.chapter_sources import excerpt
from model.backends.live_search import archive_host
from model.backends.llm_postedit import CHECK_PROMPT, CITE_PROMPT, EDIT_PROMPT
from model.backends.public_sources import SOURCE_CHECK
from model.backends.spelling import RANKED_DOCUMENT_LIMIT

PRIVATE = LIVE / "bayes05"
AUDIO = LIVE.parent / "audio-phone24"
CACHE = LIVE / "enhancedStrict4"


def record_audio(path, spans):
    # Standard PCM WAV works in a file URL with no codecs or external server.
    pcm, rate = sf.read(path, dtype="int16")
    assert rate == 16000 and pcm.ndim == 1
    length = len(pcm) / rate
    assert all(0 <= a < b <= length + 0.03 for a, b in spans)
    with io.BytesIO() as buf:
        sf.write(buf, pcm, rate, format="WAV", subtype="PCM_16")
        data = buf.getvalue()
    waveform = [float(np.sqrt(np.mean(p.astype(np.float64) ** 2))) for p in np.array_split(pcm, 164)]
    scale = max(waveform)
    return dict(
        data=base64.b64encode(data).decode(),
        duration=length,
        spans=spans,
        sha256=hashlib.sha256(data).hexdigest(),
        wave=[round(100 * (r / scale) ** 0.55) for r in waveform],
    )


def safe(doc, snippet=False):
    url = doc.get("url", "")
    if re.search(
        r"sk-[a-z0-9_-]{20,}|[?&](?:key|token|session|user|signature)=|[.]bashrc|/users/", url, re.I
    ):
        url = ""
    site = urlsplit(url)
    if (
        site.scheme != "https"
        or site.username
        or site.password
        or not re.fullmatch(r"[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", site.hostname or "")
    ):
        url = ""
    return dict(title=doc["title"], url=url, site=doc["site"], snippet=doc["snippet"] if snippet else "")


def calls(snapshot, n, scopes):
    results = []
    for key in scopes:
        src = (
            snapshot.editions
            if key in ("term", "edition")
            else snapshot.extra
            if key.startswith("source_")
            else snapshot.base
        )
        job = src[n, key.removeprefix("source_")]
        results.append(dict(at=job["at"], scope=key, query=job["query"], hits=[safe(x) for x in job["hits"]]))
    return results


def gather():
    audio = read(AUDIO / "inputs.json")
    times = {r["i"]: r for r in map(json.loads, (AUDIO / "times.jsonl").open())}
    rows = read(PRIVATE / "distinct4.json")
    meta = read(CACHE / "attempts.json")
    snap = EditionSources(LIVE / "fresh4", LIVE / "fresh4", CACHE, distinct=True)
    total = 0
    for item, original, trace in zip(prepare(), audio, rows, strict=True):
        n, ds, q, draft, _, plan = item
        timing = times[n]
        assert n == original["i"] == trace["number"] and trace["id"] == q["id"]
        assert original["text"] == q["current"] == trace["current"]
        assert timing["audio"] == original["audio"] and len(timing["spans"]) == len(trace["markers"])
        paths = CACHE / "single/requests" / q["id"]
        proof = read(paths / "proof.json")
        linked = proof["links"]
        result = read(paths / "output.json")
        number = read(CACHE / "number/requests" / q["id"] / "output.json")
        assert number["text"] == trace["flash"] and not number["meta"]
        trusted = [d for d in proof["evidence"] if archive_host(d["site"])]
        other = read(LIVE / "plans" / f"{n}.json")["plan"]
        lookups = calls(snap, n, meta[n - 1]["calls"])
        title = titles(4)[q["id"]] if not (linked or trusted) else ""
        quote, url = excerpt(q["current"], source_map("distinct4").get(q["id"], []))
        assert bool(quote) == trace["context"]["supplement"]
        docs = [] if quote or title else list(linked.values()) or trusted or proof["evidence"]
        verification = {k: safe(v, True) for k, v in linked.items()}
        total += len(lookups)
        raw = result["raw"]
        trace.update(
            dataset=ds,
            audio=record_audio(timing["audio"], timing["spans"]),
            history=q["history"],
            initial=draft["generated"],
            model=draft["provider_model"],
            plans=[plan.get("lookup"), other.get("lookup")],
            calls=lookups,
            status=raw["verification_status"],
            verified=raw["verified"],
            verification=verification,
            cite=CITE_PROMPT if len(linked) == 1 else EDIT_PROMPT if linked else "",
            priorDocs=[safe(d, True) for d in docs[:RANKED_DOCUMENT_LIMIT]],
            bookTitle=title,
            quote=quote,
            quoteUrl=url,
            edition=meta[n - 1]["edition_used"],
            publicBooks=meta[n - 1]["public_books"],
        )
    assert total == 148 and len(rows) == 24
    bundle = dict(
        entries=rows, prompts=dict(direct=DIRECT, check=CHECK_PROMPT, source=SOURCE_CHECK), searches=total
    )
    payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    def check(value):
        if isinstance(value, dict):
            for v in value.values():
                check(v)
        elif isinstance(value, list):
            for z in value:
                check(z)
        elif isinstance(value, str) and re.search(
            r"sk-[A-Za-z0-9_-]{20,}|/(?:hpc_|Users/)|[.]bashrc|Bearer [a-zA-Z0-9]", value
        ):
            raise ValueError("Unexpected private data or URL")

    check(bundle)
    (PRIVATE / "playback.json").write_text(payload)
    for row in rows:
        print(
            row["number"],
            row["dataset"],
            len(row["calls"]),
            len(row["markers"]),
            round(row["audio"]["duration"], 2),
        )
    print("totals", total, len(rows), sum(len(r["markers"]) for r in rows))


def stages(row, marker, draft, fifth, chosen):
    """Score anchored occurrences after inference. Show adjacent insertions in the displayed excerpt only."""
    from audit_fifth_base import wer
    from audit_fifth_report import occurrence, trace

    ref = wer(row["reference"], "en")
    pos, target = marker["position"], tuple(marker["target"].split())
    assert ref[pos : pos + len(target)] == target
    points = []
    for text in (row["current"], draft, fifth, chosen):
        hyp = wer(text, "en")
        hit, word = occurrence(ref, pos, target, hyp)
        nearby = word
        if not hit:
            _, indices = trace(ref, hyp)
            matched = [i for i, j in enumerate(indices) if j is not None and ref[i] == hyp[j]]
            left = max((indices[i] + 1 for i in matched if i < pos), default=0)
            right = min((indices[i] for i in matched if i >= pos + len(target)), default=len(hyp))
            if 0 < right - left <= 4:
                nearby = " ".join(hyp[left:right])
        points.append(dict(hit=hit, word=word, excerpt=nearby))
    return points


def add_stages(payload):
    test = payload.get("full", {})
    cases = {q["number"]: q for q in test.get("cases", [])}
    linked = {(q["number"], q["target"]): q for q in test.get("overlap", [])}
    data = []
    for row in payload["entries"]:
        number = row["number"]
        for m in row["markers"]:
            points = stages(row, m, row["initial"], row["flash"], row["bayes"])
            for index, key in ((0, "base"), (2, "flash"), (3, "selected")):
                assert points[index]["word"] == m[key]
                assert points[index]["hit"] == m["hit" if index == 3 else key + "_hit"]
            m["stages"] = points
            data.append(points)
            if number in cases:
                q = cases[number]
                v = linked[number, m["target"]]
                points = stages(row, m, q["initial"], q["flash"], q["examples"]["160"]["text"])
                for step, key in zip(points, ("official", "direct", "edited", "160"), strict=True):
                    assert step["word"] == v["word_" + key] and step["hit"] == v["hit_" + key]
                v["stages"] = points
    for tag, group in [("development", data), ("overlap", [q["stages"] for q in linked.values()])]:
        print(tag, len(group), [sum(s[i]["hit"] for s in group) for i in range(4)])


def fields(source, names):
    return {key: source[key] for key in names.split()}


def verbatim(text, excerpt):
    """Keep the spelling emitted by this stage, including accents and capitalization."""
    folded = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    pattern = r"\b" + r"\s+".join(map(re.escape, excerpt.split())) + r"\b"
    match = re.search(pattern, folded, re.I)
    if not match or len(folded) != len(text):
        raise ValueError("Missing or ambiguous replay span")
    return text[match.start() : match.end()]


def run_trace(row, run, output, stages):
    """Pass only recorded hypotheses, decoder choices and display locations to the replay."""
    text = output["bayes"] if "bayes" in output else output["text"]
    markers = {m["target"]: m for m in output["markers"]}
    texts = [row["current"], run["initial"], run["flash"], text]
    locations = []
    for marker in row["markers"]:
        name = marker["target"]
        index = markers[name]["segment"]
        words = [verbatim(t, s["excerpt"]) for t, s in zip(texts, stages[name], strict=True)]
        locations.append(dict(target=name, segment=index, stages=words))
    segments = [fields(s, "texts index costs reads losses") for s in output["segments"]]
    return dict(text=text, markers=locations, segments=segments)


def replay_data(payload):
    result = fields(payload, "prompts searches")
    result["entries"] = []
    full = payload.get("full")
    cases = {}
    if full:
        result["full"] = dict(prompts=full["prompts"], cases=[])
        cases = {q["number"]: q for q in full["cases"]}
    for row in payload["entries"]:
        entry = fields(
            row,
            "number id dataset audio current large-v3 medium nemo omni history initial flash plans calls "
            "verification verified cite priorDocs bookTitle quote quoteUrl units tokens context",
        )
        points = {m["target"]: m["stages"] for m in row["markers"]}
        entry.update(run_trace(row, row, row, points))
        result["entries"].append(entry)
        case = cases.get(row["number"])
        if not case:
            continue
        rerun = fields(
            case,
            "number history initial flash checked web plan at pages decisionFailed webPrior webSources "
            "reason integration",
        )
        output = case["examples"]["160"]
        points = {v["target"]: v["stages"] for v in full["overlap"] if v["number"] == row["number"]}
        rerun.update(run_trace(row, case, output, points))
        rerun.update(fields(output, "context tokens"))
        rerun["before"] = fields(case["examples"]["full"], "context tokens")
        result["full"]["cases"].append(rerun)
    return result


def report_data(payload):
    """Keep evaluation controls in their own document, without recordings or model inputs."""
    full = payload["full"]
    stats = fields(full, "web cross summary retest methods sets")
    columns = "display_index target " + " ".join(
        f"{prefix}_{key}"
        for key in ("baseline", "edited", "full", "half", "160")
        for prefix in ("hit", "word")
    )
    stats["overlap"] = [fields(v, columns) for v in full["overlap"]]
    tests = {v["display_index"]: [s["hit"] for s in v["stages"]] for v in full["overlap"]}
    positions = []
    for row in payload["entries"]:
        for m in row["markers"]:
            positions.append(dict(dev=[s["hit"] for s in m["stages"]], test=tests.get(len(positions) + 1)))
    return dict(full=stats, positions=positions)


def write_page(template_name, destination, payload):
    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if re.search(r"sk-[A-Za-z0-9_-]{20,}|/(?:hpc_|Users/)|[.]bashrc|Bearer [a-zA-Z0-9]", content):
        raise ValueError("Unexpected credentials or local paths in playback")
    safe_data = content.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    template = Path(__file__).resolve().parents[1] / "table2_fifth" / template_name
    html = template.read_text()
    if "__REPLAY_FAVICONS__" in html:
        # Keep public site icons offline, separate from the immutable run payload.
        icons = template.with_name("replay_favicons.json").read_text()
        html = html.replace("__REPLAY_FAVICONS__", icons.replace("<", "\\u003c"))
    assert html.count("__TRACE_PAYLOAD__") == 1
    dest = PRIVATE / destination
    dest.write_text(html.replace("__TRACE_PAYLOAD__", safe_data))
    print(dest.name, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


def render():
    payload = read(PRIVATE / "playback.json")
    full = LIVE.parent / "full05" / "report"
    if (full / "demo.json").is_file():
        payload["full"] = read(full / "demo.json")
    add_stages(payload)
    write_page("replay.html", "table2_bayes05_demo.html", replay_data(payload))
    if "full" in payload:
        write_page("full05-report.html", "table2_bayes05_report.html", report_data(payload))


if __name__ == "__main__":
    if sys.argv[1:] == ["render"]:
        render()
    else:
        gather()
