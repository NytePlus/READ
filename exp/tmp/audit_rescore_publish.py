# Export reproducible aggregate risk tables and provenance, omitting audio, transcripts and single-utterance predictions.
# test_sets  utterances  reference_units
# 4          36711       644818
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from exp.tmp.audit_rescore_class import Risk
from exp.tmp.audit_rescore_data import ASR, ALL, OUT, TEST, load

PAPER = Path("docs/rescore-risk")
KEYS = [
    "summary",
    "controls",
    "dev-choice",
    "evidence",
    "refit",
    "shift",
    "transfer",
    "diagnostics",
    "decompose",
    "fit-fusion-en",
    "fit-fusion-zh-en",
    "isolate",
    "balance",
    "checks",
    "value",
    "contrasts",
    "repetition",
]


def main():
    result = {k: load(k + ".json") for k in KEYS}
    result["format"] = 2
    result["grid"] = Risk(TEST[0]).grid.tolist()
    result["surfaces"] = {d: Risk(d).surface[0].tolist() for d in ALL}
    result["provenance"] = {ds: load(f"provenance-{ds}.json") for ds in ALL}
    result["sources"] = {ds: load(f"sources-{ds}.json") for ds in ALL}
    result["versions"] = {
        "python": platform.python_version(),
        **{
            n: version(n)
            for n in [
                "numpy",
                "numba",
                "editdistance",
                "markdown-it-py",
                "openai-whisper",
            ]
        },
    }
    files = [
        *ASR.glob("*.jsonl"),
        *ASR.glob("*-cal.json"),
        *(ASR / "packs").glob("*.jsonl"),
    ]
    result["asr_sha256"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
        if any(d in p.name for d in ALL) or p.name.endswith("-cal.json")
    }
    col = [
        "dataset",
        "metric",
        "method",
        "utterances",
        "reference_units",
        "errors",
        "rate_percent",
        "delta_errors_vs_B",
        "delta_pp_vs_B",
        "ci95_low",
        "ci95_high",
        "saved",
        "added",
    ]
    PAPER.mkdir(parents=True, exist_ok=True)
    with (PAPER / "metrics.csv").open("w", newline="") as f:
        sink = csv.writer(f, lineterminator="\n")
        sink.writerow(col)
        for ds in TEST:
            q = result["summary"][ds]
            g = q["geom"]
            b = g["bayes"]
            u = g["units"]
            for k, v in q["scores"].items():
                z = q["paired"].get(k, {})
                sink.writerow(
                    [
                        ds,
                        "WER" if ds.startswith("LS") else "MER",
                        k,
                        g["n"],
                        u,
                        v,
                        round(100 * v / u, 8),
                        v - b,
                        round(100 * (v - b) / u, 8),
                        *[round(x, 8) for x in z.get("ci95", [])],
                        *(["", ""] if "ci95" not in z else []),
                        z.get("saved", ""),
                        z.get("added", ""),
                    ]
                )
    target = PAPER / "results.json"
    target.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    assert json.loads(target.read_text())["summary"] == result["summary"]
    print(target, target.stat().st_size, result["versions"], flush=True)
    print("units", sum(result["summary"][n]["geom"]["units"] for n in TEST), str(OUT))


if __name__ == "__main__":
    main()
