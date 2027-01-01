# Transfer the AISHELL-2 iOS dev temperature to each corpus without refitting.
# |语料|测试句|CER %|MER %|多候选句|开发 T|原始 NLL|校准 NLL|均匀 NLL|固定 T=35.48 NLL|ECE 原始 → 校准|
# |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
# |AISHELL-1|7176|0.32|0.32|4490|7.08|1.1123|0.1816|0.8239|0.3194|0.036 → 0.014|
# |AISHELL-2 iOS|5000|5.38|5.38|2506|35.48|5.6094|0.6808|0.7751|0.6808|0.481 → 0.135|
# |AliMeeting|16358|32.93|32.81|14801|398.11|40.2637|0.9407|0.9473|1.5632|0.887 → 0.295|
# |ASRU|16152|45.74|20.99|16131|1000.00|170.0704|0.9254|0.8633|4.8229|0.960 → 0.330|
# |TALCS|15000|52.32|43.79|14835|1000.00|208.5713|1.1575|1.0864|6.0804|0.977 → 0.312|
import json
import numpy as np
import exp.tmp.audit_aishell_metrics as am
from exp.tmp.audit_aishell_metrics import load, loss, summary, q

q2 = q.parent / "nemo-aishell2"
r = json.loads((q / "report.json").read_text())
r["AISHELL2"] = json.loads((q2 / "report.json").read_text())
r["AISHELL2"] = r["AISHELL2"].get("AISHELL", r["AISHELL2"])
t = r["AISHELL2"]["metrics"]["all"]["t"]
for name, v in r.items():
    am.q = q2 if name == "AISHELL2" else q
    ds = "AISHELL" if name == "AISHELL2" else name
    z = load(ds + "-test")
    a = v["metrics"]["all"]
    assert np.isclose(summary(z, a["t"])["nll"], a["scaled"]["nll"])
    a["transfer_nll"] = loss(z, t).mean()
    if name in ("AISHELL", "AISHELL2", "Ali"):
        ids = [
            x["id"]
            for x in map(json.loads, (am.q / f"inputs.{ds}-test.jsonl").open())
            if len(x["texts"]) > 1
        ]
        clusters = [
            i.split("W")[0] if name != "Ali" else "_".join(i.split("_")[:2])
            for i in ids
        ]
        _, idx = np.unique(clusters, return_inverse=True)
        n = np.bincount(idx)
        sums = np.bincount(idx, weights=loss(z, a["t"]) - loss(z, np.inf))
        ix = np.random.default_rng(42).integers(len(n), size=(10000, len(n)))
        a["clusters"] = len(n)
        a["ci_uniform_delta"] = np.percentile(
            sums[ix].sum(1) / n[ix].sum(1), [2.5, 97.5]
        ).tolist()
    print(
        name,
        v["test"]["full"],
        a["dev"]["n"],
        a["scaled"]["n"],
        a["t"],
        a["raw"]["gap"],
        a["raw"]["nll"],
        a["scaled"]["nll"],
        a["uniform"],
        a["transfer_nll"],
        a["raw"]["ece"],
        a["scaled"]["ece"],
        a["scaled"]["hit"],
        a.get("ci_uniform_delta"),
    )
(q / "complete.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
