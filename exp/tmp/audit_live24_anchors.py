# 实验目的：从输入而非答案生成公共文库短语，并核验来源正文的近音专名。
# Windows | phrase words | domains
#    2    | up to 4 each | 2
import json
from audit_live24 import LIVE, prepare, store
from model.backends.spelling import tokens
from model.backends.public_sources import prefixes
from model.backends.web_search import public_query_text


def anchors(hyp, draft):
    raw = tokens(hyp)
    if len(raw) < 7:
        return []
    words = tokens(draft)
    other = " " + " ".join(words) + " "
    spans = [(i, " ".join(raw[i : i + 4])) for i in range(len(raw) - 3)]
    stable = [(i, p) for i, p in spans if f" {p} " in other]
    if not stable:
        return []
    j, tail = stable[-1]
    earlier = [(i, p) for i, p in stable if i + 4 <= j]
    selected = [tail]
    if earlier:
        _, longest = max(earlier, key=lambda p: len(p[1]))
        if longest != tail:
            selected.append(longest)
    result = []
    for p in selected:
        try:
            public_query_text(p, hyp)
        except ValueError:
            continue
        result.append('"' + p + '"')
    return result


if __name__ == "__main__":
    items = []
    cues = []
    for i, ds, q, d, _, plan in prepare():
        alt = json.loads((LIVE / "plans" / f"{i}.json").read_text())["plan"]
        queries = anchors(q["current"], d["generated"])
        items.append(
            dict(n=i, queries=[[x, "archive" if j == 0 else "phrase"] for j, x in enumerate(queries)])
        )
        cues.append(dict(n=i, prefixes=prefixes(plan, alt)))
    store(LIVE / "anchors.json", items)
    store(LIVE / "prefixes.json", cues)
    print(len(items), sum(len(t["queries"]) for t in items))
