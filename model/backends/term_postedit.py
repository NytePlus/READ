"""Opt-in retrieval of public terms. The web client never sees utterances or the model key."""

from __future__ import annotations

import hashlib
import re

from model.backends.llm_postedit import DeepSeekPostEditor
from model.backends.public_sources import close_passages
from model.backends.spelling import _BLOCK, evidence
from model.backends.term_corpus import separate, terms, units
from model.backends.web_search import public_query_text

EN_QUERY = "只查有疑问的公开作品、地名或术语，查询禁含原句和个人信息。无需查答OK。"
MIX_QUERY = "只查有疑问的公开知识术语，查询禁含原句、人名和隐私。无需查答OK。"
PRIVATE = re.compile(
    r"隐私|地址|帐号|账号|密码|学号|电话|姓名|同学|老师|身份证|联系方式|手机|"
    r"\b(?:user|contact|phone|personal|address|login|number|key|password|secret|id|email|student)\b|"
    r"\d{3}|[_@:/.]|<|>",
    re.I,
)


def planner(lang, history):
    if lang not in ("en", "zh-en"):
        raise ValueError("Expected language")
    return DeepSeekPostEditor(
        web="verify", history=history, system_prompt=EN_QUERY if lang == "en" else MIX_QUERY
    )


def uncertain(hyp, edited, frequency):
    """Only launch a tool decision for a lexical change or a rare long Latin word."""
    src = units(hyp)
    if len(src) < 3:
        return False
    return src != units(edited) or any(
        w.isascii() and w.isalpha() and len(w) >= 6 and frequency.get(w, 0) <= 1 for w in src
    )


def approved(hyp, draft, lang, history, decision):
    tool = planner(lang, history)
    if "lookup" not in decision:
        return ""
    if decision["prompt_sha"] != tool.fingerprint(hyp):
        raise ValueError("Stale tool decision")
    tool._verified_call(hyp, decision)
    info = decision["lookup"]
    if lang == "zh-en" and info["kind"] != "term":
        return ""
    q = public_query_text(info["query"], hyp)
    if len(q) > 60 or len(q.split()) > 5 or PRIVATE.search(q) or _BLOCK.search(q):
        return ""
    if lang == "zh-en" and (len(q) > 40 or len(re.findall(r"[\u3400-\u9fff]", q)) > 12):
        return ""
    if len(units(q)) < 2 or not separate(q, [hyp, draft]):
        return ""
    return q


def identifier(query):
    return hashlib.sha256(query.encode()).hexdigest()


def select_hits(hyp, draft, history, lang, query, hits):
    """Reject copies of ASR inputs, dataset pages and unsupported changes."""
    safe = []
    for item in hits[:5]:
        doc = {k: str(item.get(k, ""))[:n] for k, n in (("site", 100), ("title", 160), ("snippet", 360))}
        text = doc["title"] + " " + doc["snippet"]
        if not doc["title"] or _BLOCK.search(text + " " + doc["site"]) or not separate(text, [hyp, draft]):
            continue
        safe.append(doc)
    if lang == "en":
        return close_passages(hyp, draft, evidence(hyp, draft, history, safe))
    cues = set(terms(units(query)))
    relevant = set(terms(units(hyp))) | set(terms(units(draft)))
    scored = []
    for i, doc in enumerate(safe):
        matches = set(terms(units(doc["title"] + " " + doc["snippet"])))
        a, b = len(matches & cues), len(matches & relevant)
        if a and b:
            scored.append((-a, -b, i, doc))
    return [r[-1] for r in sorted(scored)]


def input_hash(dataset, hyp, history):
    from model.backends.public_postedit import DRAFT_PROMPT

    lang = "en" if dataset.startswith("LS-") else "zh-en"
    a = DeepSeekPostEditor(history=history, system_prompt=DRAFT_PROMPT).fingerprint(hyp)
    b = planner(lang, history).fingerprint(hyp)
    return identifier("terms-v1/" + dataset + "/" + a + "/" + b)


def assemble(dataset, hyp, history, draft, text, reason, local, plan, response, request):
    """Integrate a verified tool call once. Local passages are only consumed during scoring."""
    from eval.postedit import parse
    from model.backends.grounded_postedit import passages

    lang = "en" if dataset.startswith("LS-") else "zh-en"
    web = ""
    status = "not_requested"
    used = 0
    usage = {}
    if plan:
        q = approved(hyp, text, lang, history, plan)
        if not q or response.get("key") != identifier(q):
            raise ValueError("Wrong search response")
        docs = select_hits(hyp, text, history, lang, q, response["hits"])
        status = response["status"]
        web = passages(docs, {})
        used = len(docs)
        if docs:
            model = planner(lang, history)
            update = request(lambda: model.integrate(hyp, draft, plan, docs))
            if "failure" not in update:
                new, why = parse(hyp, update, lang)
                usage = {
                    k: update[k] - draft[k] - plan[k] for k in ("input_tokens", "output_tokens", "requests")
                }
                if why in ("edit", "same"):
                    text, reason = new, why
                else:
                    status = "retained_draft"
            else:
                status = "integration_failed"
    library = "\n".join(reversed(local))
    combined = "\n".join(filter(None, (library, web)))
    return dict(
        dataset=dataset,
        language=lang,
        texts=[text],
        reason=reason,
        web="terms",
        request_sha256=input_hash(dataset, hyp, history),
        public_prior=combined,
        local_prior=library,
        web_prior=web,
        web_status=status,
        documents=used,
        integration=usage,
    )
