"""Opt-in, public English audio only. One draft and at most one edit verification."""

from __future__ import annotations

import hashlib
import http.client
import json
from collections.abc import Callable
from dataclasses import dataclass, field

from model.backends.llm_postedit import (
    EVIDENCE_PROMPT,
    KEY_ENV,
    DeepSeekPostEditor,
)
from model.backends.live_search import SEARCH_ID
from model.backends.spelling import RANKED_DOCUMENT_LIMIT, close_passages, evidence
from model.backends.web_search import public_query_text, search_web

DRAFT_PROMPT = "结合前文和世界知识纠正转写中的同音或近音错误，只输出修正后的当前句。"
VERSION = "en-public-all-sources-v1"


@dataclass(frozen=True)
class GroundedPostEditor:
    """Adapt a search client returning documents to the same one-candidate interface.

    The default is DDGS. External providers can implement lookup(query, scope),
    returning site/title/snippet dictionaries. Supply a unique provider_id for
    each engine and snapshot. Do not enable public lookup on private transcripts.
    """

    key_env: str = KEY_ENV
    history: str = ""
    lookup: Callable[[str, str], list[dict]] | None = field(default=None, repr=False)
    provider_id: str = SEARCH_ID
    web: str = field(default="public", init=False)

    def __post_init__(self):
        if self.lookup is not None and (not callable(self.lookup) or self.provider_id == SEARCH_ID):
            raise ValueError("Pass a search callable and a cache-specific provider ID")
        if not self.provider_id or not isinstance(self.provider_id, str):
            raise ValueError("Invalid search provider ID")

    def _editors(self):
        return (
            DeepSeekPostEditor(history=self.history, key_env=self.key_env, system_prompt=DRAFT_PROMPT),
            DeepSeekPostEditor(history=self.history, key_env=self.key_env, web="check"),
        )

    def fingerprint(self, hyp):
        """Bind a cached candidate to the input, model requests, search client and ranking policy."""
        direct, check = self._editors()
        payload = [VERSION, self.provider_id, direct.fingerprint(hyp), check.fingerprint(hyp),
                   EVIDENCE_PROMPT, RANKED_DOCUMENT_LIMIT]
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()

    def generate(self, hyp):
        direct, check = self._editors()
        draft = direct.generate(hyp)
        if draft["finish"] != "stop" or not draft["generated"].strip():
            return draft
        plan = check.plan(hyp)
        selected, calls, failures = self.retrieve(hyp, draft["generated"], plan)
        result = check.verify_edits(hyp, draft, plan, selected)
        result.update(
            searches=calls,
            failed_searches=failures,
            results=len(selected),
            lookup_status="requested" if "lookup" in plan else "unavailable",
            verified_count=len(result.pop("verified")),
            search_provider=self.provider_id,
        )
        return result

    def queries(self, hyp, draft, plan):
        """Public, allowlisted search clients only. No transcript, history or cue sent wholesale."""
        primary = ""
        if "lookup" in plan:
            # A cached plan must pass the same checks before any network I/O.
            _, check = self._editors()
            if plan.get("prompt_sha") != check.fingerprint(hyp):
                raise ValueError("Search request does not match this utterance and history")
            check._verified_call(hyp, plan)
            primary = public_query_text(plan["lookup"]["query"], hyp)
        return [(primary, scope) for scope in ("archive", "general")] if primary else []

    def retrieve(self, hyp, draft, plan):
        queries = self.queries(hyp, draft, plan)
        docs = []
        calls = failures = 0
        for query, scope in queries:
            if not query:
                continue
            calls += 1
            try:
                if self.lookup is None:
                    results = search_web(query, archive=True) if scope == "archive" else search_web(query)
                else:
                    results = self.lookup(query, scope)
                if not isinstance(results, list):
                    raise ValueError("Search results must be a list")
                for hit in results[:5]:
                    if isinstance(hit, dict) and all(
                        isinstance(hit.get(k), str) for k in ("site", "title", "snippet")
                    ):
                        doc = {k: hit[k][:1600] for k in ("site", "title", "snippet")}
                        if isinstance(hit.get("url"), str):
                            doc["url"] = hit["url"][:512]
                        docs.append(doc)
            except (OSError, ValueError, http.client.HTTPException):
                failures += 1
        ranked = evidence(hyp, draft, self.history, docs)
        return close_passages(hyp, draft, ranked), calls, failures
