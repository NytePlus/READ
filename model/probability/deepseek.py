"""LLM-ranked, edit-distance-aligned rule-based text priors via DeepSeek Flash API."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from model.probability.models import NextTokenPrior, TextPrior
from model.probability.qwen import TextTokenScore

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"
_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class SpanToken:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class DisagreementRegion:
    """One contiguous range of alignment columns where hypotheses disagree."""

    region_id: int
    col_start: int
    col_end: int
    # For each hypothesis index k, the list of token indices in hypothesis k inside this region.
    hyp_token_indices: tuple[tuple[int, ...], ...]
    # For each hypothesis index k, the joined surface variant string ("" for deletion).
    hyp_variants: tuple[str, ...]


@dataclass(frozen=True)
class GroupAlignment:
    """Multi-sequence edit-distance alignment over a group of hypotheses."""

    tokenized: tuple[tuple[SpanToken, ...], ...]
    # True iff token t of hypothesis k lies in an all-consensus column.
    aligned_mask: tuple[tuple[bool, ...], ...]
    regions: tuple[DisagreementRegion, ...]


def tokenize_with_offsets(text: str) -> list[SpanToken]:
    return [SpanToken(m.start(), m.end(), m.group()) for m in _WORD_RE.finditer(text)]


def _levenshtein_align(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[int | None, int | None]]:
    """Return optimal edit-distance alignment pairs (ref_idx or None, hyp_idx or None)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]  # 0: diag, 1: up (del), 2: left (ins)
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = 2

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            sub_cost = dp[i - 1][j - 1] + (0 if r_tok == hyp[j - 1] else 1)
            del_cost = dp[i - 1][j] + 1
            ins_cost = dp[i][j - 1] + 1
            best = sub_cost
            op = 0
            if del_cost < best:
                best = del_cost
                op = 1
            if ins_cost < best:
                best = ins_cost
                op = 2
            dp[i][j] = best
            back[i][j] = op

    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


def align_token_sequences(
    tokenized: Sequence[Sequence[SpanToken]],
) -> GroupAlignment:
    """Star multiple-sequence edit-distance alignment over K tokenized hypotheses."""
    k_count = len(tokenized)
    if k_count == 0:
        return GroupAlignment(tokenized=(), aligned_mask=(), regions=())

    normed = [[tok.text.casefold() for tok in seq] for seq in tokenized]
    if k_count == 1:
        mask = tuple([True] * len(tokenized[0]))
        return GroupAlignment(
            tokenized=(tuple(tokenized[0]),),
            aligned_mask=(mask,),
            regions=(),
        )

    # Choose pivot minimizing total pairwise edit distance (star MSA center).
    if k_count <= 16:
        best_pivot = 0
        best_total = None
        for i in range(k_count):
            total = 0
            for j in range(k_count):
                if i == j:
                    continue
                pairs = _levenshtein_align(normed[i], normed[j])
                total += sum(
                    1
                    for a, b in pairs
                    if a is None or b is None or normed[i][a] != normed[j][b]
                )
            if best_total is None or total < best_total:
                best_total = total
                best_pivot = i
        pivot_idx = best_pivot
    else:
        pivot_idx = 0

    pivot_len = len(normed[pivot_idx])
    # For each hypothesis k:
    #   slot_ins[k][s] = list of hyp token indices inserted BEFORE pivot position s (0 <= s <= pivot_len)
    #   pivot_map[k][p] = hyp token index aligned to pivot position p, or None (deletion)
    slot_ins: list[list[list[int]]] = [[[] for _ in range(pivot_len + 1)] for _ in range(k_count)]
    pivot_map: list[list[int | None]] = [[None] * pivot_len for _ in range(k_count)]

    for k in range(k_count):
        if k == pivot_idx:
            for p in range(pivot_len):
                pivot_map[k][p] = p
            continue
        pairs = _levenshtein_align(normed[pivot_idx], normed[k])
        next_pivot = 0
        for p_idx, h_idx in pairs:
            if p_idx is None:
                assert h_idx is not None
                slot_ins[k][next_pivot].append(h_idx)
            else:
                pivot_map[k][p_idx] = h_idx
                next_pivot = p_idx + 1

    # Build unified alignment columns: list of length L, each column is list[int | None] of length K.
    columns: list[list[int | None]] = []
    for s in range(pivot_len + 1):
        max_ins = max(len(slot_ins[k][s]) for k in range(k_count))
        for offset in range(max_ins):
            col = [
                slot_ins[k][s][offset] if offset < len(slot_ins[k][s]) else None
                for k in range(k_count)
            ]
            columns.append(col)
        if s < pivot_len:
            col = [pivot_map[k][s] for k in range(k_count)]
            columns.append(col)

    # Identify consensus columns vs disagreement columns.
    is_consensus: list[bool] = []
    for col in columns:
        if any(idx is None for idx in col):
            is_consensus.append(False)
        else:
            first_tok = normed[0][col[0]]  # type: ignore[index]
            is_consensus.append(all(normed[k][col[k]] == first_tok for k in range(1, k_count)))  # type: ignore[index]

    masks = [[False] * len(tokenized[k]) for k in range(k_count)]
    for col_idx, consensus in enumerate(is_consensus):
        if consensus:
            for k in range(k_count):
                tok_idx = columns[col_idx][k]
                if tok_idx is not None:
                    masks[k][tok_idx] = True

    # Merge contiguous non-consensus columns into DisagreementRegion objects.
    regions: list[DisagreementRegion] = []
    col_idx = 0
    while col_idx < len(columns):
        if is_consensus[col_idx]:
            col_idx += 1
            continue
        start_col = col_idx
        while col_idx < len(columns) and not is_consensus[col_idx]:
            col_idx += 1
        end_col = col_idx

        hyp_indices_list: list[tuple[int, ...]] = []
        hyp_variants_list: list[str] = []
        for k in range(k_count):
            idxs = tuple(
                columns[c][k]  # type: ignore[misc]
                for c in range(start_col, end_col)
                if columns[c][k] is not None
            )
            variant = " ".join(tokenized[k][t].text for t in idxs)
            hyp_indices_list.append(idxs)
            hyp_variants_list.append(variant)

        regions.append(
            DisagreementRegion(
                region_id=len(regions),
                col_start=start_col,
                col_end=end_col,
                hyp_token_indices=tuple(hyp_indices_list),
                hyp_variants=tuple(hyp_variants_list),
            )
        )

    return GroupAlignment(
        tokenized=tuple(tuple(seq) for seq in tokenized),
        aligned_mask=tuple(tuple(m) for m in masks),
        regions=tuple(regions),
    )


def rank_to_log_probs(ranks: Sequence[int], *, decay: float = 2.5) -> list[float]:
    """Convert 1-based ranks (ties allowed) into normalized log-probabilities.

    Uses a Boltzmann / Plackett-Luce distribution over unique rank levels:
      weight(r) = exp(-decay * (r - 1))
    Normalized over the competing unique variants so probabilities sum to 1.
    """
    if not ranks:
        return []
    if decay <= 0:
        raise ValueError("decay must be positive")
    unnorm = [-decay * (r - 1) for r in ranks]
    max_v = max(unnorm)
    log_z = max_v + math.log(sum(math.exp(v - max_v) for v in unnorm))
    return [v - log_z for v in unnorm]


def _extract_json_object(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON ranking from LLM response: {raw[:300]}")


def _normalize_ranking(order: Sequence[int], n: int) -> list[int]:
    """Ensure a valid permutation of 1..n (1-based indices) from best to worst."""
    seen: list[int] = []
    for item in order:
        try:
            val = int(item)
        except (TypeError, ValueError):
            continue
        if 1 <= val <= n and val not in seen:
            seen.append(val)
    for val in range(1, n + 1):
        if val not in seen:
            seen.append(val)
    return seen


class DeepSeekFlashRanker:
    """OpenAI-compatible client calling deepseek-v4-flash to rank hypotheses/regions."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
    ):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("LLM_API_KEY")
        if not self.api_key:
            raise ValueError("DeepSeek API key is required")
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model
        self.timeout = timeout

    def _chat(self, system: str, user: str) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
            "thinking": {"type": "disabled"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"DeepSeek API HTTP {exc.code}: {detail}") from exc
        return body["choices"][0]["message"]["content"]

    def rank_regions(
        self,
        context: str,
        hypotheses: Sequence[str],
        region_variants: Sequence[Sequence[str]],
    ) -> list[list[int]]:
        """Rank unique variants for every disagreement region from most to least plausible.

        Returns a list (one per region) of 1-based variant-index permutations (best to worst).
        """
        system = (
            "You are an expert ASR language model rescorer. "
            "Given the preceding context and candidate transcriptions, rank the competing "
            "variants at each disagreement region from MOST plausible (best) to LEAST plausible (worst) "
            "based on grammar, semantics, and consistency with the context. "
            "Return ONLY valid JSON with key 'region_rankings': a list of lists of 1-based integers."
        )
        lines = []
        if context.strip():
            lines.append(f"Context:\n{context.strip()}\n")
        lines.append("Candidate transcriptions:")
        for idx, hyp in enumerate(hypotheses, 1):
            lines.append(f"  H{idx}: {hyp}")
        lines.append("\nDisagreement regions to rank (best to worst using 1-based option numbers):")
        for r_idx, variants in enumerate(region_variants, 1):
            opts = ", ".join(
                f"{v_idx}: {repr(v if v else '<EMPTY/DELETE>')}"
                for v_idx, v in enumerate(variants, 1)
            )
            lines.append(f"  Region {r_idx}: [{opts}]")
        lines.append(
            '\nRespond strictly in JSON: {"region_rankings": [[best_opt, ..., worst_opt], ...]}'
        )

        raw = self._chat(system, "\n".join(lines))
        parsed = _extract_json_object(raw)
        raw_rankings = parsed.get("region_rankings")
        if not isinstance(raw_rankings, list) or len(raw_rankings) != len(region_variants):
            # Fallback: if LLM returned sentence-level 'ranking', project onto each region.
            sent_order = parsed.get("ranking")
            if isinstance(sent_order, list):
                return self._project_sentence_ranking(sent_order, hypotheses, region_variants)
            raise ValueError(f"Unexpected region_rankings in LLM response: {parsed}")
        return [
            _normalize_ranking(order, len(variants))
            for order, variants in zip(raw_rankings, region_variants, strict=True)
        ]

    @staticmethod
    def _project_sentence_ranking(
        sent_order: Sequence[int],
        hypotheses: Sequence[str],
        region_variants: Sequence[Sequence[str]],
    ) -> list[list[int]]:
        norm_sent = _normalize_ranking(sent_order, len(hypotheses))
        alignment = align_token_sequences(
            [tokenize_with_offsets(hypothesis) for hypothesis in hypotheses]
        )
        if len(alignment.regions) != len(region_variants):
            raise ValueError("Sentence ranking and disagreement regions do not match")

        projected = []
        for region, variants in zip(
            alignment.regions, region_variants, strict=True
        ):
            option_by_variant = {
                variant.casefold(): index
                for index, variant in enumerate(variants, 1)
            }
            order = []
            for hypothesis_index in norm_sent:
                variant = region.hyp_variants[hypothesis_index - 1].casefold()
                option = option_by_variant.get(variant)
                if option is None:
                    raise ValueError(
                        "Sentence ranking contains an unknown region variant"
                    )
                if option not in order:
                    order.append(option)
            projected.append(_normalize_ranking(order, len(variants)))
        return projected


class DeespeekFlashApiTextPrior(TextPrior):
    """Rule-based TextPrior backed by edit-distance alignment and deepseek-v4-flash ranking."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = DEFAULT_MODEL,
        aligned_prob: float = 0.5,
        rank_decay: float = 2.5,
        ranker: Callable[[str, Sequence[str], Sequence[Sequence[str]]], list[list[int]]] | None = None,
    ):
        if not 0.0 < aligned_prob < 1.0:
            raise ValueError("aligned_prob must be in (0, 1)")
        if rank_decay <= 0.0:
            raise ValueError("rank_decay must be positive")
        self.aligned_prob = float(aligned_prob)
        self.aligned_log_prob = math.log(self.aligned_prob)
        self.rank_decay = float(rank_decay)
        if ranker is not None:
            self._rank_fn = ranker
        else:
            client = DeepSeekFlashRanker(api_key=api_key, base_url=base_url, model=model)
            self._rank_fn = client.rank_regions
        self._cache: dict[tuple[str, str], list[TextTokenScore]] = {}

    @staticmethod
    def _resolve_context(contexts: Sequence[str] | str, count: int) -> str:
        if isinstance(contexts, str):
            return contexts
        if len(contexts) != count:
            raise ValueError("contexts must match the number of hypotheses")
        unique = set(contexts)
        if len(unique) > 1:
            raise ValueError("All hypotheses in a group must share the same context")
        return next(iter(unique), "")

    def score_group(
        self,
        texts: Sequence[str],
        contexts: Sequence[str] | str = "",
    ) -> list[list[TextTokenScore]]:
        """Align a group of hypotheses, rank disagreement regions via LLM, and assign token log-probs."""
        if not texts:
            return []
        context = self._resolve_context(contexts, len(texts))
        tokenized = [tokenize_with_offsets(t) for t in texts]
        alignment = align_token_sequences(tokenized)

        # Initialize every token with aligned_log_prob; overwrite unaligned regions below.
        per_hyp_logps: list[list[float]] = [
            [self.aligned_log_prob] * len(seq) for seq in alignment.tokenized
        ]
        # Extra deletion penalties (0-token variants in a disagreement region)
        deletion_extras: list[list[TextTokenScore]] = [[] for _ in texts]

        if alignment.regions:
            unique_variants_per_region: list[list[str]] = []
            variant_to_uidx: list[dict[str, int]] = []
            for reg in alignment.regions:
                u_list: list[str] = []
                v_map: dict[str, int] = {}
                for v in reg.hyp_variants:
                    key = v.casefold()
                    if key not in v_map:
                        v_map[key] = len(u_list)
                        u_list.append(v)
                unique_variants_per_region.append(u_list)
                variant_to_uidx.append(v_map)

            rankings = self._rank_fn(context, list(texts), unique_variants_per_region)
            if len(rankings) != len(alignment.regions):
                raise ValueError("Ranker must return one ranking per disagreement region")

            for reg, u_variants, v_map, order in zip(
                alignment.regions,
                unique_variants_per_region,
                variant_to_uidx,
                rankings,
                strict=True,
            ):
                norm_order = _normalize_ranking(order, len(u_variants))
                # Map 0-based unique variant index -> 1-based rank
                rank_of_variant = {opt - 1: r for r, opt in enumerate(norm_order, 1)}
                logp_by_rank_order = rank_to_log_probs(
                    [rank_of_variant[i] for i in range(len(u_variants))],
                    decay=self.rank_decay,
                )
                for k in range(len(texts)):
                    v_uidx = v_map[reg.hyp_variants[k].casefold()]
                    region_logp = logp_by_rank_order[v_uidx]
                    tok_indices = reg.hyp_token_indices[k]
                    if tok_indices:
                        per_tok = region_logp / len(tok_indices)
                        for t_idx in tok_indices:
                            per_hyp_logps[k][t_idx] = per_tok
                    else:
                        # Deletion (empty variant): attach zero-width token score at anchor offset.
                        seq = alignment.tokenized[k]
                        anchor = seq[0].start if seq else 0
                        deletion_extras[k].append(TextTokenScore(anchor, anchor, region_logp))

        results: list[list[TextTokenScore]] = []
        for k, (text, seq) in enumerate(zip(texts, alignment.tokenized, strict=True)):
            scores = [
                TextTokenScore(tok.start, tok.end, float(lp))
                for tok, lp in zip(seq, per_hyp_logps[k], strict=True)
            ]
            scores.extend(deletion_extras[k])
            scores.sort(key=lambda s: (s.start, s.end))
            self._cache[(context, text)] = scores
            results.append(scores)
        return results

    def token_scores(self, text: str, *, context: str = "") -> list[TextTokenScore]:
        """Return per-token scores for REFLECTScore compatibility."""
        key = (context, text)
        if key in self._cache:
            return self._cache[key]
        return self.score_group([text], context)[0]

    def log_probs(
        self, text: str, *, context: str = "", include_eos: bool = False
    ) -> Tensor:
        scores = self.token_scores(text, context=context)
        return torch.tensor([s.log_prob for s in scores], dtype=torch.float32)

    def log_prob(self, text: str, *, context: str = "") -> Tensor:
        return self.log_probs(text, context=context).sum()

    def log_prob_group(
        self, texts: Sequence[str], contexts: Sequence[str] | str = ""
    ) -> Tensor:
        grouped = self.score_group(texts, contexts)
        return torch.tensor([sum(s.log_prob for s in scores) for scores in grouped], dtype=torch.float32)


class DeespeekFlashApiNextTokenPrior(NextTokenPrior):
    """Rule-based NextTokenPrior backed by edit-distance alignment and deepseek-v4-flash ranking."""

    def __init__(
        self,
        *,
        decode_token: Callable[[int], str] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = DEFAULT_MODEL,
        aligned_prob: float = 0.5,
        rank_decay: float = 2.5,
        ranker: Callable[[str, Sequence[str], Sequence[Sequence[str]]], list[list[int]]] | None = None,
    ):
        if not 0.0 < aligned_prob < 1.0:
            raise ValueError("aligned_prob must be in (0, 1)")
        if rank_decay <= 0.0:
            raise ValueError("rank_decay must be positive")
        self.decode_token = decode_token or (lambda tid: str(int(tid)))
        self.aligned_prob = float(aligned_prob)
        self.aligned_log_prob = math.log(self.aligned_prob)
        self.rank_decay = float(rank_decay)
        if ranker is not None:
            self._rank_fn = ranker
        else:
            client = DeepSeekFlashRanker(api_key=api_key, base_url=base_url, model=model)
            self._rank_fn = client.rank_regions
        # Cache keyed by (prefix_tuple, next_token_id) -> float log_prob
        self._transition_cache: dict[tuple[tuple[int, ...], int], float] = {}

    def score_sequence_group(
        self,
        sequences: Sequence[Tensor | Sequence[int]],
        contexts: Sequence[str] | str = "",
    ) -> list[Tensor]:
        """Align a group of token-ID sequences, rank disagreements via LLM, and populate next-token cache."""
        if not sequences:
            return []
        context = DeespeekFlashApiTextPrior._resolve_context(contexts, len(sequences))
        id_seqs: list[list[int]] = [
            [int(x) for x in (seq.tolist() if isinstance(seq, Tensor) else seq)]
            for seq in sequences
        ]

        # Build SpanTokens from decoded token strings.
        tokenized: list[list[SpanToken]] = []
        surface_texts: list[str] = []
        for ids in id_seqs:
            toks: list[SpanToken] = []
            parts: list[str] = []
            pos = 0
            for tid in ids:
                piece = self.decode_token(tid)
                parts.append(piece)
                toks.append(SpanToken(pos, pos + len(piece), piece))
                pos += len(piece) + 1
            tokenized.append(toks)
            surface_texts.append(" ".join(parts))

        alignment = align_token_sequences(tokenized)
        per_seq_logps: list[list[float]] = [
            [self.aligned_log_prob] * len(ids) for ids in id_seqs
        ]

        if alignment.regions:
            unique_variants_per_region: list[list[str]] = []
            variant_to_uidx: list[dict[str, int]] = []
            for reg in alignment.regions:
                u_list: list[str] = []
                v_map: dict[str, int] = {}
                for v in reg.hyp_variants:
                    key = v.casefold()
                    if key not in v_map:
                        v_map[key] = len(u_list)
                        u_list.append(v)
                unique_variants_per_region.append(u_list)
                variant_to_uidx.append(v_map)

            rankings = self._rank_fn(context, surface_texts, unique_variants_per_region)
            if len(rankings) != len(alignment.regions):
                raise ValueError("Ranker must return one ranking per disagreement region")

            for reg, u_variants, v_map, order in zip(
                alignment.regions,
                unique_variants_per_region,
                variant_to_uidx,
                rankings,
                strict=True,
            ):
                norm_order = _normalize_ranking(order, len(u_variants))
                rank_of_variant = {opt - 1: r for r, opt in enumerate(norm_order, 1)}
                logp_by_variant = rank_to_log_probs(
                    [rank_of_variant[i] for i in range(len(u_variants))],
                    decay=self.rank_decay,
                )
                for k in range(len(id_seqs)):
                    v_uidx = v_map[reg.hyp_variants[k].casefold()]
                    region_logp = logp_by_variant[v_uidx]
                    tok_indices = reg.hyp_token_indices[k]
                    if tok_indices:
                        per_tok = region_logp / len(tok_indices)
                        for t_idx in tok_indices:
                            per_seq_logps[k][t_idx] = per_tok

        # Populate (prefix, next_token) -> log_prob cache.
        for ids, lps in zip(id_seqs, per_seq_logps, strict=True):
            for idx, (tid, lp) in enumerate(zip(ids, lps, strict=True)):
                prefix = tuple(ids[:idx])
                self._transition_cache[(prefix, tid)] = float(lp)

        return [torch.tensor(lps, dtype=torch.float32) for lps in per_seq_logps]

    def log_prob(self, value: int, *, text_prefix: Tensor) -> Tensor:
        """log p(x_i | x_<i) from the cached aligned-group transitions (or aligned_prob fallback)."""
        if text_prefix.ndim != 1:
            raise ValueError("text_prefix must be a 1-D sequence of text IDs")
        prefix = tuple(int(x) for x in text_prefix.tolist())
        lp = self._transition_cache.get((prefix, int(value)), self.aligned_log_prob)
        return torch.tensor(lp, dtype=torch.float32)


# Convenience aliases with standard spelling.
DeepSeekFlashApiTextPrior = DeespeekFlashApiTextPrior
DeepSeekFlashApiNextTokenPrior = DeespeekFlashApiNextTokenPrior
