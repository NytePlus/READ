# Verify which later prompt proposals are guaranteed even if all unlogged rankings are unknown.
# Searches                       Runs   Additional prompts   Matches in full reconstructions
# evolve and develop               31                  695                                 -
# independent comparison            2                    0                               6/6
"""Audit deterministic proposals from 33 seeded searches, without loading a model.

The first round used the original CPython random seed. Later proposals depended
on the ranked prompts. For unknown parents we follow every possible change in
the number of random draws, without using any of their text. At each join we
retain only strings guaranteed by all paths to that point.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import random
import re

from audit_qwen_history_report import BANK, EXP, normalize, read_jsonl, require


def uid(item, prompt):
    return hashlib.sha256((item + "\0" + prompt).encode()).hexdigest()[:24]


class Draws(random.Random):
    """A seekable copy of the random stream at the end of the first batch."""

    def __init__(self, state):
        self.generator = random.Random()
        self.generator.setstate(state)
        self.words = []
        self.pos = 0

    def word(self):
        if self.pos == len(self.words):
            self.words.extend(self.generator.getrandbits(32) for _ in range(4096))
        self.pos += 1
        return self.words[self.pos - 1]

    def random(self):
        # CPython combines the high 27 and 26 bits of two successive words.
        return ((self.word() >> 5) * 67108864 + (self.word() >> 6)) / 9007199254740992

    def getrandbits(self, k):
        require(0 < k <= 32, "A choice exceeded one word")
        return self.word() >> (32 - k)


def parts(x):
    return list(dict.fromkeys(x.split("|") if isinstance(x, str) else x))


def render(g):
    head, ending, sep, fmt, terms = g
    return fmt.format(h=head, c=sep.join(terms), e=ending).strip()


def fresh(rng, axes, vocabulary):
    fields = [rng.choice(values) for values in axes]
    terms = rng.sample(vocabulary, rng.randint(1, min(6, len(vocabulary))))
    return (*fields, tuple(terms))


def mutate(rng, parent, axes, vocabulary, cap):
    fields = list(parent)
    for _ in range(rng.choice([1, 1, 1, 2, 2, 3])):
        op = rng.randrange(12)
        if op < 4:
            fields[op] = rng.choice(axes[op])
            continue
        terms = list(fields[-1])
        i = rng.randrange(len(terms))
        word = rng.choice(vocabulary)
        if op == 4 and len(terms) > 1:
            terms.pop(i)
        elif op == 5 and len(terms) > 1:
            rng.shuffle(terms)
        elif op in (6, 7) and len(terms) < cap:
            terms.insert(rng.randrange(len(terms) + 1), word)
        elif op == 8 and len(terms) > 1:
            terms.append(terms.pop(i))
        else:
            terms[i] = word
        fields[-1] = tuple(dict.fromkeys(terms))
    return tuple(fields)


def unknown_parent(rng, lengths, axes, vocabulary, cap):
    """Overestimate the set of possible draw positions after mutating an unknown parent."""
    n_ops = rng.choice([1, 1, 1, 2, 2, 3])
    states = {(rng.pos, n) for n in lengths}
    for _ in range(n_ops):
        next_states = set()
        for start, n in states:
            rng.pos = start
            op = rng.randrange(12)
            if op < 4:
                rng.choice(axes[op])
                next_states.add((rng.pos, n))
                continue
            rng.randrange(n)
            rng.choice(vocabulary)
            if op == 4 and n > 1:
                next_states.add((rng.pos, n - 1))
            elif op == 5 and n > 1:
                rng.shuffle(list(range(n)))
                next_states.add((rng.pos, n))
            elif op in (6, 7) and n < cap:
                rng.randrange(n + 1)
                # An inserted term may already be present and will be deduplicated.
                next_states.update([(rng.pos, n), (rng.pos, n + 1)])
            elif op == 8 and n > 1:
                next_states.add((rng.pos, n))
            else:
                # Replacing one term can remove at most one distinct term.
                next_states.add((rng.pos, n))
                if n > 1:
                    next_states.add((rng.pos, n - 1))
        states = next_states
    return {pos for pos, _ in states}


def guaranteed(propose, min_attempts):
    """Intersect all histories. Every transition advances the random stream."""
    pending = [0]
    arrivals = {0: (0, set())}
    common = None
    positions = branches = 0
    while pending:
        pos = heapq.heappop(pending)
        depth, shared = arrivals.pop(pos)
        # Using the longest path to a join may stop the shorter ones early.
        # This can discard evidence but cannot create a new guaranteed proposal.
        if depth >= min_attempts:
            common = shared if common is None else common & shared
            continue
        ends, proposal = propose(pos, depth)
        if proposal:
            shared.add(proposal)
        require(ends and min(ends) > pos, "Invalid draw sequence")
        positions += 1
        branches += len(ends)
        for end in ends:
            if end not in arrivals:
                heapq.heappush(pending, end)
                arrivals[end] = depth + 1, shared.copy()
            else:
                old_depth, old_common = arrivals[end]
                arrivals[end] = max(old_depth, depth + 1), old_common & shared
    require(common is not None, "No full search path")
    return sorted(common), positions, branches


def recover(cfg, proof, gold, first_batch):
    item, name = cfg["k"], cfg["search"]
    batch, cap = cfg["bs"], cfg["maxn"]
    vocab = parts(cfg["pool"])
    axes = [parts(cfg["head"]), parts(cfg["end"]),
            cfg["sep"] or [", ", " / ", "; ", " · ", " – ", " | "],
            cfg["fmt"] or [
                "{h}\nKeywords: {c}\n{e}", "{h}\n{c}\n{e}", "{h} ({c}). {e}", "{h} — {c}\n{e}",
                "{h}\nTopics: {c}\n{e}", "{h}\nIndex: {c}.\n{e}", "{h}: {c}. {e}",
                "{h}\n{e} ({c}):", "{h}\nTags: {c}\n{e}"]]
    warm = [(h, e, s, fmt, tuple(c.split("|"))) for h, e, s, fmt, c in cfg.get("warm", [])]
    initial = random.Random(cfg["seed"])
    given = {}
    for _ in range(15 * batch):
        if len(given) >= batch:
            break
        if len(given) < len(warm):
            g = warm[len(given)]
        elif warm:
            g = mutate(initial, initial.choice(warm), axes, vocab, cap)
        else:
            g = fresh(initial, axes, vocab)
        given.setdefault(render(g), g)
    indexed = {uid(item, p): g for p, g in given.items()}
    require(list(indexed) == first_batch and len(indexed) == batch, f"Seed mismatch for {name}")
    leader = indexed[proof["leader"]]
    for g in [*warm, *given.values()]:
        require(g[-1] and len(set(g[-1])) == len(g[-1]), f"Repeated terms in {name}")
    early = {len(g[-1]) for g in given.values()}
    later = range(1, 1 + max(6, cap, *early, *(len(g[-1]) for g in warm)))
    rng = Draws(initial.getstate())
    aliases = [" " + normalize(a) + " " for a in gold["aliases"]]
    avoid = re.compile({
        "treddleston": "treddl", "wylder": r"wyld|\bhand\b", "quinson": "quinson",
        "mingoes": r"\bmingo", "abbe_conti": r"\bconti\b", "peppino": "peppin|Rocca Priori",
        "dumas": r"\bduma", "zemstvos": "zemst", "apomorphine": "apomorph|apokyn|morphine",
        "chanduras": r"\bsardur",
    }[item], re.I)

    def propose(pos, depth):
        rng.pos = pos
        if warm and rng.random() < cfg["copy"]:
            g = mutate(rng, rng.choice(warm), axes, vocab, cap)
        elif rng.random() < cfg.get("novel", 0.13):
            g = fresh(rng, axes, vocab)
        else:
            pick = rng.randrange(cfg["keep"])
            # Only rank one in the first parent pool is known from the log.
            if pick or depth >= batch:
                lengths = early if depth < batch else later
                return unknown_parent(rng, lengths, axes, vocab, cap), None
            g = mutate(rng, leader, axes, vocab, cap)
        p = render(g)
        if p in given or avoid.search(p) or any(a in " " + normalize(p) + " " for a in aliases):
            p = None
        return {rng.pos}, p

    prompts, positions, branches = guaranteed(propose, proof["min_proposals"])
    require(positions == proof["draw_positions"] and branches == proof["branches"],
            f"Changed path counts for {name}")
    require(len(prompts) == proof["unique_prompts"], f"Proposal count mismatch for {name}")
    return [uid(item, p) for p in prompts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    args = parser.parse_args()
    bank = args.bank
    proofs = json.loads((bank / "recovery.json").read_text())["rank_independent_inputs"]
    log = json.loads((bank / "search_counts.json").read_text())
    inputs = {d["search"]: d for d in read_jsonl(bank / "path_inputs.jsonl.gz")}
    gold = {d["id"]: d for d in json.loads((EXP / "qwen2_open_recall_questions.json").read_text())["items"]}
    require(proofs.keys() == inputs.keys(), "Mismatched search names")
    from_source = defaultdict(list)
    leaders = {}
    for r in read_jsonl(bank / "observations.jsonl.gz"):
        source = r["source"]
        if source == "trace/public-output" and r["meta"].get("step") == 0:
            leaders[r["row"]] = r["uid"]
        elif source.partition("/")[2] in proofs:
            from_source[source].append(r["uid"])
    new = checked = 0
    for name, cfg in inputs.items():
        proof = proofs[name]
        counts = log[name]["round_counts"]
        require(proof["leader"] == leaders[proof["trace_row"]], f"Incorrect logged leader for {name}")
        require(log[name]["item"] == cfg["k"] and counts[0] == [0, cfg["bs"]]
                and counts[-1][1] - cfg["bs"] == proof["min_proposals"], f"Bad trial counts for {name}")
        actual = recover(cfg, proof, gold[cfg["k"]], from_source[f"seed_batch/{name}"])
        if proof["status"] == "crosscheck":
            require(set(actual) <= set(from_source[f"recovered/{name}"]), f"Cross-check failed for {name}")
            checked += len(actual)
        else:
            require(proof["status"] == "new" and actual == from_source[f"partial/{name}"],
                    f"Wrong additional inputs for {name}")
            digest = hashlib.sha256("\n".join(actual).encode()).hexdigest()
            require(digest == proof["uid_sha256"], f"Checksum mismatch for {name}")
            new += len(actual)
        print(name, len(actual), proof["status"], flush=True)
    print(f"{new} recovered inputs and {checked} independently confirmed inputs in {len(proofs)} runs")


if __name__ == "__main__":
    main()
