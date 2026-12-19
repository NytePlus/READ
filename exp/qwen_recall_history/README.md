# Qwen base models on the recovered prompt history

This archive keeps both successes and failures for 13 lexical targets. A question is one
target ID and one exact input string. Case, whitespace, punctuation, line breaks and
trailing spaces are significant. A UID is the first 24 hex characters of SHA-256 of
the UTF-8 encoding of `id + "\0" + prompt`. All 510,610 UIDs and all 510,610 prompt
strings are distinct. The 567,736 source records include repeated snapshots.

## Frozen 39-input check

These numbers come from one singleton generation per model and input.
[Raw continuations](fixed39.json) include the full input, answer and model outputs.
The first prompt per target was optimized extensively on Qwen2-0.5B. The other
two phrasings per target were fixed before the diagnostic run.

| Base checkpoint | Tuned inputs | Rewordings | All 39 |
| --- | ---: | ---: | ---: |
| Qwen2-0.5B | 13/13 | 4/26 | 17/39 (43.59%) |
| Qwen3-1.7B-Base | 3/13 | 5/26 | 8/39 (20.51%) |
| Qwen2.5-3B | 3/13 | 6/26 | 9/39 (23.08%) |
| Qwen2.5-7B | 5/13 | 7/26 | 12/39 (30.77%) |

All four checkpoints are base models. The [1.7B model](https://huggingface.co/Qwen/Qwen3-1.7B-Base)
is from Qwen3. Architecture, training data and model size vary across this comparison.
The 7B singleton check spread the same FP16 weights across three RTX 2080 Ti devices
and host RAM. Checkpoint file hashes are in [models.sha256](models.sha256).

## What is counted

| Split | Unique inputs | Use |
| --- | ---: | --- |
| `fixed39` | 39 | Singleton check above, counted once in the history |
| `saved` | 74,328 | Original prompt records, including raw text prefixes |
| `expanded` | 74,724 | More saved traces, recovered grids and semantic clues |
| `additional` | 90,101 | Additional deterministic grids and initial search batches |
| `legacy` | 193 | Other distinct inputs recovered from earlier experiment logs and scripts |
| `recovered` | 97,673 | Seven reconstructed runs and six reviewed Le Fanu inputs |
| `rounds` | 53,070 | Later rounds, including 695 inputs common to every possible ranking in 31 searches |
| **Recovered history** | **390,128** | **Main comparison across the same questions** |
| `rank` | 116,676 | Separate diagnostic for text variants previously scored with supplied completions |
| `archive_only` | 3,806 | Historical controls or incompatible prompts, excluded from generation |
| **Total preserved** | **510,610** | **506,804 eligible inputs** |

### How many questions target each word?

All four models use the same inputs. The last column counts previously recorded
misses in the main history. It is a subset of the first numeric column. A count
of zero in the supplement means that the earlier suffix search added no distinct
inputs for that target.

| Target | Main history | Supplement | Scored per model | Archive only | Total preserved | Prior misses in history |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Invalides | 2,162 | 10,857 | 13,019 | 158 | 13,177 | 1,122 |
| Horace | 2,207 | 0 | 2,207 | 149 | 2,356 | 2,172 |
| apomorphine | 11,424 | 0 | 11,424 | 257 | 11,681 | 6,517 |
| dumas | 20,359 | 10,559 | 30,918 | 137 | 31,055 | 8,591 |
| zemstvos | 51,455 | 10,860 | 62,315 | 486 | 62,801 | 20,923 |
| Rufus | 2,272 | 9,886 | 12,158 | 732 | 12,890 | 1,879 |
| Mingoes | 18,619 | 9,674 | 28,293 | 395 | 28,688 | 2,562 |
| Peppino | 5,049 | 10,321 | 15,370 | 245 | 15,615 | 1,619 |
| Treddleston | 52,444 | 11,466 | 63,910 | 182 | 64,092 | 5,628 |
| Abbé Conti | 5,792 | 10,325 | 16,117 | 132 | 16,249 | 1,687 |
| Quinson | 16,324 | 9,868 | 26,192 | 143 | 26,335 | 3,668 |
| Chanduras → Sarduris | 17,917 | 11,979 | 29,896 | 238 | 30,134 | 3,564 |
| Wylder’s Hand | 184,104 | 10,881 | 194,985 | 552 | 195,537 | 11,537 |
| **Total** | 390,128 | 116,676 | 506,804 | 3,806 | 510,610 | 71,469 |

The search used gold labels and prior model outputs to find prompts for 0.5B.
This archive measures elicitation on the recovered history. Its description of each
target is uneven, and the variants of a target are correlated. Some old prompts use
wrong premises or aim at a different sense of the same word. A correct continuation
indicates lexical recall under that wording. It does not settle whether the model knows
the underlying fact.

We included every available stored input, from Git revisions through `388f59d`, the
two earlier workspaces, development snapshots and printed experiment records. We also
recreated deterministic combinations from the original templates, source strings and
seeds. We checked recovered grids against retained ranked inputs and recorded batch
sizes. The `seed_batch` category covers first batches before adaptive selection.
Many later search steps only saved their best rows. Missing model-dependent trials
cannot be inferred from a final ranking alone. The counts describe the recoverable
history. They are not the number of calls made during prompt optimization.

The `rank` supplement reconstructs the previous two suffix searches from the saved
beam at every depth and the piece lists at `dead04b` and `7f050fe`. It excludes
anything already in the recovered pool. No supplied completion is passed to the
new generation run. Unlogged HotFlip token proposals are outside the recorded
free-generation traces.

## Recovering later rounds from saved rankings

Ten searches retained enough of their final ranking to recreate every round without
running a model. At a given round, the leading prompts among inputs seen so far
can be read from the final sorted list when enough of those prompts survived.
The original search used a fixed score for each prompt. Each time a later round
needed the best prompts, we checked that the saved subset contained at least that
many from the earlier rounds. We regenerated the next inputs from these prompts,
the original seeds and the original template code. Two searches also needed a
batch-specific selection. Both had enough scores strictly above the final cutoff.

| Search | Rounds | Inputs | Retained rows | Logged counts checked |
| --- | ---: | ---: | ---: | ---: |
| `mark_wylder` | 63 | 21,115 | 150 | 5 |
| `sayce_chanduras` | 9 | 3,105 | 150 | 6 |
| `warm2_abbe_conti` | 3 | 1,380 | 200 | 3 |
| `warm6_mingoes` | 5 | 2,200 | 200 | 5 |
| `discovery_wylder` | 78 | 30,030 | 150 | 11 |
| `palmistry_wylder` | 62 | 23,746 | 150 | 26 |
| `sleeve_wylder` | 15 | 21,300 | 150 | 15 |
| `houses_treddleston` | 9 | 9,697 | 150 | 9 |
| `corpse_wylder` | 64 | 25,064 | 150 | 5 |
| `nuance_treddleston` | 13 | 16,770 | 150 | 13 |
| **Total** | **321** | **154,407** | **1,600** | **98** |

[Recovery checks](recovery.json) include batch sizes, overlap with each retained
ranking and the rounds with printed counts. The report verifies the hashes of the
retained prompt lists in rank order and checks the overlap after each round.
All 1,600 retained prompts are present. In two searches, the second round
exhausted its input budget before any mutation that required an unknown prompt.
The same held in the third round for `nuance_treddleston`. The archived batch
membership for that search is stable under different Python hash seeds. Order
within a batch can vary because it included iteration over Python sets.

In 15 other runs we recovered 5,052 additional input occurrences by regenerating
the part of a round that depends only on a known leading prompt, the seed and
the original code. We stopped before the first operation requiring an unknown
prior prompt. We retained incomplete runs, including their misses.

### When the parent ranking was lost

In 31 searches, the program sometimes drew a fresh prompt or changed a known
starting prompt independently of the ranking. The random stream could advance
by a different number of draws depending on how many terms an unknown parent
had. We tracked every possible draw count. At each point where the paths met,
we kept only proposals common to all arriving paths. The final printed count
gives a lower bound on the number of proposals, since duplicate attempts were
discarded. The archived rows are sorted by input string within each search.
Their original order and outputs remain unknown.

This recovered 695 distinct additional inputs. The same procedure on two
independently reconstructed searches returned six proposals. All six appeared
in the corresponding reconstructions and were counted only once. The
[search parameters](path_inputs.jsonl.gz) include the original seeds and
template lists. To reproduce the calculation with CPython 3.13, run

```sh
python exp/tmp/audit_qwen_prompt_paths.py
```

The 26 occurrences of *the last letter* flagged for review are topics in lists
about Le Fanu's novel. They supply no character of the title and remain eligible.
No missing historical generation was synthesized.

### Limits of the historical records

The [search inventory](search_coverage.tsv) covers 106 adaptive searches. Their
[607 printed counts](search_counts.json) use zero-based rounds. Their final printed
counts sum to 1,901,790 trials. That number includes repeated inputs across runs,
first-token screens and full continuations. For this family of searches alone,
212,793 occurrences can currently be linked to exact inputs. Ten searches are
reconstructed, one ended at its initial batch and 95 have partial coverage.
The per-run totals count initial batches, retained rankings, unambiguously matched
printed examples and verified reconstructions once within each search. The full
question archive also includes many other experiments and deduplicates across
sources. Its size is therefore a different quantity. Unobserved inputs and
unknown historical outcomes never count as misses.

**Weighting matters.** Of 390,128 recovered inputs, 184,104 concern Le Fanu's title.
The per-prompt accuracy therefore weights that title heavily. The mean of the 13
target accuracies gives every target the same weight.

## Earlier runs

The 32 sources named `earlier/…` add 3,533 observations. They come from the
actual scripts, the logged input definitions and the matching terminal output.
Their 3,074 distinct questions overlap the first archive in 279 places. Of the 2,795
new inputs, 193 enter the open-recall evaluation. The other 2,602 remain available
as controls. Earlier instructions, options, spelling hints, demonstrations and wrong
premises were preserved verbatim. Old results with different rules have no effect
on any of the four accuracy scores.

For example, [the early sweep](early130.json) contains all 13 × 10 prompts from
`earlier/no_candidates_search`, including all 130 historical misses. Ten contained
the surname in Le Fanu's title. The new runs use the remaining 120. All 130
remain in the archive. The `meta.target` field records the original
target, including obsolete labels. A `clip` field identifies truncated output.
The `label_inferred_from_log` field marks cases where an exhaustive list of hits
establishes a miss even though the exact generated string was omitted. Results
from forced scoring are stored as metadata, never as generated answers.

To inspect a source in its original order, including failed and excluded rows,
select any name from the first column of [sources.tsv](sources.tsv).

```sh
python exp/tmp/audit_qwen_history_report.py --show-source earlier/no_candidates_search
```

## Read the archive

- [questions.jsonl.gz](questions.jsonl.gz) contains each exact prompt, UID, target ID,
  eligibility, split, flags, origin, and zero-based line references into the observation file.
- [observations.jsonl.gz](observations.jsonl.gz) records every retained source occurrence.
  It preserves the historical `generated` string and `reported_correct` label when
  available. A stored string can be only a first token in an early screen. Missing
  results are unknown. The original records never substitute for a new accuracy score.
- [other_controls.jsonl.gz](other_controls.jsonl.gz) retains 26 records of constrained
  predictions and scores. The corresponding input text also appears in the archive.
- [inventory.json](inventory.json) and [sources.tsv](sources.tsv) count all inputs and
  source occurrences. Multiple sources can describe the same input. `history` is
  `hit`, `miss`, `mixed` or `unknown` according to the available original labels.
  The eligible history includes 71,469 recorded misses, 863 recorded hits, 4 inputs
  with conflicting historical labels, and 317,792 without a label. These tags never
  determine whether an input is scored.

The archive-only split contains prompts with an answer, a direct answer fragment,
a spelling cue, options, demonstrations, a copying request or a reverse definition task.
These flags overlap. An eligible `template_only` row supplies just the bare prefix from
an older question record. Options in source metadata stay out of the model input.
`other_target` marks unrelated target strings such as the author Dumas in a Peppino
clue. `indirect_clue` marks related semantic names, such as a drug brand, another
tribal name or the legacy Chanduras form. The stricter `global_clean` subset also
drops these rows and bare template records.

## Reproduce

Use the [frozen gold file](../qwen2_open_recall_questions.json). The mapping from
Chanduras to Sarduris or Sarduri was supplied for this experiment. The historical
spelling remains uncertain. The Wylder item requires the full title *Wylder's Hand*.

The only model input is the prompt. The decoder uses `do_sample=False`,
`max_new_tokens=8`, and `pad_token_id=tokenizer.eos_token_id`. No chat wrapper,
few-shot examples, options, logits-based answer selection, voting or retries after
a wrong answer are used. Tokenization is independent per example with left padding
and an attention mask. Batch size one is used for the 39 frozen probes. Floating-point
differences across batch shapes and GPU types can change close greedy decisions.

Run from the repository root with PyTorch 2.11.0+cu129 and Transformers 5.13.0.
The original container was
`docker.v2.aispeech.com/sjtu/sjtu_wumengyue-baihan.li-qwen35-vllm:20261218-triton-v1`.
Set `MODEL` to a base checkpoint directory and `OUT` to a new directory for that model.
Use the same directory to resume an interrupted run with the same checkpoint.

```sh
for part in fixed39 saved expanded additional legacy recovered rounds rank
do
    python exp/tmp/audit_qwen_history.py --model "$MODEL" --split "$part" \
        --output "$OUT/$part.jsonl" --batch-size 192 --budget 12288
done
```

The standard-library report checks all source references, inventory counts, input
hashes, exclusions and the 39 singleton results without loading a model.

```sh
python exp/tmp/audit_qwen_history_report.py --fixed-only
```

To include the four new continuations for eligible inputs in a source, use
`--show-source earlier/no_candidates_search --with-predictions` after the
predictions have been packed. Each row retains the earlier result separately.
The primary scorer accepts normalized alias prefixes as in the original probe.
A second score requires a word boundary too, so "Continental" cannot match "Conti".

To see one of the historical misses, read a single row from the archive.

```python
import gzip
import json

with gzip.open("exp/qwen_recall_history/questions.jsonl.gz", "rt", encoding="utf8") as f:
    row = next(q for q in map(json.loads, f) if q["eligible"] and q["history"] == "miss")
print(row["id"], repr(row["prompt"]))
```
