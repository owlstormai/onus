# Onus

**The burden of proof is on the answer.**

Onus grades a retrieval-augmented generation (RAG) system against a golden set and
fails a pull request when answer quality regresses.

It is a **regression gate, not a benchmark.** It will not tell you whether a
recall@5 of 0.85 is respectable for your corpus. It tells you it was 0.87 last
week, this change made it 0.71, and here are the eleven items that started
failing.

It grades the **system**, not the model. Retriever, chunker, prompt, confidence
gate, and model are one unit under test. When a metric drops, the cause might be a
new chunk size, a reordered prompt, or a swapped embedding — Onus localises the
drop to failing items with reasons, so you know where to look.

## The three rules

**A zero-tolerance gate must declare a positive control.** A gate of the form
`count == 0` passes when the system does nothing at all. A retriever that silently
returned nothing would score zero leaks and pass vacuously, so every such gate must
name a companion metric proving the check was live. Miss it and the configuration
does not load.

**Only a deterministic grader may hold a blocking gate. Onus makes zero model
calls.** A build must fail for a reason you can read: `expected 712859.17±0.01,
found [712841.02]` is a bug report, while "the judge scored 0.71" is a shrug — and
a gate that passes Tuesday and fails Wednesday on the same diff stops being
believed. Using a model to grade a model's faithfulness also lets one hallucination
bless another. You may register your own model-backed grader; Onus will report it
and refuse to gate on it.

**An empty denominator is an error, never a score.** Onus separates *not
applicable* — the item declares no expectation, so it is skipped legitimately —
from *unevaluable*, where the item expects something the trace never recorded. The
second is an integration bug, and Onus exits non-zero naming the item and the
missing key before printing any metric. A system that stopped abstaining entirely
must not score 1.0 for abstention precision.

## What it measures

| grader | reads | grades |
|---|---|---|
| `retrieval_recall_at_k` | `retrieved_ids` | fraction of expected documents in the top *k* |
| `retrieval_mrr` | `retrieved_ids` | reciprocal rank of the first expected document |
| `expect_route` | `route` | the routing decision matches |
| `expect_label` | `labels` | one named classification label matches |
| `citation_subset` | `citations` | cited documents lie inside the expected supporting set |
| `excerpt_verbatim` | `citations` | each quoted excerpt is a literal substring of its source |
| `claim_support_mean` | `citations` | mean of the per-claim support scores the system recorded |
| `lexical_containment` | `citations` | fraction of each claim's tokens present in its evidence |
| `abstention_declines` | `answer_text` | the answer expresses a decline when it should |
| `trajectory_budget` | `trace_path` | tool-call and error budgets, and that the run finished |
| `zero_tolerance_count` | `labels` | a counted violation is zero, with its positive control |

Three of these are commonly all called "faithfulness" — averaging per-claim support,
checking an excerpt is verbatim, and checking cited documents are in the supporting
set. They measure different properties, so Onus names them apart and ships nothing
called `faithfulness`. Collapsing them is how a harness starts lying about what it
verified.

## Quickstart

Not published to a package index yet, so install from the repository:

```bash
uv add git+https://github.com/owlstormai/onus
```

Or, to work on Onus itself:

```bash
git clone https://github.com/owlstormai/onus && cd onus && uv sync
```

Your system writes one JSON object per item to `onus-trace.jsonl`:

```json
{"item_id": "G-001", "retrieved_ids": ["enc-policy", "other"], "route": "auto_answered"}
```

`onus.yaml` wires names to graders, metrics, and gates:

```yaml
loader: yaml
loader_args:
  path: data/golden/items.yaml

graders:
  - name: doc_recall
    grader: retrieval_recall_at_k
    k: 5
  - name: route_match
    grader: expect_route

metrics:
  recall_at_5:       {from: doc_recall,  aggregate: mean}
  route_accuracy:    {from: route_match, aggregate: rate}
  abstention_recall: {from: route_match, aggregate: recall, positive: abstained}

gates:
  recall_at_5:       {floor: 0.85}
  abstention_recall: {floor: 1.00}
```

Then grade it:

```bash
onus grade --config onus.yaml --trace onus-trace.jsonl --out onus-out/
```

Exit code 0 means every gate passed, 1 means a gate failed, and 2 means the harness
could not judge — a configuration error or a trace missing something an item
expected. Continuous integration has to tell "your change made it worse" apart from
"the harness is misconfigured", so those never share an exit code.

`onus grade` never imports your code, so any language can produce a trace. Python
consumers can skip writing the loop with `onus run --answer-fn mypkg.evals:answer`.
When a gate goes red, `onus explain <item-id>` prints that item's verdicts and the
values behind them.

## Stated limitation

Deterministic graders measure **checkable proxies, not semantic equivalence**.
Lexical containment cannot confirm that a fluent paraphrase sharing no tokens with
its source is correct. That is a real ceiling, and it is the right trade for
something whose job is to fail builds: a gate needs a low false-alarm rate and a
readable reason far more than it needs nuance.

## Licence

MIT.
