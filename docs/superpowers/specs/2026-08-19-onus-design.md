# Onus — design

*The burden of proof is on the answer.*

**Status:** approved design, not yet implemented
**Date:** 2026-08-19

---

## 1. What Onus is

Onus is a Python library, command-line tool, and GitHub Action that grades
retrieval-augmented generation (RAG — pulling documents into a language model's
context before it answers) systems against a golden set and **fails a pull
request when answer quality regresses**.

It is not an app and not a demo. It is the harness three shipped projects
already needed, extracted:

| repo | existing harness | golden set shape |
|---|---|---|
| ZKicks (`owlstormai/zkicks`) | `zkicks_evals/` — 1,152 lines across `schema`, `graders`, `runner`, `badges`, `books_gate`, `gen_sets` | generated from the seeded simulation; typed `expected` blocks |
| medsec | `evals/run_evals.py` — 126 lines, one inline loop | `golden_set.yaml`, 60 questions with `expected_route` + `expected_doc_ids` |
| VitalPoint | `evals/run_evals.py` — 169 lines | `labels.yaml`, 300 accounts with `archetype`, `risk`, `satisfaction`, `drivers`, `evidence`, `canary`, `withheld` |

Three formats, three runners, five overlapping metrics, three separate homes for
threshold configuration. Onus is the one implementation those three converge on.

### Why the name

"Ground truth" is the correct term of art and a bad package name — generic,
already taken on the Python Package Index (PyPI), and indistinguishable from
thousands of unrelated machine-learning repositories in search. Appending `RAG`
would make a *tool that judges RAG* read like a *demo of RAG*.

**Onus** states the thesis in four letters: the burden of proof sits with the
generated answer, not with the reader. It reads naturally as a command (`onus
run`, `onus gate`), it is free on PyPI, and it supplies the vocabulary the
reports use — every claim either **carries** its burden or fails to.

---

## 2. Non-goals

- **No language-model calls.** Onus ships zero model-backed graders and makes
  zero API requests. See §3.2.
- **No hosted dashboard or service.** Reports are files in the repository and
  text in the CI summary.
- **No statistical significance testing or flake detection across runs.** A run
  is graded against fixed thresholds, not against a distribution of prior runs.
  `history.jsonl` exists for human trend reading only.
- **No non-Python driver.** Non-Python consumers write the trace file themselves;
  that is the point of the file contract (§4).
- **No golden-set generation.** ZKicks' `gen_sets.py` derives questions from its
  simulation. That is project-specific truth computation and stays in the project.

---

## 3. The three invariants

These are the design. Everything else is plumbing. Each one is derived from a
real defect or a real insight found in the three existing harnesses.

### 3.1 A zero-tolerance gate must declare a positive control

VitalPoint's isolation sweep carries this comment:

> a `retrieve()` that silently returned nothing would score zero leaks and pass
> vacuously, so every canary must first prove it IS findable inside its own scope

A gate of the form `count == 0` passes when the system does nothing at all.
Onus therefore requires every zero-tolerance gate to name a companion metric
that proves the check was live. If the control is absent from the configuration,
**config load fails** — this is not a runtime warning.

### 3.2 Only a deterministic grader may hold a blocking gate

All three existing harnesses already grade deterministically, without exception:

| repo | system under test | grader |
|---|---|---|
| ZKicks | real language-model agent (`claude-sonnet-5` in CI, keyed on `ANTHROPIC_EVAL_KEY`) | pure functions: regex numeric parsing with tolerance, `cited ⊆ expected`, a 21-phrase decline-marker list |
| medsec | forced to `cfg["provider"] = "offline"` — *"evals are deterministic"* | `support()` = fraction of a claim's content tokens present in the cited chunk |
| VitalPoint | deterministic brief builder | `cit.excerpt in body` — verbatim substring of the source document |

The system under test may call a model. The grader must not. The reasons:

- **A red gate must be explainable.** `expected 712859.17±0.01, found
  [712841.02]` is a bug report. "the judge scored 0.71" is a shrug, and a gate
  that passes Tuesday and fails Wednesday on the same diff stops being believed.
- **No circularity.** Using a model to grade a model's faithfulness lets one
  hallucination bless another. "This excerpt is a verbatim substring of this
  source document" is checkable; "a model thought it looked grounded" is not.
  Checkability is the entire thesis.
- **Fork-safe CI.** ZKicks already skips its eval job when `ANTHROPIC_EVAL_KEY`
  is unavailable on forks and Dependabot pull requests. A deterministic grader
  runs on every fork pull request with no secrets.
- **Cost at scale.** VitalPoint grades 300 accounts × ~6 checks on every push.

**Stated limitation:** deterministic graders measure *checkable proxies*, not
semantic equivalence. Lexical containment cannot confirm that a fluent
paraphrase sharing no tokens with its source is correct. This is a real ceiling
and belongs in the README, not in a footnote. It is the right trade for
something whose job is to fail builds: a gate needs a low false-alarm rate and a
readable reason more than it needs nuance.

**How this is enforced:** the grader registry (§5) requires each grader to
declare `deterministic: bool`. At config load, Onus walks every gated metric to
its contributing graders; if any is `deterministic=False`, load fails naming the
grader and the gate. Users may register their own model-backed graders — the
registry is public and documented — but those metrics can only be reported, not
gated. There is no mode switch and no setting.

### 3.3 An empty denominator is an error, never a score

Two cases that harnesses habitually conflate:

- **Not applicable** — the item declares no expectation for this grader.
  medsec's abstain questions carry `expected_doc_ids: []`, so recall legitimately
  excludes them from its denominator. Valid; the item is skipped.
- **Unevaluable** — the item declares an expectation the trace did not record.
  This is an integration bug. Onus exits non-zero naming the item id and the
  missing observation key, **before printing any metric**.

If a metric's denominator is empty because every item was skipped, that is also
an error. A metric with nothing in it is not a passing metric.

Concretely, in medsec today:

```python
"abstention_precision": round(abst_tp / (abst_tp + abst_fp), 4) if (abst_tp + abst_fp) else 1.0,
```

A system that stopped abstaining entirely reports `abstention_precision: 1.0` —
a perfect score for never doing the thing. In medsec's case the gate as a whole
still fails, because `abstention_recall` drops to 0.0 and catches it; but the
number itself is false, it sits in a shipped report, and it is exactly what this
invariant eliminates.

---

## 4. Architecture

Three layers. The lower two never import the upper one.

```
onus.core     pure grading: Item, Observation, Grader, Verdict, Metric, Gate
onus.report   results.json, summary.md, shields.io badges, history.jsonl
onus.drive    OPTIONAL, Python only: drives a callable, writes the trace
```

### 4.1 The contract is a file, not an interface

`onus grade` reads a golden set and an `onus-trace.jsonl` and **never imports
the system under test**. Consequences, all of them wanted:

- Language-agnostic. A TypeScript project (e.g. ReOS) can be a consumer.
- Onus's own test suite runs on fixture files — no pipelines, no model loading,
  no index building, fast in CI.
- The GitHub Action has one job: run `onus grade` over committed files.

`onus.drive` is a convenience for Python consumers only, wrapping the callable
seam ZKicks already defines:

```python
AnswerFn = Callable[[str], AnswerRecord]   # zkicks_evals/runner.py, today
```

Nothing in `onus.core` or `onus.report` imports `onus.drive`.

### 4.2 Trace format — `onus-trace.jsonl`

One JSON object per line, one per item. Every field optional except `item_id`.

```json
{"item_id": "G-001",
 "answer_text": "Yes; AES-256 at rest with AWS KMS-managed, HSM-backed keys...",
 "retrieved_ids": ["enc-policy", "keymgmt-sop"],
 "citations": [{"id": "enc-policy", "excerpt": "keys are rotated annually", "support": 0.92}],
 "route": "auto_answered",
 "labels": {"risk": "high", "satisfaction": "frustrated"},
 "trace_path": "data/traces/eval-98dbbd9f.jsonl",
 "error": null}
```

Coverage of the three consumers: `labels` carries VitalPoint's classification
outputs, `trace_path` carries ZKicks' trajectory file, `citations[].support`
carries medsec's per-claim scores, `error` records a pipeline exception so a
crash grades as a failure rather than vanishing.

A grader declares which keys it reads and ignores the rest, so adding a field
never breaks an older configuration.

### 4.3 Golden sets stay where they are

Loaders are pluggable exactly like graders. A repo registers a short function
that yields `Item`s from the shape it already has; Onus ships a default loader
for plain YAML and JSONL. Non-Python consumers emit an `onus-items.jsonl`
alongside their trace.

**Rejected alternative:** a declarative field-mapping block in `onus.yaml`
(`expect: {route: expected_route, doc_ids: expected_doc_ids}`). It starts small
and grows nested paths, transforms, and type coercion until it is a worse
language than Python. A ten-line loader is clearer and unboundedly flexible.

Net effect on the retrofit: nobody edits `golden_set.yaml`'s 60 hand-written
questions or `labels.yaml`'s 300 generated accounts.

### 4.4 Core types

```python
@dataclass(frozen=True)
class Item:
    id: str
    tags: tuple[str, ...]        # e.g. ("abstention",) — selects subsets
    expect: Mapping[str, Any]    # grader-interpreted expectations

@dataclass(frozen=True)
class Observation:
    item_id: str
    data: Mapping[str, Any]      # the trace line, minus item_id

@dataclass(frozen=True)
class Verdict:
    grader: str
    item_id: str
    status: Literal["pass", "fail", "skip"]
    score: float | None          # None when status == "skip"
    detail: str                  # human-readable reason, always populated
```

`Grader` is a protocol: `(Item, Observation) -> Verdict`, plus class-level
`name`, `reads: tuple[str, ...]` (observation keys), and `deterministic: bool`.
Raising `Unevaluable` from a grader triggers §3.3.

`Metric` aggregates verdicts for one grader: `mean`, `precision`, `recall`,
`count`, `rate`. `Gate` is `{floor: float}` or `{zero_tolerance: true,
positive_control: <metric name>}`.

### 4.5 `onus.yaml`

Wires names to registry entries. It transforms no data.

```yaml
loader: medsec_golden          # registered loader name

graders:
  - route_match                # registered grader names, optionally with params
  - name: doc_recall
    grader: retrieval_recall_at_k
    k: 5
  - name: doc_mrr
    grader: retrieval_mrr

metrics:
  recall_at_5:          {from: doc_recall,   aggregate: mean}
  mrr:                  {from: doc_mrr,      aggregate: mean}
  route_accuracy:       {from: route_match,  aggregate: rate}
  abstention_recall:    {from: route_match,  aggregate: recall, positive: abstained}
  abstention_precision: {from: route_match,  aggregate: precision, positive: abstained}

gates:                       # medsec's current evals/thresholds.yaml, verbatim
  recall_at_5:          {floor: 0.85}
  mrr:                  {floor: 0.70}
  abstention_precision: {floor: 0.70}
  abstention_recall:    {floor: 0.85}
  route_accuracy:       {floor: 0.65}
```

Note what §3.3 buys here: medsec gates `abstention_precision` at 0.70, and the
vacuous `1.0` clears that floor comfortably. The suite is saved only by
`abstention_recall`'s 0.85 floor failing alongside it.

This replaces three different threshold homes: medsec's `evals/thresholds.yaml`,
VitalPoint's hardcoded `GATES` dict inside `run_evals.py`, and ZKicks' hardcoded
`THRESHOLDS` dict inside `runner.py`.

### 4.6 Reporting

A merge of ZKicks' `write_outputs` and `badges.py` with medsec's history writer:

- `results.json` — every metric, every gate result, every verdict.
- `summary.md` — sized for `$GITHUB_STEP_SUMMARY`; metric table plus a failing-items
  table capped at 25 rows (ZKicks' `MAX_SUMMARY_FAILURES`), remainder left in JSON,
  so a red gate is actionable without downloading the artifact.
- `badges/<metric>.json` — shields.io endpoint payloads, colored from the same
  thresholds the gates use so a badge can never disagree with a gate.
- `history.jsonl` — one appended line per run for human trend reading.

### 4.7 Command line

- `onus grade --config onus.yaml --trace onus-trace.jsonl --out onus-out/` — the
  whole product; the only command the Action needs.
- `onus run --config onus.yaml` — drive plus grade, Python consumers only.
- `onus badges --results onus-out/results.json --out badges/`
- `onus explain <item-id>` — one item's verdicts and the values behind them, so a
  red gate is debuggable locally without reading `results.json`.

`grade` and `run` both take `--only <tag>` and `--limit N` for subset and smoke
runs, and `--no-gates` to report without enforcing — matching the flags ZKicks'
runner already exposes, which its non-blocking local-model smoke job depends on.

Exit code 1 on any gate failure; exit code 2 on a configuration or evaluability
error (§3.3), which must be distinguishable from a quality regression.

### 4.8 GitHub Action

`owlstormai/onus-action@v1`, packaging ZKicks' existing job sequence: run gates →
write badges → commit badges on `main` only → append `summary.md` to
`$GITHUB_STEP_SUMMARY` → upload the results artifact, preserving the fork-safe
skip when a required secret is unavailable.

---

## 5. Shipped graders

All deterministic. All generic — anything domain-shaped stays in the consumer.

| grader | reads | grades |
|---|---|---|
| `expect_route` | `route` | predicted route equals `expect.route` |
| `expect_label` | `labels` | one named label equals its expectation (VitalPoint risk, satisfaction) |
| `retrieval_recall_at_k` | `retrieved_ids` | fraction of `expect.doc_ids` present in top *k* |
| `retrieval_mrr` | `retrieved_ids` | reciprocal rank of the first expected id |
| `citation_subset` | `citations` | cited ids ⊆ `expect.doc_ids` (ZKicks' `grade_citation`) |
| `excerpt_verbatim` | `citations` | each excerpt is an exact substring of its source (VitalPoint) |
| `claim_support_mean` | `citations[].support` | mean recorded per-claim support ≥ floor (medsec) |
| `lexical_containment` | `citations` | computes containment from claim and evidence text; takes a registered tokenizer, so medsec supplies its own stopwords and morphology folds (`tiered`→`tier`) rather than Onus guessing a default that would disagree with its numbers |
| `abstention_declines` | `answer_text` | a decline marker is present; default list is ZKicks' 21 phrases, overridable |
| `trajectory_budget` | `trace_path` | tool-call and error-retry budgets, final event present; event key names configurable |
| `zero_tolerance_count` | one named numeric key under `labels` | that count is 0; requires a `positive_control` metric per §3.1 |

### 5.1 Three metrics currently sharing one name

The existing repos define three different things all called "faithfulness":

- medsec — mean of per-claim lexical `support` scores → **`claim_support_mean`**
- VitalPoint — cited excerpt is a verbatim substring of the source `body` → **`excerpt_verbatim`**
- ZKicks — cited `doc_ids ⊆ expected supporting set` → **`citation_subset`**

These measure genuinely different properties. Onus ships no grader or metric
named `faithfulness` and documents the three apart; collapsing them is how a
harness starts lying about what it verified. Consumers may still name their own
metric anything they like — Onus wires names, it does not police them.

The medsec retrofit therefore renames a **gated** metric: `faithfulness: 0.90`
becomes `claim_support_mean: 0.90`. Same computation, same floor, new name.

### 5.2 Graders that stay in the consumer

- **ZKicks `numeric_tolerance`** — its numeric parser strips sneaker model codes
  (`GT-2160`), entity prefixes (`DOC-`, `CUST-`, `VEND-`), and bare numbers
  sandwiched between Title-Case words (a colorway, not a dollar figure). Good
  code, not generalizable; a shared library that absorbed every consumer's noise
  filters would rot. `abstention_declines` therefore takes an optional registered
  number-parser parameter for its no-fabricated-figures half, and ZKicks
  registers its own.
- **VitalPoint's isolation sweep** is an active probe, not a grader over a trace:
  it queries every account's scope with every *other* account's canary. The
  system performs the sweep and records, per account item,
  `labels: {canary_found_in_own_scope: true, foreign_leaks: 0}`. Onus then gates
  `foreign_leaks` with `zero_tolerance_count`, positive control =
  `canary_found_in_own_scope` rate == 1.0. This maps cleanly and is the worked
  proof that §3.1 is expressible rather than aspirational.

---

## 6. Retrofit plan — parity first, delete second

**Scope note.** This spec produces **one** implementation plan: the Onus library,
its shipped graders, its command line, and its test suite (§4, §5, §7). The
GitHub Action and the three retrofits are named here so the interface is designed
against real call sites, but each is a follow-on plan of its own:
`onus-action`, then medsec, then VitalPoint, then ZKicks.

Staged order: **medsec → VitalPoint → ZKicks**. medsec first because its runner
is the smallest and its golden set the most conventional; ZKicks last because it
is the most complete repository and the design is derived from it, so it is the
least likely to surprise the interface.

Per repo:

1. Register a loader for the existing golden-set shape. Do not edit the golden set.
2. Add a script that runs the golden set and writes `onus-trace.jsonl`.
3. Write `onus.yaml` reproducing the repo's current metrics and thresholds exactly.
4. Run the existing harness; keep its report.
5. Run `onus grade` over the same inputs.
6. Commit `test_parity.py` asserting every shared metric matches to the precision
   it is printed at. Both harnesses live side by side for this commit.
7. Parity green → delete the hand-rolled runner in a follow-up commit.

Where a number *should* change — medsec's vacuous `abstention_precision: 1.0`
being the known case — the parity test records old and new explicitly and the
pull request explains the badge movement. No badge moves silently.

**Interface freeze:** the core types (§4.4) and trace format (§4.2) may change
freely while only medsec depends on them, and are frozen once VitalPoint's
parity test is green.

---

## 7. Testing

- **`onus.core` and `onus.report`** are tested entirely on fixture golden sets and
  fixture trace files. No pipelines, no models, no indexes.
- **Metric math** — `recall_at_k` and `mrr` verified against hand-computed cases,
  including ties, empty retrievals, and an expected id absent from results.
- **Invariant tests, one per rule in §3** — a zero-tolerance gate without a
  positive control fails config load; a `deterministic=False` grader behind a gate
  fails config load; a missing observation key raises `Unevaluable` and exits 2; an
  all-skipped metric errors rather than reporting a score.
- **Exit codes** — 0 pass, 1 gate failure, 2 configuration or evaluability error.
- **The Action** is tested by a workflow inside the Onus repository that grades a
  bundled example fixture and asserts the exit code, the badge JSON, and the
  summary contents.

---

## 8. Stack

Python 3.12, `uv`, MIT licence, matching the three consumers. Runtime
dependencies held to `pyyaml` only — a tool that gates CI should not drag a
dependency tree into every consumer.

---

## 9. Open questions deferred, not forgotten

- **`onus explain` output format** — plain text first; a richer format only if
  reading `results.json` proves insufficient in practice.
- **Concurrency in `onus.drive`.** The three consumers run their golden sets
  serially today (60, 300, and ~4 sets of items). Parallelism is worth adding only
  if a retrofit shows a real wall-clock problem in CI.
