# Onus

**The burden of proof is on the answer.**

Onus grades a retrieval-augmented generation (RAG) system against a golden set and
fails a pull request when answer quality regresses.

It is a **regression gate, not a benchmark.** It will not tell you whether a
recall@5 of 0.85 is respectable for your corpus. Gates are absolute floors you
commit and defend — `recall_at_5: {floor: 0.85}` fails the build the moment a
change drops below 0.85, no matter what last week's number was. Every run
appends a row to `history.jsonl`, so the trend is there to read; Onus does not
read it for you. See "Not built yet" below for what automatic comparison
against a previous run would take.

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

**Only a grader that declares itself deterministic may hold a blocking gate.**
A build must fail for a reason you can read: `expected 712859.17±0.01, found
[712841.02]` is a bug report, while "the judge scored 0.71" is a shrug — and a gate
that passes Tuesday and fails Wednesday on the same diff stops being believed. Using
a model to grade a model's faithfulness also lets one hallucination bless another.

Two things are true and worth separating. **Nothing Onus ships makes a network call
or a model call** — there is no HTTP client in the dependency tree, and no
model-backed grader among the eleven. But for a grader *you* register, the
`deterministic` flag is **trusted, not verified**: a grader can declare
`deterministic = True` and return a different answer each run, and Onus will gate on
it. The check catches an honest declaration of non-determinism, which is what it is
for. Verifying the declaration — by running each gated grader twice on the same
input and comparing — is under "Not built yet".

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

`onus.yaml` wires names to graders, metrics, and gates. This example adds the
flagship invariant, a zero-tolerance gate with its positive control: a count of
`pii_leaks` must be exactly zero, but only a zero backed by `canary_control_rate`
reading 1.0 counts — a leak checker that silently found nothing would otherwise
score zero leaks and pass vacuously.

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
  - name: pii_leaks
    grader: zero_tolerance_count
    label: pii
  - name: canary
    grader: zero_tolerance_count
    label: canary_found
    expect_zero: false

metrics:
  recall_at_5:          {from: doc_recall,  aggregate: mean}
  route_accuracy:       {from: route_match, aggregate: rate}
  abstention_recall:    {from: route_match, aggregate: recall, positive: abstained}
  pii_leak_count:       {from: pii_leaks,   aggregate: sum}
  canary_control_rate:  {from: canary,      aggregate: rate}

gates:
  recall_at_5:       {floor: 0.85}
  abstention_recall: {floor: 1.00}
  pii_leak_count:
    zero_tolerance: true
    positive_control: canary_control_rate
```

`pii` and `canary_found` above are labels the trace's `labels` object must carry
per item — see "The trace schema" below.

Paths in `loader_args` resolve against the **working directory**, not the config
file, so run `onus` from the directory the paths are written relative to, or make
them absolute. A path that cannot be read fails with
`OnusConfigError: … cannot read golden set` and exit code 2.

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

## The trace schema

One JSON object per line, one line per item, keyed by `item_id`. A grader reads
only the keys it needs (see "What it measures" above), so a trace only has to
carry the keys the configured graders actually read.

| key | type | read by | means |
|---|---|---|---|
| `item_id` | string | everything | matches the golden set item's `id`. Required. |
| `answer_text` | string | `abstention_declines` | the system's generated answer |
| `retrieved_ids` | list of strings | `retrieval_recall_at_k`, `retrieval_mrr` | document ids the retriever returned, in rank order |
| `citations` | list of objects | the four citation graders | see below |
| `citations[].id` | string | `citation_subset` | the cited document's id |
| `citations[].excerpt` | string | `excerpt_verbatim` | the quoted text |
| `citations[].source_text` | string | `excerpt_verbatim`, `lexical_containment` | the source passage the excerpt or claim is checked against |
| `citations[].support` | number | `claim_support_mean` | the system's own per-claim support score |
| `citations[].claim` | string | `lexical_containment` | the claim text being checked against `source_text` |
| `route` | string | `expect_route` | the routing decision (e.g. `auto_answered`, `abstained`) |
| `labels` | object | `expect_label`, `zero_tolerance_count` | free-form named labels, e.g. `{"pii": 0, "canary_found": true}` |
| `trace_path` | string | `trajectory_budget` | path to a sub-trace of tool calls for that item |
| `error` | string | — | the pipeline crashed on this item; see below |

An `error` key is not read by any grader — it short-circuits grading entirely. If
a trace line carries `error`, `onus grade` scores that item 0.0 on every
configured grader (never a skip: a crash is a failure, not an absence), and
`onus explain` reports the recorded error and states that no grader ran, rather
than reporting a phantom missing-key bug for whichever key a grader happened to
read first. This is exactly the row `onus run` and `onus.drive.drive` write when
your `answer_fn` raises.

## Command line

| command | does |
|---|---|
| `onus grade --config --trace --out` | grade a trace against the golden set and enforce gates |
| `onus run --config --answer-fn --out` | drive your system over the golden set to produce a trace, then grade it |
| `onus explain <item-id> --config --trace` | print one item's verdicts (or its recorded crash) and the values behind them |
| `onus badges --config --results --out` | rewrite `badges/` from an existing `results.json`, without regrading |

Flags shared by `grade` and `run`:

- `--only tag1,tag2` — grade only items carrying at least one of these tags
- `--limit N` — cap the number of items graded, for a fast smoke run
- `--no-gates` — write the full report but always exit 0, for a dashboard run that should never block

Two extension points, both name-keyed registries a consumer populates before
calling into Onus:

- `register_loader(name)` — decorate a function `(**loader_args) -> Iterable[Item]`
  to teach Onus a golden-set shape of your own; `onus.yaml`'s `loader:` then names
  it. Two loaders ship: `yaml` (`loader_args: {path, root: items}`, a mapping with
  a list under `root`) and `jsonl` (`loader_args: {path}`, one item object per
  line) — both accept `id`, `expect`, and optional `tags` per item.
- `register_tokenizer(name)` — decorate a function `(str) -> set[str]` and pass
  its name to `lexical_containment`'s `tokenizer` parameter. The shipped default,
  `simple`, lowercases and splits on `\w+` with no stopwords and no stemming —
  deliberately plain, so a harness whose own tokenizer folds `tiered` to `tier`
  must register that fold explicitly rather than have Onus guess and silently
  disagree with the numbers it replaced.

## Output artefacts

`onus grade --out onus-out/` writes:

| file | is |
|---|---|
| `results.json` | the full machine-readable report: metrics, gate failures, undefined metrics, system errors, and every verdict |
| `summary.md` | the human-readable report `onus grade` also prints and CI can post as a step summary — per-metric table, gate verdict, and a failing-items table |
| `badges/<metric>.json` | one [shields.io endpoint](https://shields.io/badges/endpoint-badge) JSON payload per gated metric, for a status badge in another README |
| `history.jsonl` | one line appended per run: timestamp, pass/fail, and every metric value — a trend for you to read; see "Not built yet" |

## Wiring it into CI

```yaml
- uses: astral-sh/setup-uv@v5
- run: uv sync
- run: uv run pytest -q
- run: |
    uv run onus grade --config onus.yaml --trace onus-trace.jsonl --out onus-out/
    cat onus-out/summary.md >> "$GITHUB_STEP_SUMMARY"
```

Onus's own `.github/workflows/ci.yml` runs its test suite this way, then grades
its own bundled fixtures as a smoke test — a library whose entire purpose is
failing pull requests should not ship without a pull request check of its own.

## Not built yet

- **Comparing a run against a previous one.** `history.jsonl` records every run,
  but nothing reads it back — Onus's gates are absolute floors, not "did this get
  worse than last time." Automatic regression comparison against history is the
  top intended addition.
- **Verifying that a gated grader is actually deterministic.** The flag is
  currently trusted. Running each gated grader twice on the same input and comparing
  verdicts would make the second rule observed rather than declared: an honest grader
  pays a doubled call on a pure function, a mislabelled one gets caught.
- **Resolving `loader_args` paths relative to the config file** rather than the
  working directory, which is what most readers expect.
- The GitHub Action above is a snippet to paste in, not a published, versioned
  Action of its own.

## Stated limitation

Deterministic graders measure **checkable proxies, not semantic equivalence**.
Lexical containment cannot confirm that a fluent paraphrase sharing no tokens with
its source is correct. That is a real ceiling, and it is the right trade for
something whose job is to fail builds: a gate needs a low false-alarm rate and a
readable reason far more than it needs nuance.

## Licence

MIT.
