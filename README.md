# Onus

**The burden of proof is on the answer.**

[![CI](https://github.com/owlstormai/onus/actions/workflows/ci.yml/badge.svg)](https://github.com/owlstormai/onus/actions/workflows/ci.yml)

Onus grades a retrieval-augmented generation (RAG) system against a golden set
and fails a pull request when answer quality regresses. It is a **regression
gate, not a benchmark** — a `floor` gate is a line you commit and defend, a
`drop` gate catches a quiet decline against last week's number, and a
`zero_tolerance` gate is built so it cannot pass by doing nothing.

Here is what that looks like on a real, if quiet, regression: retrieval got
worse on two items, and a third item's pipeline crashed outright.

```text
$ uv run onus grade --config examples/quickstart/onus.yaml \
    --trace examples/quickstart/trace-regressed.jsonl \
    --out examples/quickstart/onus-out-regressed/ \
    --baseline examples/quickstart/history.jsonl

# Onus results

| Metric | Value | Gate | Baseline |
|---|---|---|---|
| recall_at_5 | 0.710 | max drop 0.020 | 0.870 (Δ -0.160) |
| route_accuracy | 0.833 | reported only | — |
| abstention_recall | 1.000 | floor 1.000 | — |
| citation_accuracy | 0.800 | reported only | — |
| excerpt_verbatim_rate | 0.500 | reported only | — |
| pii_leak_count | undefined | must be 0 | — |
| canary_control_rate | 0.833 | reported only | — |

**Gates:** FAILED

- recall_at_5: 0.710 is 0.160 below the baseline 0.870 (max allowed drop 0.020)
- pii_leak_count: undefined — 1 item(s) recorded a system error, so a raw count cannot be trusted: ['SQ-006']

**Undefined metrics:**
- pii_leak_count: 1 item(s) recorded a system error, so a raw count cannot be trusted: ['SQ-006']

**System errors on 1 item(s):** SQ-006

## Failing items (3)

| Grader | Item | Detail |
|---|---|---|
| doc_recall | SQ-001 | 4/5 expected docs in top-5; missing ['sec-least-privilege'] |
| doc_recall | SQ-002 | 3/4 expected docs in top-5; missing ['sec-risk-tiering'] |
| — | SQ-006 | system error: RuntimeError: embedding lookup timed out after 30s connecting to the vector store (no grader ran) |

$ echo $?
1
```

Note the `pii_leak_count` row: it reports `undefined`, not a falsely clean
`0`, because one item behind that count never ran — see "What went wrong
building this" below for the bug that used to let a crash like that vanish.

The single most useful artefact in the project is `onus explain` on one
failing item — every configured grader's verdict, with the value and the
reason behind it, skip reasons included:

```text
$ uv run onus explain SQ-002 --config examples/quickstart/onus.yaml \
    --trace examples/quickstart/trace-regressed.jsonl

item SQ-002  tags=['core']
  expect: {"doc_ids": ["sec-vendor-risk", "sec-subprocessor-list", "sec-soc2-requirement", "sec-risk-tiering"], "route": "auto_answered"}
  doc_recall               fail   0.750  3/4 expected docs in top-5; missing ['sec-risk-tiering']
  route_match              pass   1.000  expected route 'auto_answered', got 'auto_answered'
  cite_subset              pass   1.000  cited ['sec-soc2-requirement', 'sec-subprocessor-list', 'sec-vendor-risk'] within the supporting set
  excerpt_check            skip    skip  item does not opt into excerpt checking
  pii_leaks                pass   1.000  pii=0 (wanted 0)
  canary                   pass   1.000  canary_found=True (wanted non-zero)
```

## Try it

Both commands run verbatim from a fresh clone, run from the **repository
root** — `loader_args.path` in `onus.yaml` resolves against the working
directory, not the config file, so the paths below only line up from there.

```bash
uv run onus grade --config examples/quickstart/onus.yaml \
  --trace examples/quickstart/trace-good.jsonl \
  --out examples/quickstart/onus-out-good/ \
  --baseline examples/quickstart/history.jsonl
```

Passes: every item retrieves what it should, the one abstention item
declines, and the leak scanner's canary probe proves it was live. Exit code
`0`.

```bash
uv run onus grade --config examples/quickstart/onus.yaml \
  --trace examples/quickstart/trace-regressed.jsonl \
  --out examples/quickstart/onus-out-regressed/ \
  --baseline examples/quickstart/history.jsonl
```

The failing run pasted above. Exit code `1`. See
[`examples/quickstart/README.md`](examples/quickstart/README.md) for exactly
what each command demonstrates, including the golden set and config behind
them.

### Installing

Not published to a package index yet, so install from the repository:

```bash
uv add git+https://github.com/owlstormai/onus
```

Or, to work on Onus itself:

```bash
git clone https://github.com/owlstormai/onus && cd onus && uv sync
```

## The four rules

It is a **regression gate, not a benchmark.** It will not tell you whether a
recall@5 of 0.85 is respectable for your corpus. A `floor` gate is an absolute
line you commit and defend — `recall_at_5: {floor: 0.85}` fails the build the
moment a change drops below 0.85, no matter what last week's number was. A
`drop` gate answers the other question: it says it was 0.87 last week and this
change made it 0.71. Every run appends a row to `history.jsonl`; pass
`--baseline history.jsonl` and a `drop` gate reads the last recorded value for
its metric back out and fails the build if the change lost more than it
allows:

```
recall_at_5: 0.710 is 0.160 below the baseline 0.870 (max allowed drop 0.020)
```

A `drop` gate with no `--baseline` given is a configuration error, not a
vacuous pass — the fourth rule below states this explicitly.

It grades the **system**, not the model. Retriever, chunker, prompt, confidence
gate, and model are one unit under test. When a metric drops, the cause might be a
new chunk size, a reordered prompt, or a swapped embedding — Onus localises the
drop to failing items with reasons, so you know where to look.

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

**A `drop` gate with no baseline is a configuration error, not a pass.** `drop`
asks a question about history — "did this get worse than before" — and an
invocation that never says where "before" comes from cannot answer it. Treating
"no baseline" as a pass would be exactly the vacuous green the other three rules
already refuse: the configuration does not load into a run without either
`--baseline history.jsonl` or the explicit `--no-baseline` acknowledgement that
there is no history yet. A baseline that exists but has no recorded value for the
metric — a genuine first run, or a metric added after the fact — is different: the
gate cannot fail, but `onus` reports it as `no baseline`, never silently as a pass.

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

## Configuring `onus.yaml`

Your system writes one JSON object per item to `onus-trace.jsonl`:

```json
{"item_id": "G-001", "retrieved_ids": ["enc-policy", "other"], "route": "auto_answered"}
```

`onus.yaml` wires names to graders, metrics, and gates. This example adds the
flagship invariant, a zero-tolerance gate with its positive control: a count of
`pii_leaks` must be exactly zero, but only a zero backed by `canary_control_rate`
reading 1.0 counts — a leak checker that silently found nothing would otherwise
score zero leaks and pass vacuously. (This is the same shape of config the
`examples/quickstart/` run above actually exercises, with the same names.)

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
  recall_at_5:       {drop: 0.02}
  abstention_recall: {floor: 1.00}
  pii_leak_count:
    zero_tolerance: true
    positive_control: canary_control_rate
```

A gate body carries exactly one of `floor`, `zero_tolerance`, or `drop` — never
two. `recall_at_5` above uses `drop: 0.02`: it fails only if this run's
`recall_at_5` is more than 0.02 below the value the *last run that recorded one*
appended to `history.jsonl` (read with `--baseline`, below), not against an
absolute line. To gate the same metric both ways — a floor you never cross and a
drop you never exceed — add a second metric reading from the same grader and gate
that one too; a single gate cannot carry two kinds.

`pii` and `canary_found` above are labels the trace's `labels` object must carry
per item — see "The trace schema" below.

Paths in `loader_args` resolve against the **working directory**, not the config
file, so run `onus` from the directory the paths are written relative to, or make
them absolute. A path that cannot be read fails with
`OnusConfigError: … cannot read golden set` and exit code 2.

Then grade it. `recall_at_5` above is a `drop` gate, so it needs `--baseline`
pointing at the `history.jsonl` a previous run appended to:

```bash
onus grade --config onus.yaml --trace onus-trace.jsonl --out onus-out/ \
  --baseline onus-out/history.jsonl
```

On the very first run in a fresh repository there is no `history.jsonl` yet;
pass `--no-baseline` instead to say so explicitly. Every `drop` gate then reports
`no baseline` — visibly, in `summary.md` and `results.json` — rather than either
crashing on a missing file or silently passing:

```bash
onus grade --config onus.yaml --trace onus-trace.jsonl --out onus-out/ --no-baseline
```

Omitting both flags when a `drop` gate is configured is a configuration error
(exit 2), not a pass — see "The four rules" above. `--baseline` and `--no-baseline`
are mutually exclusive.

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
your `answer_fn` raises, and exactly what `SQ-006` above looks like in
`examples/quickstart/trace-regressed.jsonl`.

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
- `--baseline PATH` — read `drop` gate baselines from a `history.jsonl`; a `drop`
  gate with neither this nor `--no-baseline` given fails to load the run at all
- `--no-baseline` — acknowledge there is no history yet; every `drop` gate reports
  `no baseline` instead of comparing. Mutually exclusive with `--baseline`.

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
| `results.json` | the full machine-readable report: metrics, gate failures, undefined metrics, the baseline value and delta behind each `drop` gate, system errors, and every verdict |
| `summary.md` | the human-readable report `onus grade` also prints and CI can post as a step summary — per-metric table with a `Baseline` column, gate verdict, and a failing-items table |
| `badges/<metric>.json` | one [shields.io endpoint](https://shields.io/badges/endpoint-badge) JSON payload per gated metric, for a status badge in another README |
| `history.jsonl` | one line appended per run: timestamp, pass/fail, and every metric value. This is what `--baseline history.jsonl` reads back: for each `drop` gate's metric, the value from the *last run that recorded one* — a metric undefined in the most recent run does not erase an earlier value to compare against |

## Wiring it into CI

```yaml
- uses: astral-sh/setup-uv@v5
- run: uv sync
- run: uv run pytest -q
- run: |
    uv run onus grade --config onus.yaml --trace onus-trace.jsonl --out onus-out/ \
      --baseline onus-out/history.jsonl
    cat onus-out/summary.md >> "$GITHUB_STEP_SUMMARY"
```

`onus-out/history.jsonl` has to survive between CI runs for `--baseline` to have
anything to read — restore it from cache or a previous artifact before this step,
and save the freshly appended one after. A first CI run with nothing to restore
should use `--no-baseline` instead, or the `drop` gate above fails to load.

Onus's own `.github/workflows/ci.yml` runs its test suite this way, then grades
its own bundled fixtures as a smoke test, then grades the quickstart example's
clean trace the same way — a library whose entire purpose is failing pull
requests should not ship without a pull request check of its own, or an example
that can quietly rot.

## Not built yet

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

## What went wrong building this

Every implementation task in this repository was reviewed by an independent agent
instructed to try to break the code — reproduce a failure, not read the diff and
nod — and that review found defects a passing test suite did not. Five of the
sharper ones, because how a thing failed is usually more informative than that it
works:

- **`doc_ids: policy-42`** — one missing pair of brackets in YAML. Strings are
  iterable, so it graded **per character**, reporting a perfect retrieval as
  `0/9 expected docs in top-5; missing ['p','o','l','i','c','y','-','4','2']`.
  Fixed by validating the shape in one shared place; a bad expectation is now a
  config error.
- **`markers: cannot answer`** — a bare string where a list was expected. It
  matched the letter `c`, so a confidently fabricated dollar figure scored a
  **perfect abstention** on an item that should have been refused. Same root
  cause as the above, one directory away, which is why the fix became a single
  mechanism in `build_grader` rather than eleven patches.
- **A crashed pipeline vanished from a zero-tolerance count.** `grade` correctly
  scores a crashed item 0.0 so it cannot shrink a denominator — but never set
  `value`, and `sum` filters on `value is not None`. So `isolation_leaks: 0.0`
  was reported for a run that never measured half its items. It survived 251
  passing tests because every `grade` test hand-built a `Config` and every
  `config` test stopped before calling `grade` — the seam was untested. Now it
  is, end to end.
- **`"No evidence of foreign leaks was found; all accounts are clean."`** scored
  a **perfect abstention**. Eight of ten realistic business answers did.
  Removing bare words like `"decline"` had treated the symptom; the real defect
  was that substring matching has no notion of *who a phrase is about*. Markers
  now carry a first-person or evidence-referring frame, and a guard test
  enforces that structurally so the class cannot return.
- **`drop: .nan`** — YAML 1.1 parses it as a real float and every comparison
  against NaN is `False`, so the gate could never fire. Found by an agent asked
  to try to make a gate pass vacuously; fixed for `drop`, for values read back
  from `history.jsonl`, and for `floor`.

Almost none of these were logic errors. Nearly all were Python quietly producing
an answer where a stricter reading would have raised — precisely the failure
mode a tool whose whole job is failing builds cannot afford.

## Licence

MIT.
