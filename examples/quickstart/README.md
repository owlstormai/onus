# Quickstart: a security questionnaire

A small, believable golden set — six items, the shape of a real security
questionnaire a RAG system answers from a corpus of internal policy documents
(`items.yaml`). `onus.yaml` wires up five graders and all three gate kinds: a
`floor`, a `zero_tolerance` gate with its positive control, and a `drop` gate
compared against `history.jsonl`.

Run both commands from the **repository root** — `loader_args.path` in
`onus.yaml` resolves against the working directory, not the config file, so
these paths only line up from there.

## 1. A clean run

```bash
uv run onus grade --config examples/quickstart/onus.yaml \
  --trace examples/quickstart/trace-good.jsonl \
  --out examples/quickstart/onus-out-good/ \
  --baseline examples/quickstart/history.jsonl
```

Every item retrieves what it should, the one abstention item declines, and
the leak scanner finds nothing while its canary probe proves it was live.
Exits `0`.

## 2. The same system after a regression

```bash
uv run onus grade --config examples/quickstart/onus.yaml \
  --trace examples/quickstart/trace-regressed.jsonl \
  --out examples/quickstart/onus-out-regressed/ \
  --baseline examples/quickstart/history.jsonl
```

Two things went wrong in this trace, on purpose:

- Retrieval got worse on two items (`SQ-001` and `SQ-002` each drop one
  expected document from their top-5), which drags `recall_at_5` down to
  0.710 — more than the 0.02 the `drop` gate allows below the 0.870
  `history.jsonl` recorded last.
- `SQ-006`'s pipeline crashed. `pii_leak_count` uses `sum`, and a raw count is
  not trustworthy when an item behind it never ran — so the metric reports
  `undefined` rather than a falsely clean `0`, and the zero-tolerance gate
  fails on that basis. This is the same bug described in the top-level
  README's "What went wrong building this" section, now covered by this
  example so it cannot come back unnoticed.

Exits `1`.

## Also worth trying

```bash
uv run onus explain SQ-002 --config examples/quickstart/onus.yaml \
  --trace examples/quickstart/trace-regressed.jsonl
```

prints every configured grader's verdict for one item — pass, fail, and skip
alike, with the value behind each.

```bash
uv run onus grade --config examples/quickstart/onus.yaml \
  --trace examples/quickstart/trace-good.jsonl \
  --out /tmp/onus-only/ --baseline examples/quickstart/history.jsonl \
  --only smoke
```

grades just the one item tagged `smoke` (`SQ-004`) — useful for a fast
sanity check before a full run.
