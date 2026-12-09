# Scoring harness

Scores a fixed set of sequences with several predictors, so that "the design model says 0.92
and an external model says 0.80" is a measurement rather than a join between two files that
were never meant to be joined.

Three pieces:

    manifest.py        campaign output -> one JSONL row per sequence to score, plus decoys
    score_worker.py    one (scorer, mode, target) cell -> a resumable JSONL ledger of rows
    score_array.slurm  one array task per cell x shard

```bash
python dev/cluster/manifest.py --run runs/* --target hPDL1 \
    --decoys scramble,random --cross-target --out scoring/manifest.jsonl

SHARDS=1 sbatch --array=0-7 dev/cluster/score_array.slurm scoring/manifest.jsonl scoring/rows
```

## Why it is shaped like this

**The sequence travels with its identifier.** Two findings in the 2026-12-08 session were
invalidated by joins: one paired a post-stage endpoint against a mid-trajectory probe row (two
molecules up to 20 of 60 residues apart), the other decoded sequences with `ACDEFGHIKLMNPQRSTVWY`
where bindcraft orders amino acids `ARNDCQEGHILKMFPSTWYV`. Here the manifest carries the sequence
string, every ledger row echoes it back, and `one_hot_sequence` goes through
`protein.AMINO_ACID_INDEX`, so neither failure can recur silently.

**One process per cell, not per sequence.** jax AF2 spends ~107 s on its first call at a given
shape and 1.3 s warm; AF3 spends 148-190 s of XLA compile per process per token bucket. A
process per sequence would spend more time compiling than predicting. Shard a cell only when it
is genuinely large, because each shard pays that start-up again.

**Append-and-skip, not write-at-the-end.** Each row is flushed as it is produced and the ledger
is read back on start, keyed by `(design_id, scorer, mode)`. Re-running the same array after a
partial night finishes it. A row whose prediction raised is written with an `error` field rather
than killing the shard.

## Decoys

`--decoys scramble` shuffles a design's own residues, so composition and length are matched and
only the design is gone; `--decoys random` draws a fresh sequence of the same length;
`--cross-target` re-emits each real binder against every *other* campaign's target, which is the
sharpest control available because the sequence is a genuine folded binder and only the partner
is wrong. All three are seeded off the parent `design_id`, so rebuilding the manifest reproduces
them.

What they measure is whether a scorer can say *no*, which is what a gate is for and which no
model-versus-model comparison tests. First measurement, one design on hPDL1, complex mode,
**n=1 and therefore an anecdote**:

| sequence | Protenix | AF2 monomer |
|---|---:|---:|
| the design | 0.922 | 0.728 |
| composition-matched scramble | 0.611 | 0.066 |
| random 60-mer | 0.509 | 0.071 |

## Scorers

| name | models | note |
|---|---|---|
| `jax_af2_monomer` | `model_1_ptm`, `model_2_ptm` | **the pipeline's own default gate.** `resolve_validation_model` returns `monomer` for any campaign with no scaffold and `copies=1`, so a plain de novo binder is judged by two AF2 *monomer* models reading the complex as one fused chain |
| `jax_af2_multimer` | `model_{1..5}_multimer_v3` | the real multimer stack, which the campaign only reaches via `validation_model: multimer` |
| `of2` | the torch port | section 1 of the findings shows it computes the same function as `jax_af2`; here to re-check that, not as an independent yardstick |
| `protenix` | `protenix_base_default_v1.0.0` | `--protenix-cycles/-steps/-samples` separate "Protenix as the design loop runs it" (1/24/1) from "Protenix at inference settings" (10/200/5) |

Both AF2 pools and Protenix template the target: `af2.py:192`, `af2_pytorch.py:225` and
`af3_protenix.py:355` all build template features from the target coordinates, and Protenix's
`use_template=False` only disables its own template *search*. So no scorer here is "blind to the
target", and a difference between two of them is a difference of architecture or model pool,
never of whether the target was given.

AF3 is deliberately absent: it needs its own venv with CUDA 12 libraries ahead of the system
CUDA 13, so it runs out of process and its rows are produced in the same schema by a separate
bridge.

## Ledger schema

One JSON object per line:

    design_id  run  trajectory  source  parent  target  sequence
    scorer  mode  models  settings
    metrics  {name: value}      mean across models/samples, full precision
    spread   {name: value}      max-min across models/samples; 0.0 for a single model
    seconds

`spread` is recorded because inter-model disagreement is a gating signal in its own right for
AF2, and `--protenix-samples` gives Protenix a comparable one.
