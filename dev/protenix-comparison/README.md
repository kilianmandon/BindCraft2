# Protenix vs AF2: a 4-trajectory head-to-head on hPDL1

Session of 2026-12-01, on the `of2-design-model` branch. Two campaigns run back to back on one
24 GiB card, identical in everything but `design_model`.

Confidence is marked per claim. The headline numbers are **4 trajectories per arm**, which is
a tenth of a real campaign, so most of this is "worth following up", not "established". Where a
number is biased by the pipeline's own stopping rules, that is said next to the number rather
than in a footnote.

## What was run

Run from the repo root; both configs write to a relative `project_folder` (`results/cmp_*`).

```sh
# Protenix: LAYERNORM_TYPE is required (see "Scripts" below), PROTENIX_ROOT_DIR holds the checkpoint
LAYERNORM_TYPE=torch PROTENIX_ROOT_DIR=/root \
  python -m bindcraft.cli design dev/protenix-comparison/configs/protenix.json   # 16:29 -> 18:06

python -m bindcraft.cli design dev/protenix-comparison/configs/af2.json          # 18:10 -> 18:21
```

Both: hPDL1, fixed binder length 60, `max_trajectories: 4`, `campaign_seed: 0`,
`design_recycles: 1`, `validation_recycles: 3`, `design_dropout: true`, `desperation: false`,
default stage plan (screen 50 / refine 25 / anneal 45 / harden 5 / mutate 15 = 140 steps).

Both arms validated on **the same two models**, `model_1_ptm` + `model_2_ptm` - confirmed in
each `campaign_metadata.json`. See "Fairness" below for why that is not as symmetric as it
sounds.

## Results

### Cost — solid, directly measured

| | Protenix | AF2 |
|---|---:|---:|
| wall clock, 4 trajectories | **97 min** | **10 min** |
| trajectories run to completion | 4 of 4 | 2 of 4 |
| gradient steps executed | 560 | 450 |
| per gradient step | **~10.4 s** | **~1.3 s** |
| MPNN candidates validated | 33 | 14 |

~8x per gradient step. A 40-trajectory Protenix campaign is roughly 16 h against AF2's 2 h.
(Peak GPU memory was not instrumented during these two campaigns; a standalone 115+60 Protenix
trajectory earlier in the same session held ~5.8 GiB.)

### Yield — solid, but n=4

**2 of 4 trajectories produced an accepted design in both arms.** End-to-end yield per
trajectory is indistinguishable at this sample size.

Where the two arms differ is *where the budget went*:

| | traj 1 | traj 2 | traj 3 | traj 4 | candidates | designs |
|---|---|---|---|---|---:|---:|
| Protenix | 0/10 | **3/3** (cap) | 1/10 | 0/10 | 33 | 2 |
| AF2 | **3/4** (cap) | died at `screen` | died at `anneal` | **3/10** (cap) | 14 | 2 |

AF2's stage gates killed two trajectories *before* MPNN. Protenix's passed all four, so it
spent ~20 MPNN draws and ~20 AF2 validations on two trajectories that yielded nothing. That is
the clearest actionable difference in this run.

> **Do not quote "12% vs 43% candidate pass rate" from this data.** An earlier write-up did.
> It is biased two ways: `enough_passing_sequences=3` makes this inverse-binomial sampling,
> which biases the naive rate upward, and both AF2 trajectories hit that cap against one of
> Protenix's (unbiased `(r-1)/(n-1)` gives AF2 0.67 and 0.22, not 0.75 and 0.30); and the
> holdout is asymmetric (below). The defensible statement is the trajectory-level 2/4 vs 2/4.

### Calibration — solid, and the main finding

Protenix rates its own trajectories far higher than AF2 rates its own, then its candidates
validate worse:

| stage | metric | Protenix | AF2 |
|---|---|---:|---:|
| `1_Trajectories` (design model judging itself) | pLDDT | **0.950** | 0.890 |
| | i_pTM | **0.930** | 0.830 |
| | i_pDAE | **0.815** | 0.390 |
| `2_Refolded` (AF2 judging MPNN candidates) | i_pTM | 0.210 | 0.585 |
| | i_pAE | 0.730 | 0.380 |
| | Interface_Residues | 8.0 | 15.5 |
| `3_Ranked` (survivors) | i_pTM | 0.805 | 0.825 |
| | Binder_RMSD | 0.25 | 0.38 |

Medians. Survivors from the two arms are fully overlapping, so the filters work.

**Consequence for configs:** `min_plddt_refine`, `min_plddt_mutate` and `min_iptm_final` are
denominated in *the design model's own confidence*, and Protenix's is not calibrated like
AF2's. The shared `0.65` is therefore a materially looser gate for Protenix. These thresholds
want per-backend values; inheriting AF2's is what let the two dead trajectories through.

### Topology — suggestive only, n=2 effective

Re-scored off coordinates for both arms with the SSE fix (see below):

| | Protenix (n=33) | AF2 (n=14) |
|---|---|---|
| Binder_Helix_Fraction | 0.25 `[0.00-0.88]` | **0.80** `[0.73-0.83]` |
| Binder_BetaSheet_Fraction | **0.23** `[0.00-0.63]` | **0.00** `[0.00-0.00]` |
| Interface_Helix_Fraction | 0.00 | 0.88 |

AF2 produced all-alpha bundles and nothing else - zero beta residues in all 14 candidates, the
familiar BindCraft helical bias. Protenix spans mixed alpha/beta, up to 63% sheet.

**This is the weakest-evidenced claim here and the most interesting.** AF2's 14 candidates come
from only 2 surviving trajectories, so that is 2 independent topology samples. If it holds, it
is the strongest argument for the Protenix backend - stronger than any confidence metric, since
the yield is a wash and the cost is 8x. It is what the next GPU-day should test.

### Init-guess diagnostic — solid mechanism, soft statistics

Not part of the pipeline; run afterwards on finished designs. The pipeline asks "from sequence
alone, does AF2 rebuild this complex?". Init-guess asks "shown this complex, does AF2 believe
it?". It discriminates plausible-but-hard-to-fold from simply bad.

Ran at `--recycles 0` over all 47 candidates (medians):

| arm / subset | n | i_pTM blind | i_pTM guess | i_pAE blind | i_pAE guess |
|---|---:|---:|---:|---:|---:|
| protenix / passed | 4 | 0.595 | 0.739 | 0.327 | 0.215 |
| protenix / rejected | 29 | 0.081 | **0.121** | 0.888 | 0.807 |
| af2 / passed | 6 | 0.683 | 0.770 | 0.268 | 0.195 |
| af2 / rejected | 8 | 0.315 | **0.642** | 0.594 | 0.280 |

AF2's rejects jump when shown the answer (0.315 -> 0.642); Protenix's barely move
(0.081 -> 0.121). So **"AF2 simply cannot refold Protenix's unusual alpha/beta topologies" does
not explain the gap** - handed the coordinates, AF2 still does not believe those interfaces.
That was the most attractive competing explanation and it fails.

Caveats: every AUC came out 1.000, which is small-n saturation (4 vs 29, 6 vs 8) and carries no
information. `--recycles 0` makes absolute values lower than the campaign's, so compare within
the table only. And this is still AF2 judging, so it narrows the fairness problem below rather
than removing it.

## Fairness — read before quoting any cross-arm number

Validation is AF2 for **both** arms, and that is not symmetric:

- **AF2 arm:** designed by `model_{1..5}_multimer_v3`, judged by `model_1_ptm` + `model_2_ptm`.
  Different weights, same architecture lineage and same training data. The validator is a
  *sibling of the designer*, so their errors correlate and AF2's designs are likelier to be
  believed.
- **Protenix arm:** designed by Protenix, judged by AF2. An independent architecture, with a
  different encoding of what a complex is. A strictly harder exam.

This biases every cross-arm validation number in AF2's favour by an unmeasured amount.
Settling it needs a third predictor validating both arms. Until then, treat cross-arm
*validation* comparisons as upper bounds on AF2's advantage, and prefer the within-arm
calibration result, which does not depend on the holdout being symmetric.

## Two bugs found, with their status

**1. `filters.py` secondary structure was constant on biotite 2.0 — fixed, uncommitted.**

`pyproject.toml:9` declares `"biotite"` **unpinned**; `uv.lock` (created in `0f3eee1`,
2026-11-25) resolved it to 2.0.0, published 2026-10-18. biotite 2.0 changed `annotate_sse` from
returning `'a'`/`'b'`/`'c'` characters to `PSeaElement` integers, so every comparison in
`binder_secondary_structure`'s consumers silently went False:

```
Binder_Helix_Fraction = 0.0   Binder_BetaSheet_Fraction = 0.0
Binder_Loop_Fraction  = 1.0   SS_pLDDT = 0.0
```

for every design in both campaigns here - which is what the committed `summary.csv` files in
`data/` still show. Eight metrics are affected (`Binder_*`, `Interface_*`, `SS_pLDDT`,
`Exposed_Loop_Fraction`); all route through the one helper, so the fix is one line
(`PSeaElement.to_symbols`). It breaks filters in both directions: `max_helix_fraction_final`
became permanently permissive, `min_ss_plddt_final` would reject everything, and
`settings/property/mixed_topology.json`'s `Binder_BetaSheet_Fraction` threshold was inert.

Predates all Protenix work and is unrelated to it. **`annotate_sse` was the last biotite-1.x
assumption left in `bindcraft/*.py`** (grepped `annotate_sse`, `_bonds`, `BondList`).
Recommend pinning `biotite==2.0.*` so the next float does not do this again silently.

The vendored Protenix fork is the mirror-image problem: it pins `biotite==1.4.0`
(`requirements.txt:16`) and was ported forward in its own repo, commit `790e1b7`.

**2. `large_complex_initialization` cannot affect i_pTM / i_pAE / pTM — unfixed, by design?**

It sets `initial_atom_pos`, which `folding.py:421` uses for the structure module's starting
backbone frames. The structure module is **downstream** of the PAE head, whose outputs are
computed from the pair representation - so the flag provably cannot move any PAE-derived
metric. Measured bit-identical across all 47 designs.

The route `af2_initial_guess` actually uses is `prev['prev_pos']`: `modules.py:1446` turns it
into a pseudo-beta distogram added to `pair_activations`, upstream of every head. `af2.py:192`
initialises `prev_pos` to **zeros** and `af2.py:199` only ever refills it from a previous
recycle's own output, so bindcraft never seeds it. One design, `n_recycle=0`:

| | i_pTM | pTM | mean pLDDT |
|---|---:|---:|---:|
| blind | 0.673377 | 0.804960 | 0.910 |
| `initial_atom_pos` (the flag) | **0.673377** | **0.804960** | 0.922 |
| `prev_pos` seeded | **0.748177** | **0.834519** | 0.922 |
| both | 0.748177 | 0.834519 | 0.933 |

The flag does change what it can reach - coordinates and pLDDT. Whether this is a bug or the
intended meaning of the name is a judgement call for whoever owns `af2.py`; it is recorded here
because anyone using the flag to sharpen *interface* confidence will get nothing.
`scripts/initguess.py` seeds both, via a monkeypatch in the script. **`af2.py` was not
changed.**

## Verified along the way

- **`_set_dropout` arms the trunk, on real weights.** 219 of 235 `dropout_add_rowwise` calls
  get `training=True` on the design path, p_drop 0.15 **and** 0.25, every one with a nonzero
  perturbation (median 1.7%, max 20%). Same-seed on vs off: i_pTM 0.389 vs 0.412, binder CA RMS
  16.0 A apart - the same magnitude as reseeding. So this run was genuinely regularised.
  (`scripts/dropout_check.py`)
  - Note the double gate: `protenix.py:886` sets `inplace_safe = not (self.training or
    torch.is_grad_enabled())` and `pairformer.py:138`'s `if inplace_safe:` branch has no dropout
    call. Dropout is full-strength on the design path (grad on) and reduced to the MSA module's
    0.15 on the no-grad `predict` path. That makes `predict()` mildly stochastic when
    `dropout=True`, unlike af2's validator, which is built with `dropout=False`.
- **The target template is doing the work.** Negative control with hPDL1 + a random 60-mer,
  `n_cycle=1` (`scripts/scramble_template.py`):

  | template fed | target pLDDT | CA RMSD | binder pLDDT | ipTM |
  |---|---:|---:|---:|---:|
  | real crystal coords | **0.718** | **0.98 A** | 0.905 | 0.414 |
  | residue-order shuffled | 0.407 | 12.94 A | 0.458 | 0.092 |
  | +5 A gaussian jitter | 0.401 | 11.06 A | 0.350 | 0.098 |
  | none | 0.417 | 10.76 A | 0.456 | 0.103 |

  A shuffled template - every pairwise distance a real hPDL1 distance but between the wrong
  pair, so self-consistent nonsense rather than noise - scores *indistinguishably from no
  template*. The features are read and they carry structure.
- **Which template number to quote.** The often-cited "pLDDT 0.448 -> 0.964, CA RMSD
  13.10 -> 0.19 A" is the **target-only** state. The campaign predicts the **complex**, where
  the same comparison is **0.410 -> 0.695** and **10.64 -> 0.95 A**. Still decisive; the pLDDT
  is 0.70, not 0.96. Quote the complex figure when describing what the campaign does.

## Known untested

- `distogram_cce` with a real template mask. Nothing in these runs exercised it.
- Protenix as the *validator*. It is only ever the designer here.
- Anything beyond hPDL1, binder length 60, and `campaign_seed: 0`.

## Layout

```
configs/      the two campaign configs, exactly as run
data/{protenix,af2}/
              summary.csv, trajectories.csv, refolded.csv, ranked.csv,
              campaign_metadata.json (resolved models, seeds, checkpoint hashes),
              campaign.log (full stdout)
data/initguess.json      blind vs init-guess, all 47 candidates, both arms
data/sse_rescore.json    per-design secondary structure, both arms, with the fix applied
scripts/      see below
```

Structures (`1_Trajectories/`, `2_Refolded/`, `3_Ranked/`, 98 files, 9.3 MB of mmCIF) are **not** kept
here. Regenerate with the configs, or copy from a campaign folder.

### Scripts

All resolve the repo root from `__file__`, so they run from any directory. The two that import
Protenix default `LAYERNORM_TYPE=torch` themselves, because the fused layer-norm extension does
not compile against torch 2.15 (it passes `-std=c++17` where torch 2.15 headers need C++20).
AF2 parameters are read from `$BINDCRAFT_AF_PARAMS`, default `/root/.cache/bindcraft/alphafold`.

| script | what it does |
|---|---|
| `compare.py <folder>...` | stage-by-stage medians across campaign folders. CPU. |
| `sse_rescore.py <folder>... [--out]` | re-score refolded complexes off coordinates; recovers real secondary structure. CPU. |
| `initguess.py <structure>... [--recycles] [--models] [--out]` | AF2 blind vs initial guess, seeding both `initial_atom_pos` and `prev_pos`. GPU. |
| `probe_prevpos.py <structure>` | the four-way table above: which seeding route moves which metric. GPU. |
| `dropout_check.py` | instruments `dropout_add_rowwise` on the real checkpoint. GPU. |
| `scramble_template.py` | the template negative control. GPU. |
