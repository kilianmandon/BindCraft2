"""Score every sequence in a manifest with one predictor, and append the rows as it goes.

One worker is one cell of the scoring matrix: a scorer, a mode and a target. Keeping it to one
cell per process is what makes the matrix affordable - AF3 pays 148-190 s of XLA compile per
process per token bucket, so a process per sequence would cost more in compile than in
prediction - and it is also what makes it resumable, because the output is a JSONL ledger keyed
by (design_id, scorer, mode) that the next run reads back and skips.

    python dev/cluster/score_worker.py --manifest manifest.jsonl --settings settings/target/hPDL1.json \
        --target hPDL1 --scorer jax_af2_monomer --mode complex --out rows/jax_monomer.jsonl

Scorers:
  jax_af2_monomer    model_1_ptm, model_2_ptm  -- the pipeline's own default gate for a de novo
                     binder (resolve_validation_model returns 'monomer' with no scaffold and
                     copies=1), two monomer models reading the complex as one fused chain
  jax_af2_multimer   model_{1..5}_multimer_v3, the real multimer stack
  of2                the torch AlphaFold port; section 1 of the 2026-12-08 findings shows it
                     computes the same function as jax_af2, so it is here to re-check that on
                     new data, not as an independent yardstick
  protenix           AF3-class, at whatever cycles/steps/samples are asked for

Modes:
  complex       fold binder+target, report the interface metrics
  binder_alone  fold the binder on its own, for Unbound_Binder_pLDDT
  both          complex then binder_alone, prefixing the second with 'unbound.'

AF3 is not here: it needs its own venv with CUDA 12 libraries ahead of the system CUDA, so it
runs out of process through dev/cluster/af3_inputs.py and af3_collect.py, which emit the same
row schema.
"""
import argparse
import json
import os
import sys
import time

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPOSITORY_ROOT)

import jax
import jax.numpy as jnp

from bindcraft.filters import REGISTERED_FILTER_METRICS
from bindcraft.loss import resolve_binder_role
from bindcraft.protein import AMINO_ACID_INDEX, AMINO_ACIDS, BINDER_ALONE
from bindcraft.protein_preparation import initialize_design_trajectory
from bindcraft.settings import build_design_settings, read_settings
from bindcraft.trajectory import binder_alone_state

#the registry's own spellings. 'pLDDT' and 'Binder_pLDDT' are NOT registered names, and asking
#for them only trips the except below and drops the column in silence, which is what the
#previous session's initguess.py did. Unbound_Binder_pLDDT is plddt_metric bound to a chain, so
#against the complex state it reads the binder's pLDDT inside the complex and against
#binder_alone it is the actual filter.
REPORTED = ('pTM', 'i_pTM', 'i_pAE', 'i_pDAE', 'Unbound_Binder_pLDDT', 'Target_pLDDT',
            'Interface_Residues', 'Backbone_Clashes', 'All_Atom_Clashes', 'Interface_BuriedArea',
            'Hotspot_Contact_Fraction', 'Binder_Helix_Fraction', 'Binder_BetaSheet_Fraction')
COMPLEX_COLUMN = {'Unbound_Binder_pLDDT': 'Binder_pLDDT_in_complex'}

JAX_MONOMER_MODELS = ('model_1_ptm', 'model_2_ptm')
JAX_MULTIMER_MODELS = tuple(f'model_{index}_multimer_v3' for index in range(1, 6))


def metrics_for(protein_states, predictions, state_name, binder_chain) -> dict[str, float]:
    measured = {}
    for name in REPORTED:
        metric = REGISTERED_FILTER_METRICS.get(name)
        if metric is None:
            continue
        try:
            value = metric(protein_states, predictions, prediction_state=state_name,
                           **resolve_binder_role(metric, {}, binder_chain))
        except (KeyError, IndexError, ValueError):
            continue
        if value is not None:
            measured[name] = float(value)
    return measured


def one_hot_sequence(sequence: str, width: int):
    """A sequence string to the model's one-hot, through bindcraft's own alphabet.

    bindcraft orders amino acids 'ARNDCQEGHILKMFPSTWYV' (protein.py:26), not alphabetically. The
    previous session's round_probe.py wrote 'ACDEFGHIKLMNPQRSTVWY' inline and recorded garbled
    sequence strings for a whole campaign; going through AMINO_ACID_INDEX is the fix.
    """
    unknown = sorted(set(sequence) - set(AMINO_ACIDS))
    if unknown:
        raise ValueError(f'sequence has non-standard residue(s) {"".join(unknown)}')
    return jax.nn.one_hot(jnp.asarray([AMINO_ACID_INDEX[residue] for residue in sequence]), width, dtype=jnp.float32)


def substituted(protein_states, binder_chain: str, sequence: str):
    return {name: {chain: protein.replace(sequence=one_hot_sequence(sequence, protein.sequence.shape[-1]))
                   if chain == binder_chain else protein
                   for chain, protein in protein_complex.items()}
            for name, protein_complex in protein_states.items()}


def pooled(per_model: list[dict]) -> tuple[dict, dict]:
    """Mean across models, and the spread, which is a gating signal in its own right.

    AF2's five-model disagreement is a known filter; Protenix has no model ensemble but does have
    N_sample, so the same two columns are produced for both and the spread is comparable.
    """
    keys = sorted(set().union(*(entry.keys() for entry in per_model))) if per_model else []
    mean, spread = {}, {}
    for key in keys:
        values = [entry[key] for entry in per_model if key in entry]
        mean[key] = sum(values) / len(values)
        spread[key] = (max(values) - min(values)) if len(values) > 1 else 0.0
    return mean, spread


def build_predictor(arguments, settings):
    if arguments.scorer in ('jax_af2_monomer', 'jax_af2_multimer'):
        from bindcraft.af2 import AlphaFoldDesignModel
        models = tuple(arguments.models.split(',')) if arguments.models else (
            JAX_MONOMER_MODELS if arguments.scorer == 'jax_af2_monomer' else JAX_MULTIMER_MODELS)
        parameters = os.environ.get('BINDCRAFT_AF_PARAMS', os.path.expanduser('~/.cache/bindcraft/alphafold'))
        return AlphaFoldDesignModel(presets=models, data_dir=parameters, max_cache_size=8,
                                    num_recycle=arguments.recycles, models=models, dropout=False), models
    if arguments.scorer == 'of2':
        from bindcraft.af2_pytorch import OpenFoldDesignModel
        models = tuple(arguments.models.split(',')) if arguments.models else JAX_MULTIMER_MODELS[:1]
        parameters = os.environ.get('BINDCRAFT_AF_PARAMS', os.path.expanduser('~/.cache/bindcraft/alphafold'))
        return OpenFoldDesignModel(models=models, data_dir=parameters, num_recycle=arguments.recycles,
                                   amino_acid_bias=None, dropout=False), models
    if arguments.scorer == 'protenix':
        from bindcraft.af3_protenix import ProtenixDesignModel
        models = ('protenix_base_default_v1.0.0',)
        return ProtenixDesignModel(models=models, data_dir=None, num_recycle=arguments.protenix_cycles,
                                   amino_acid_bias=None, dropout=False,
                                   diffusion_steps=arguments.protenix_steps), models
    raise SystemExit(f'unknown scorer {arguments.scorer!r}')


def settings_label(arguments) -> str:
    if arguments.scorer == 'protenix':
        return f'n_cycle={arguments.protenix_cycles},n_step={arguments.protenix_steps},n_sample={arguments.protenix_samples}'
    return f'recycles={arguments.recycles}'


def read_done(path: str) -> set[tuple[str, str, str]]:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as ledger:
        for line in ledger:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                #a worker killed mid-write leaves one truncated line; everything before it stands
                continue
            done.add((row['design_id'], row['scorer'], row['mode']))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--settings', required=True, help='a bindcraft settings file naming the target')
    parser.add_argument('--target', required=True, help='manifest rows with this target are scored')
    parser.add_argument('--scorer', required=True,
                        choices=('jax_af2_monomer', 'jax_af2_multimer', 'of2', 'protenix'))
    parser.add_argument('--mode', default='complex', choices=('complex', 'binder_alone', 'both'))
    parser.add_argument('--models', default='', help='override the scorer\'s model list')
    parser.add_argument('--recycles', type=int, default=3)
    parser.add_argument('--protenix-cycles', type=int, default=1)
    parser.add_argument('--protenix-steps', type=int, default=24)
    parser.add_argument('--protenix-samples', type=int, default=1)
    parser.add_argument('--shard', default='0/1', help='i/n, to split one cell over an array job')
    parser.add_argument('--limit', type=int, default=0, help='stop after this many rows, for smoke tests')
    parser.add_argument('--out', required=True)
    arguments = parser.parse_args()

    index, _, count = arguments.shard.partition('/')
    index, count = int(index), int(count or 1)

    with open(arguments.manifest) as manifest:
        rows = [json.loads(line) for line in manifest if line.strip()]
    rows = [row for row in rows if row['target'] == arguments.target]
    rows = [row for position, row in enumerate(rows) if position % count == index]
    if not rows:
        raise SystemExit(f'no manifest rows for target {arguments.target!r} in shard {arguments.shard}')

    os.makedirs(os.path.dirname(os.path.abspath(arguments.out)), exist_ok=True)
    done = read_done(arguments.out)
    modes = ('complex', 'binder_alone') if arguments.mode == 'both' else (arguments.mode,)
    pending = [row for row in rows if any((row['design_id'], arguments.scorer, mode) not in done for mode in modes)]
    print(f'{arguments.scorer}/{arguments.mode} {arguments.target} shard {arguments.shard}: '
          f'{len(pending)} of {len(rows)} row(s) to do, {len(done)} already in {arguments.out}', flush=True)
    if arguments.limit:
        pending = pending[:arguments.limit]

    settings = read_settings(arguments.settings)
    design_settings = build_design_settings(settings)
    state_name = design_settings.prepared_states[0].name
    binder_chain = design_settings.designed_binder_chain
    target_chain = settings.get('target_chain', 'target')
    predictor, models = build_predictor(arguments, settings)

    #one skeleton per binder length: target preparation is deterministic for a fixed settings
    #file, so only the binder differs between rows, and rebuilding it per row would re-prepare
    #the target thousands of times
    skeletons: dict[int, object] = {}
    written = 0
    with open(arguments.out, 'a') as ledger:
        for row in pending:
            sequence = row['sequence']
            if len(sequence) not in skeletons:
                sized = build_design_settings({**settings, 'binder_lengths': [len(sequence), len(sequence)]})
                skeletons[len(sequence)], _, _ = initialize_design_trajectory(sized, jax.random.PRNGKey(0))
            states = substituted(skeletons[len(sequence)], binder_chain, sequence)

            for mode in modes:
                if (row['design_id'], arguments.scorer, mode) in done:
                    continue
                started = time.time()
                scored_states = states if mode == 'complex' else binder_alone_state(states, state_name, target_chain)
                scored_name = state_name if mode == 'complex' else BINDER_ALONE
                try:
                    per_model = [predictor.predict(scored_states, model=model) for model in models]
                except Exception as failure:                      # noqa: BLE001 - one bad row must not end the shard
                    ledger.write(json.dumps({'design_id': row['design_id'], 'scorer': arguments.scorer,
                                             'mode': mode, 'target': arguments.target, 'error': repr(failure)}) + '\n')
                    ledger.flush()
                    print(f'  {row["design_id"]} {mode}: FAILED {failure!r}', flush=True)
                    continue
                measured = [metrics_for(scored_states, prediction, scored_name, binder_chain) for prediction in per_model]
                mean, spread = pooled(measured)
                if mode == 'complex':
                    mean = {COMPLEX_COLUMN.get(key, key): value for key, value in mean.items()}
                    spread = {COMPLEX_COLUMN.get(key, key): value for key, value in spread.items()}
                ledger.write(json.dumps({'design_id': row['design_id'], 'run': row.get('run'),
                                         'trajectory': row.get('trajectory'), 'source': row['source'],
                                         'parent': row.get('parent'), 'target': arguments.target,
                                         'sequence': sequence, 'scorer': arguments.scorer, 'mode': mode,
                                         'models': list(models), 'settings': settings_label(arguments),
                                         'metrics': mean, 'spread': spread,
                                         'seconds': round(time.time() - started, 3)}, sort_keys=True) + '\n')
                ledger.flush()
                written += 1
                print(f'  {row["design_id"]} {mode} i_pTM={mean.get("i_pTM", float("nan")):.4f} '
                      f'({time.time() - started:.1f}s)', flush=True)
    print(f'wrote {written} row(s) to {arguments.out}')


if __name__ == '__main__':
    main()
