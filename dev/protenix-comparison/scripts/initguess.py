"""Re-validate finished designs with AF2, with and without the Bennett-style initial guess.

large_complex_initialization feeds `initial_atom_pos` = the design's own coordinates
(af2.py:192), so AF2 starts from the designed complex instead of folding it from sequence. That
is the discriminator the init-guess papers use; here it is applied to designs from both backends,
after the fact, so the only thing differing between the two columns is the initial guess.
"""
import argparse, json
import os
import sys
#dev/protenix-comparison/scripts/<this file> -> repo root, so the script runs from anywhere
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO_ROOT)
import jax.numpy as jnp
import bindcraft.af2 as af2
from bindcraft.af2 import AlphaFoldDesignModel, MONOMER_POOL

# bindcraft's large_complex_initialization sets initial_atom_pos, which folding.py:421 uses for
# the structure module's starting backbone frames. That is DOWNSTREAM of the PAE head, so it
# provably cannot move i_pTM / i_pAE / pTM - measured bit-identical on all 47 designs. The route
# af2_initial_guess actually uses is prev['prev_pos']: modules.py:1446 turns it into a
# pseudo-beta distogram and adds it to pair_activations, upstream of every head. Seeding both is
# what "initial guess" means here, so the experiment seeds both.
SEED_PREV_POS = [False]
_real_features = af2.alphafold_input_features
def _features_with_prev_pos(sequence, sequence_profile, atoms, atom_mask, *a, **k):
    out = _real_features(sequence, sequence_profile, atoms, atom_mask, *a, **k)
    if SEED_PREV_POS[0]:
        out = {**out, 'prev': {**out['prev'], 'prev_pos': atoms.astype(jnp.float32)}}
    return out
af2.alphafold_input_features = _features_with_prev_pos
from bindcraft.protein import Protein, ResidueFlags, has_residue_flag
from bindcraft.filters import REGISTERED_FILTER_METRICS
from bindcraft.score import design_states, SCORED_STATE
from bindcraft.loss import resolve_binder_role

def unleak_binder_template(protein_states, binder_chain):
    """Clear TEMPLATE on the binder, which reading the design back off disk put there.

    Protein.from_structure stamps every residue it reads with TEMPLATE | SEQUENCE
    (protein.py:327), and af2's target_template_features keys on TEMPLATE alone (af2.py:153,
    unlike align_prediction_to_target_template at af2.py:90, which also excludes DESIGN). In a
    campaign the binder never carries TEMPLATE, so the two agree; re-read from a .cif the binder
    would be handed its own backbone as a template and the "blind" column would not be blind.
    Only the target stays templated, which is what the campaign's own validation does.
    """
    out = {}
    for state, protein_complex in protein_states.items():
        out[state] = {}
        for chain, protein in protein_complex.items():
            if chain == binder_chain or chain.startswith(binder_chain + '_'):
                flags = protein.flags & ~jnp.asarray(ResidueFlags.TEMPLATE, dtype=protein.flags.dtype)
                protein = Protein(sequence=protein.sequence, atoms=protein.atoms,
                                  atom_mask=protein.atom_mask, flags=flags,
                                  residue_index=protein.residue_index)
            out[state][chain] = protein
    return out

REPORTED = ('pLDDT', 'Binder_pLDDT', 'pTM', 'i_pTM', 'i_pAE', 'Interface_Residues',
            'Backbone_Clashes', 'All_Atom_Clashes', 'Interface_Hydrophobicity')

def metrics_for(protein_states, predictions, binder_chain):
    out = {}
    for name in REPORTED:
        metric = REGISTERED_FILTER_METRICS.get(name)
        if metric is None:
            continue
        try:
            value = metric(protein_states, predictions, prediction_state=SCORED_STATE,
                           **resolve_binder_role(metric, {}, binder_chain))
        except (KeyError, IndexError, ValueError):
            continue
        if value is not None:
            out[name] = float(value)
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('structures', nargs='+')
    ap.add_argument('--models', default=','.join(MONOMER_POOL))
    ap.add_argument('--recycles', type=int, default=3)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    models = tuple(args.models.split(','))

    predictors = {}
    for init_guess in (False, True):
        predictors[init_guess] = AlphaFoldDesignModel(
            presets=models, data_dir=os.environ.get('BINDCRAFT_AF_PARAMS', '/root/.cache/bindcraft/alphafold'), max_cache_size=8,
            num_recycle=args.recycles, dropout=False, large_complex_initialization=init_guess)

    rows = []
    for path in args.structures:
        protein_states, _, _ = design_states(path)
        binder_chain = next(iter(protein_states[SCORED_STATE]))
        protein_states = unleak_binder_template(protein_states, binder_chain)
        row = {'design': os.path.basename(path)}
        for init_guess, predictor in predictors.items():
            SEED_PREV_POS[0] = init_guess
            per_model = [predictor.predict(protein_states, model=m) for m in models]
            # mean over the validation models, as predict_validation_ensemble does
            scored = [metrics_for(protein_states, p, binder_chain) for p in per_model]
            for prediction, entry in zip(per_model, scored):
                entry['mean_pLDDT'] = float(prediction[SCORED_STATE].metrics['plddt'].mean())
            keys = set().union(*(s.keys() for s in scored))
            tag = 'guess' if init_guess else 'blind'
            for key in sorted(keys):
                values = [s[key] for s in scored if key in s]
                row[f'{key}.{tag}'] = sum(values) / len(values)
        rows.append(row)
        print(json.dumps(row), flush=True)

    if args.out:
        with open(args.out, 'w') as handle:
            json.dump(rows, handle, indent=2)
        print(f'wrote {args.out}')

if __name__ == '__main__':
    main()
