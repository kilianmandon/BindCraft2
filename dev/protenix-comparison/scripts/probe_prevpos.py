"""Three ways to hand AF2 the design, and what each can possibly move.

  blind      nothing but sequence (+ the target's template, as the campaign does)
  frames     large_complex_initialization: initial_atom_pos seeds the structure module's
             backbone frames (folding.py:421). That sits DOWNSTREAM of the PAE head, so it can
             move coordinates and pLDDT but provably cannot move i_pTM / i_pAE / pTM.
  recycle    prev['prev_pos'] = the design's coordinates. modules.py:1446 turns prev_pos into a
             pseudo-beta distogram and adds it to pair_activations, upstream of everything, which
             is the route af2_initial_guess actually uses - and the only one that reaches i_pAE.
"""
import os
import sys
#dev/protenix-comparison/scripts/<this file> -> repo root, so the script runs from anywhere
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse

import jax.numpy as jnp
import bindcraft.af2 as af2
from bindcraft.af2 import AlphaFoldDesignModel
from bindcraft.score import design_states, SCORED_STATE
from initguess import unleak_binder_template

SEED_PREV_POS = [False]
real_features = af2.alphafold_input_features
def features_with_prev_pos(sequence, sequence_profile, atoms, atom_mask, *a, **k):
    out = real_features(sequence, sequence_profile, atoms, atom_mask, *a, **k)
    if SEED_PREV_POS[0]:
        out = {**out, 'prev': {**out['prev'], 'prev_pos': atoms.astype(jnp.float32)}}
    return out
af2.alphafold_input_features = features_with_prev_pos

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('structure', help='a design complex to probe, as written into 2_Refolded/Complexes')
path = parser.parse_args().structure
protein_states, _, _ = design_states(path)
protein_states = unleak_binder_template(protein_states, next(iter(protein_states[SCORED_STATE])))

for label, frames, prev_pos in (('blind', False, False), ('frames', True, False),
                                ('recycle', False, True), ('frames+recycle', True, True)):
    SEED_PREV_POS[0] = prev_pos
    model = AlphaFoldDesignModel(presets=('model_1_ptm',), data_dir=os.environ.get('BINDCRAFT_AF_PARAMS', '/root/.cache/bindcraft/alphafold'),
                                 max_cache_size=2, num_recycle=0, dropout=False,
                                 large_complex_initialization=frames)
    metrics = model.predict(protein_states, model='model_1_ptm')[SCORED_STATE].metrics
    print(f'  {label:16s} i_pTM {float(metrics["iptm"]):.6f}   pTM {float(metrics["ptm"]):.6f}   '
          f'mean pLDDT {float(metrics["plddt"].mean()):.6f}', flush=True)
