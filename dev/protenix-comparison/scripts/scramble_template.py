"""Falsification test: is the template doing the work, or is the result there regardless?

Templating the target took hPDL1 from pLDDT 0.448 / CA RMSD 13.10 A to 0.964 / 0.19 A. That is
the number the whole Protenix arm leans on, so it needs a negative control: feed a template that
is the right SHAPE but the wrong STRUCTURE. If a scrambled template scores like the real one,
the features are being ignored and the gain came from somewhere else.

  real       the crystal coordinates
  shuffled   the same coordinates with residue order permuted - every pairwise distance is a
             real hPDL1 distance, but between the wrong pair, so the distogram is self-consistent
             nonsense rather than noise
  jittered   the crystal coordinates plus 5 A of gaussian noise per atom
  none       no template at all
"""
import os
import sys
#dev/protenix-comparison/scripts/<this file> -> repo root, so the script runs from anywhere
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO_ROOT)
#Protenix's fused layer-norm extension will not compile against torch 2.15 (it passes
#-std=c++17 where torch 2.15 headers need C++20). LAYERNORM_TYPE=torch picks the pure-torch
#path instead; set before any protenix import, and overridable if the extension ever builds.
os.environ.setdefault('LAYERNORM_TYPE', 'torch')
os.environ.setdefault('PROTENIX_ROOT_DIR', os.environ.get('PROTENIX_ROOT_DIR', '/root'))

import jax, numpy as np, torch
import bindcraft.af3_protenix as px
from bindcraft.protein import Protein, ATOM_INDEX
from bindcraft.af3_protenix import ProtenixDesignModel

key = jax.random.PRNGKey(0)
target = Protein.from_structure(os.path.join(REPO_ROOT, 'settings/target/structures/hPDL1.pdb'), chains='A')['A']
binder = Protein.empty(60, key)
rng = np.random.default_rng(0)

def ca_rmsd(predicted, reference):
    mask = np.asarray(reference.atom_mask)[:, ATOM_INDEX['CA']].astype(bool)
    a = np.asarray(predicted.atoms, dtype=np.float64)[:, ATOM_INDEX['CA']][mask]
    b = np.asarray(reference.atoms, dtype=np.float64)[:, ATOM_INDEX['CA']][mask]
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean())), int(mask.sum())

real_features = px.target_template_features
def corrupt(kind):
    def wrapped(arrays):
        arrays = dict(arrays)
        atoms = arrays['atoms']
        n = atoms.shape[0]
        if kind == 'shuffled':
            order = torch.as_tensor(rng.permutation(n), device=atoms.device)
            arrays['atoms'] = atoms[order]
            arrays['atom_mask'] = arrays['atom_mask'][order]
        elif kind == 'jittered':
            noise = torch.as_tensor(rng.normal(0.0, 5.0, tuple(atoms.shape)), dtype=atoms.dtype, device=atoms.device)
            arrays['atoms'] = atoms + noise
        return real_features(arrays)
    return wrapped

for kind in ('real', 'shuffled', 'jittered', 'none'):
    px.target_template_features = real_features if kind == 'real' else corrupt(kind)
    model = ProtenixDesignModel(models=['protenix_base_default_v1.0.0'], data_dir=None,
                                num_recycle=1, amino_acid_bias=None, device='cuda', key=key,
                                attention_backend='torch', target_template=(kind != 'none'))
    prediction = model.predict({'complex': {'target_complex': target, 'binder': binder}})['complex']
    plddt = np.asarray(prediction.metrics['plddt'])
    rmsd, scored = ca_rmsd(prediction.protein_complex['target_complex'], target)
    print(f'  {kind:9s} target pLDDT {plddt[:len(target)].mean():.3f}  CA RMSD {rmsd:6.2f} A over {scored} res  '
          f'binder pLDDT {plddt[len(target):].mean():.3f}  ipTM {float(prediction.metrics["iptm"]):.3f}', flush=True)
    del model; torch.cuda.empty_cache()
