"""Does _set_dropout actually perturb the trunk, with the real checkpoint on GPU?

Two independent measurements:

 1. Instrumented: wrap pairformer's dropout_add_rowwise and record, per call, the `training`
    flag it was handed, p_drop, and the size of the perturbation the mask actually caused -
    ||out - (residual + x)|| / ||residual + x||.  Zero means the mask changed nothing.

 2. Black box: every forward's randomness (dropout masks AND diffusion noise) is seeded from
    self.generator by _forked_rng, so reseeding it makes a forward reproducible.  Run the same
    seed twice, once with dropout armed and once disarmed. If dropout is live the two differ;
    if _set_dropout is a no-op they are bit-identical.
"""
import contextlib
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

import jax, torch, numpy as np
from bindcraft.protein import Protein
from bindcraft.af3_protenix import ProtenixDesignModel
import protenix.model.modules.pairformer as pf

key = jax.random.PRNGKey(0)
target = Protein.from_structure(os.path.join(REPO_ROOT, 'settings/target/structures/hPDL1.pdb'), chains='A')['A']
binder = Protein.empty(60, key)
states = {'complex': {'target_complex': target, 'binder': binder}}
print(f'target {len(target)} residues, binder {len(binder)} residues', flush=True)

model = ProtenixDesignModel(models=['protenix_base_default_v1.0.0'], data_dir=None, num_recycle=1,
                            amino_acid_bias=None, device='cuda', key=key, dropout=True)
print(f'model built, attention backend {model.attention_backend}', flush=True)
runner = model._protenix_runner('protenix_base_default_v1.0.0')

records = []
real = pf.dropout_add_rowwise
def spy(residual, x, p_drop, training):
    out = real(residual, x, p_drop, training)
    with torch.no_grad():
        plain = (residual + x).float()
        delta = (out.float() - plain).norm() / plain.norm().clamp_min(1e-12)
    records.append((bool(training), float(p_drop), float(x.float().abs().max()), float(delta)))
    return out
pf.dropout_add_rowwise = spy

def forward(seed, dropout, grad):
    armed = model._set_dropout(runner.model, dropout)
    model.generator.manual_seed(seed)
    records.clear()
    if grad:
        # the design path: sequence_gradients runs with grad enabled, and protenix.py:886 reads
        # torch.is_grad_enabled() to pick inplace_safe, which is what gates PairformerBlock's
        # dropout branch (pairformer.py:138). predict() is no_grad, so it takes the other one.
        with torch.enable_grad():
            preds, _, _ = model._forward_with_metrics(states, None, softmax_weight=1.0)
    else:
        preds = model.predict(states)
    # the grad path returns torch tensors, predict() converts to jax; np.asarray needs a detach
    def host(v):
        return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    metrics = {k: float(host(v)) for k, v in preds['complex'].metrics.items() if host(v).ndim == 0}
    ca = host(preds['complex'].protein_complex['binder'].atoms)[:, 1]
    return armed, list(records), metrics, ca

for label, dropout, grad in (('design path (grad on), dropout=True', True, True),
                             ('design path (grad on), dropout=False', False, True),
                             ('validation path (no_grad), dropout=True', True, False),
                             ('validation path (no_grad), dropout=False', False, False)):
    armed, recs, metrics, _ = forward(1, dropout, grad)
    live = [r for r in recs if r[0]]
    nonzero = [r for r in live if r[3] > 0]
    print(f'\n--- {label} ---')
    print(f'  modules armed by _set_dropout : {armed}')
    print(f'  dropout_add_rowwise calls     : {len(recs)}  (training=True in {len(live)})')
    print(f'  p_drop values seen            : {sorted({r[1] for r in recs})}')
    if recs:
        print(f'  max|x| handed to dropout      : min {min(r[2] for r in recs):.3e}  max {max(r[2] for r in recs):.3e}')
    if live:
        print(f'  relative perturbation ||out-(r+x)||/||r+x||: '
              f'{len(nonzero)}/{len(live)} calls nonzero, '
              f'median {np.median([r[3] for r in live]):.4f}, max {max(r[3] for r in live):.4f}')

print('\n--- same seed, dropout on vs off, on the DESIGN path (metrics) ---')
_, _, on1, ca_on1 = forward(1, True, True)
_, _, off1, ca_off1 = forward(1, False, True)
_, _, on2, ca_on2 = forward(2, True, True)
for k in sorted(set(on1) & set(off1)):
    print(f'  {k:24s} on(seed1) {on1[k]:9.5f}   off(seed1) {off1[k]:9.5f}   '
          f'on(seed2) {on2.get(k, float("nan")):9.5f}')
print(f'  binder CA RMS, on(seed1) vs off(seed1): {np.sqrt(((ca_on1-ca_off1)**2).sum(-1).mean()):.4f} A')
print(f'  binder CA RMS, on(seed1) vs on(seed2) : {np.sqrt(((ca_on1-ca_on2)**2).sum(-1).mean()):.4f} A')
