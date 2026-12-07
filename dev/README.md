# Rebuilding the GPU box

Everything outside this git repo lives on the instance's ephemeral disk, so a scrapped
instance loses the venv, the AlphaFold parameters and any scratch output. Rebuilding:

```bash
git clone git@github.com:kilianmandon/BindCraft2.git && cd BindCraft2
bash install.sh cuda13        # venv + deps + the one-time 5.3 GB parameter download
.venv/bin/python -m bindcraft.selfcheck cuda13   # should exit 0

# the PyTorch AlphaFold reference implementation, a plain clone, no local edits
git clone git@github.com:aqlaboratory/openfold.git bindcraft/openfold
git -C bindcraft/openfold checkout be2ec18

# openfold imports itself absolutely (`from openfold...`), in 48 of its files, so the clone's
# root has to be a path entry: the package it offers is bindcraft/openfold/openfold.
echo "$PWD/bindcraft/openfold" > .venv/lib/python3.12/site-packages/openfold-clone.pth
.venv/bin/python -c "import openfold.config; print(openfold.__file__)"

# openfold's own dependencies that bindcraft does not carry
.venv/bin/python -m pip install dm-tree biopython modelcif

# the extension openfold imports unconditionally, built as the stub upstream uses off-GPU
.venv/bin/python dev/build_openfold_stub.py
.venv/bin/python -c "from openfold.model.model import AlphaFold; print(AlphaFold.__module__)"

# Protenix, for the AF3-style predictor (bindcraft/af3_protenix.py). Unlike openfold this is
# not a pinned upstream checkout: it is a work-in-progress fork with local changes, so clone
# whichever fork and branch you are working from. No commit is fixed here yet.
git clone <your-protenix-fork> bindcraft/Protenix

# same reason as openfold: every file imports `from protenix...`, so the clone's root, not the
# repo root, is the path entry; the package it offers is bindcraft/Protenix/protenix.
echo "$PWD/bindcraft/Protenix" > .venv/lib/python3.12/site-packages/protenix-clone.pth
.venv/bin/python -c "import protenix; print(protenix.__file__)"

# Protenix's own dependencies that bindcraft does not carry (unpinned, see below)
.venv/bin/python -m pip install rdkit optree click fair-esm scikit-learn

# torch's LayerNorm instead of Protenix's JIT-compiled fused kernel (see below); export it in
# every shell or job that imports protenix.model
export LAYERNORM_TYPE=torch
.venv/bin/python -c "import protenix.model.protenix, runner.batch_inference; print('ok')"
```

Protenix's dependencies are deliberately not installed from its `requirements.txt`, and the
clone is not `pip install`ed: its `setup.py` takes `install_requires` from that file, which pins
exact versions (`torch==2.7.1`, `pandas==2.3.1`, ...) that conflict with bindcraft's own
(`torch>=2.15`, `pandas>=3.1.1`) and would downgrade the venv. The list above is what the
imports reported missing, installed unpinned.

`LAYERNORM_TYPE=torch` is Protenix's own switch (`protenix/model/triangular/layers.py`). With the
default, `fast_layernorm`, importing the model JIT-compiles `fast_layer_norm_cuda_v2`. That build
**does** work here once `protenix/model/layer_norm/torch_ext_compile.py` passes `-std=c++20` and
`-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK` - the same two flags openfold's own kernel build already
uses. `bindcraft/Protenix/` is gitignored, so the change travels as
`dev/patches/protenix-fused-layernorm-cpp20.patch`.

It is not worth applying for speed: measured on one RTX 4090, the fused kernel changes a protenix
design step by less than noise (full model 3.84 s vs 3.92 s, trunk-only 1.15 s vs 1.05 s), even
though layer norm is 15% of the step at binder length 60.

**All three kernel results are sm_89-specific and should be re-measured on any other
architecture.** On this card a trunk-only step at binder length 60 is launch- and
bandwidth-bound, not GEMM-bound - only ~27% of GPU time is `mm`/`bmm`, a quarter goes to
`aten::copy_` and device-to-device memcpy, and profiled CPU time exceeds CUDA time. That is why
the cuequivariance triangle kernels buy nothing at that size (and +27%/+38% at binder length
150/300, where the pair representation is large enough to matter), while regional
`torch.compile` of the pairformer blocks - which cuts kernel count rather than GEMM cost - buys
+15% at binder 60 and +25% at binder 300. A card with a different FLOP-to-bandwidth ratio or a
newer cuequivariance target (A100, H100, Blackwell) can move that balance either way, and the
ranking of the two interventions could invert. Do not carry these numbers across hardware.

biotite is the one shared dependency where the versions really differ: Protenix was written
against 1.4 and bindcraft's lockfile has 2.0, and the fork carries two changes for it.

The visible one is the `AffineTransformation` -> `RigidTransformation` rename, named once as a
return annotation in `protenix/data/utils.py`; the call it annotates, `struc.superimpose`, works
unchanged under 2.0.

The larger one is `BondList`. Protenix reads and assigns its internal `_bonds` table in 31
places, and 2.0 made the extension type's state private: readable only through `as_array()`,
assignable not at all. Without the port the data pipeline raises `AttributeError` in
`json_parser.py` on the first polymer it builds, before any featurisation happens.
`protenix/data/biotite_compat.py` in the fork is the whole fix — `bond_array` for reads,
`with_bond_array` for writes — so run a fork that has it (`790e1b7` or later on
`backprop-experiments`).

On first use Protenix downloads its checkpoint and CCD cache under `$PROTENIX_ROOT_DIR`, which
defaults to `~`, so they live on the ephemeral disk like the AlphaFold parameters.

A `.pth` file is one line holding a directory, read by `site` at startup, so this puts
`openfold` on the path for the venv's interpreter and for every subprocess it spawns —
which matters, because the design workers are subprocesses. Use an absolute path: a
relative one is resolved against site-packages, not against the repo. `pip install -e
bindcraft/openfold` would be the tidier route and does not work here, because openfold's
`setup.py` builds CUDA extensions (see below).

`[tool.pyright]` in `pyproject.toml` carries the same paths for the type checker, which
cannot see a `.pth`.

The path alone gets `openfold.config` importing but not `openfold.model.model`, which holds
the `AlphaFold` class: `openfold/utils/kernel/attention_core.py` does a bare
`importlib.import_module("attn_core_inplace_cuda")` at module scope, and `primitives.py`
pulls it in. (`openfold.config` escapes it only because `openfold/model/__init__.py` is
empty, so importing that subpackage never reaches `model.py`.)

**The CUDA kernel cannot be built here and does not need to be.** torch refuses an extension
whose toolkit differs in CUDA major version from the one it was built with, and this box has
nvcc 12.8 against torch's cu132. openfold's own `setup.py` already has the answer: off-GPU it
builds the same module from `softmax_cuda_stub.cpp`, whose two functions raise "not
implemented on CPU". `dev/build_openfold_stub.py` builds exactly that branch, from openfold's
sources, and drops the .so in the clone root. The stub is reached only through
`AttentionCoreFunction`, which `primitives.py` uses only when
`use_memory_efficient_kernel=True` — off by default — so a design runs on the ordinary
attention implementation and anything that does ask for the kernel gets a clear error instead
of a wrong number.

That script exists rather than `CUDA_HOME= python setup.py build_ext` because openfold picks
its branch on `torch.utils.cpp_extension.CUDA_HOME`, which falls back to `/usr/local/cuda`
whenever that directory exists, whatever the environment says. Nor is `pip install
bindcraft/openfold` wanted: it would copy the package into site-packages, where it would
shadow the clone the `.pth` points at.

Verified after both steps: `AlphaFold(model_config('model_1_multimer_v3'))` builds in ~11 s
and `import_jax_weights_` loads `params_model_1_multimer_v3.npz` into it in 0.3 s, giving
93.2 M parameters — the same count the npz holds.

`install.sh` reads the accelerator off the driver, so the explicit `cuda13` is only needed
if `nvidia-smi` is unavailable or reports something else. `--no-weights` skips the download.

Verified working on this configuration:

| | |
|---|---|
| card | RTX 4090, 24 GB (driver CUDA UMD 13.3) |
| python | 3.12.3 |
| jax | 0.11.2 + `jax[cuda13]` |
| torch | 2.15.0+cu132 |
| array-api-compat / -extra | 1.16.0 / 0.11.5 |

jax and torch were confirmed to coexist on the card in one process.

`dev/PORT-NOTES.md` records the state of the array-API port: what has been verified, the
two traps worth knowing about before measuring anything, and what is left to do.

`dev/parity/` holds the differential harness used to check the array-API port; read its
README before trusting any numerical comparison, because XLA autotuning has to be turned
off for one.

`dev/protenix-comparison/` holds the 4-trajectory Protenix-vs-AF2 head-to-head on hPDL1: both
campaign configs exactly as run, the per-campaign CSVs and logs, the analysis scripts, and a
README that marks how much each claim is worth. Read its "Fairness" section before quoting any
cross-arm number — validation is AF2 for both arms, which is not symmetric.
