# Patches to the vendored Protenix fork

`bindcraft/Protenix/` is gitignored (`.gitignore:57`), so changes to it cannot be committed.
They live here instead. Apply from inside the fork:

    cd bindcraft/Protenix && patch -p1 < ../../dev/patches/<name>.patch

## `protenix-fused-layernorm-cpp20.patch`

Makes `fast_layer_norm_cuda_v2` compile against torch 2.15 / CUDA 13, by adding `-std=c++20`
and `-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK` - the two flags openfold's own kernel build in this
image already uses. Without it, importing protenix with the default `LAYERNORM_TYPE` raises, so
every run has to set `LAYERNORM_TYPE=torch`.

Applying it is optional: measured on one RTX 4090 the fused kernel is not faster (see
`dev/README.md`).
