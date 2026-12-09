#!/bin/bash
# One array task per (scorer, mode, target, shard) cell of the scoring matrix.
#
#     sbatch --array=0-23 dev/cluster/score_array.slurm manifest.jsonl rows/
#
# The cell list is built below from CELLS x SHARDS and indexed by SLURM_ARRAY_TASK_ID, so the
# array size must be len(CELLS)*SHARDS. Each task appends to its own ledger and skips what is
# already in it, so a requeued or extended array costs only what it has not done: re-running the
# same array after a partial night is safe and is the intended way to finish one.
#
# Shards exist to spread one expensive cell over several cards, NOT to parallelise cheap ones -
# every shard pays the predictor's start-up again (AF3 148-190 s of XLA compile per token
# bucket, jax AF2 ~107 s on first call at a given shape), so a cell with few hundred sequences
# wants one shard, not eight.
#SBATCH --job-name=bc2-score
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/score_%A_%a.out
set -euo pipefail

MANIFEST=${1:?usage: sbatch --array=0-N score_array.slurm MANIFEST OUTDIR}
OUTDIR=${2:?usage: sbatch --array=0-N score_array.slurm MANIFEST OUTDIR}
SHARDS=${SHARDS:-1}

cd "${BINDCRAFT_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
export LAYERNORM_TYPE=torch                       # protenix: do not JIT the fused layernorm
export PROTENIX_ROOT_DIR=${PROTENIX_ROOT_DIR:?set this to a shared path, or every node re-downloads 2 GB}
export JAX_DEFAULT_MATMUL_PRECISION=${JAX_DEFAULT_MATMUL_PRECISION:-float32}
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_autotune_level=0"   # pinned: section 1 shows it moves the numbers

# target : settings file : scorer : mode : extra arguments
CELLS=(
  "hPDL1:settings/target/hPDL1.json:jax_af2_monomer:both:"
  "hPDL1:settings/target/hPDL1.json:jax_af2_multimer:complex:"
  "hPDL1:settings/target/hPDL1.json:protenix:complex:--protenix-cycles 1 --protenix-steps 24"
  "hPDL1:settings/target/hPDL1.json:protenix:complex:--protenix-cycles 10 --protenix-steps 200"
  "hIL7RA:settings/target/hIL7RA.json:jax_af2_monomer:both:"
  "hIL7RA:settings/target/hIL7RA.json:jax_af2_multimer:complex:"
  "hIL7RA:settings/target/hIL7RA.json:protenix:complex:--protenix-cycles 1 --protenix-steps 24"
  "hIL7RA:settings/target/hIL7RA.json:protenix:complex:--protenix-cycles 10 --protenix-steps 200"
)

task=${SLURM_ARRAY_TASK_ID:-0}
cell=${CELLS[$((task / SHARDS))]}
shard=$((task % SHARDS))
IFS=: read -r target settings scorer mode extra <<< "$cell"

# the ledger name has to separate cells that differ only in --extra, or two Protenix settings
# would append to one file and the resume key would call them the same work
tag=$(printf '%s' "$extra" | tr -cd 'a-zA-Z0-9' | tail -c 24)
out="$OUTDIR/${target}.${scorer}.${mode}${tag:+.$tag}.shard${shard}.jsonl"
mkdir -p "$OUTDIR" logs

echo "bindcraft: $(hostname) task ${task} -> ${scorer}/${mode} ${target} shard ${shard}/${SHARDS} -> ${out}"
# shellcheck disable=SC2086 - $extra is a deliberate argument list
exec python dev/cluster/score_worker.py \
  --manifest "$MANIFEST" --settings "$settings" --target "$target" \
  --scorer "$scorer" --mode "$mode" --shard "${shard}/${SHARDS}" --out "$out" $extra
