"""Turn a scoring manifest into AlphaFold 3 job JSONs, plus the map back to design ids.

AF3 cannot share a process with the rest of the harness: it needs its own venv with CUDA 12
libraries ahead of the system CUDA, or jaxlib reports "The cuSPARSE library was not found" and
falls back to the CPU without failing, which produces honest-looking numbers very slowly. So it
runs out of process and the bridge is two scripts - this one writes its inputs,
af3_collect.py reads its outputs back into the harness ledger schema.

    python dev/cluster/af3_inputs.py --manifest scoring/manifest.jsonl \
        --settings settings/target/hPDL1.json --target hPDL1 --out-dir scoring/af3/in

    /workspace/af3/af3run.sh run_alphafold.py --input_dir=scoring/af3/in \
        --model_dir=<weights> --output_dir=scoring/af3/out --norun_data_pipeline \
        --num_recycles=10 --num_diffusion_samples=5

    python dev/cluster/af3_collect.py --jobs scoring/af3/in/jobs.json \
        --out-dir scoring/af3/out --out scoring/rows/af3.jsonl

The target sequence and the template come from bindcraft's own prepared state rather than from
the PDB on disk, so AF3 scores the construct the design loop actually saw - the same crop, the
same chain selection, the same residue numbering.
"""
import argparse
import hashlib
import json
import os
import sys

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPOSITORY_ROOT)

import jax
import numpy as np

from bindcraft.protein import AMINO_ACIDS, ATOM_INDEX, is_binder_chain, write_structure
from bindcraft.protein_preparation import initialize_design_trajectory
from bindcraft.settings import build_design_settings, read_settings

TARGET_ENTITY, BINDER_ENTITY = 'A', 'B'
TEMPLATE_RELEASE_DATE = '1970-01-01'


def job_name(design_id: str) -> str:
    """A filesystem- and AF3-safe name, with jobs.json carrying the real identity.

    design_ids hold '/', '#' and '@' by design (run/trajectory/source, decoy suffixes), and AF3
    makes a directory per job name and lowercases it. Hashing sidesteps all of that and stays
    stable across rebuilds of the manifest.
    """
    return 'job_' + hashlib.sha256(design_id.encode()).hexdigest()[:16]


def write_template_cif(protein_complex: dict, chain: str, path: str) -> None:
    """Write the target as an mmCIF AF3's parser will take.

    bindcraft's write_structure gives the construct exactly as the design loop prepared it,
    which is the point of routing through it, but it omits _atom_site.occupancy and AF3's
    mmcif_utils.filter refuses the loop outright for it ("len(occupancy)=0"). biotite will write
    the column when the AtomArray carries the annotation, so the file is re-emitted here with
    occupancy, and a b_factor if the writer left none.
    """
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx

    write_structure({chain: protein_complex[chain]}, path)
    atoms = pdbx.get_structure(pdbx.CIFFile.read(path), model=1)
    if 'occupancy' not in atoms.get_annotation_categories():
        atoms.set_annotation('occupancy', np.ones(atoms.array_length(), dtype=np.float32))
    if 'b_factor' not in atoms.get_annotation_categories():
        atoms.set_annotation('b_factor', np.zeros(atoms.array_length(), dtype=np.float32))
    rewritten = pdbx.CIFFile()
    pdbx.set_structure(rewritten, struc.array(atoms))
    #AF3 refuses a template with no release date ("Template structure must have a release
    #date"), because --max_template_date filters on it. A designed target has no release date,
    #so it is given one far enough in the past that no cutoff can exclude it.
    rewritten.block['pdbx_audit_revision_history'] = pdbx.CIFCategory(
        {'ordinal': '1', 'revision_date': TEMPLATE_RELEASE_DATE})
    rewritten.write(path)


def target_chain_sequence(protein) -> tuple[str, list[int]]:
    """The target's one-letter sequence, and the indices of the residues the template resolves.

    AF3 pairs queryIndices with templateIndices position by position, so a target with
    unresolved residues must not claim a template for them. Resolution is read off the CA
    column of the atom mask, which is what bindcraft itself treats as a present residue.
    """
    sequence = ''.join(AMINO_ACIDS[index] for index in np.asarray(jax.device_get(protein.sequence)).argmax(-1))
    resolved = np.asarray(jax.device_get(protein.atom_mask))[:, ATOM_INDEX['CA']] > 0
    return sequence, [int(index) for index in np.flatnonzero(resolved)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--settings', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--no-template', action='store_true',
                        help='fold the target from sequence. Off by default because every other '
                             'scorer in the matrix templates it, and untemplated hPDL1 folds at '
                             'pLDDT 0.45 / 14 A RMSD (af3_protenix.py:44)')
    arguments = parser.parse_args()

    with open(arguments.manifest) as manifest:
        rows = [json.loads(line) for line in manifest if line.strip()]
    rows = [row for row in rows if row['target'] == arguments.target]
    if not rows:
        raise SystemExit(f'no manifest rows for target {arguments.target!r}')

    settings = read_settings(arguments.settings)
    design_settings = build_design_settings(settings)
    #any binder length gives the same target; the binder itself is replaced per row by its
    #sequence string, so only the target half of the skeleton is used here
    length = len(rows[0]['sequence'])
    sized = build_design_settings({**settings, 'binder_lengths': [length, length]})
    protein_states, _, _ = initialize_design_trajectory(sized, jax.random.PRNGKey(0))
    state_name = design_settings.prepared_states[0].name
    protein_complex = protein_states[state_name]
    target_chains = [chain for chain in sorted(protein_complex) if not is_binder_chain(chain)]
    if len(target_chains) != 1:
        raise SystemExit(f'{len(target_chains)} target chain(s) in state {state_name!r}; this bridge writes one')
    target_sequence, resolved = target_chain_sequence(protein_complex[target_chains[0]])

    os.makedirs(arguments.out_dir, exist_ok=True)
    template_path = os.path.abspath(os.path.join(arguments.out_dir, f'{arguments.target}_template.cif'))
    if not arguments.no_template:
        write_template_cif(protein_complex, target_chains[0], template_path)

    jobs = {}
    for row in rows:
        target_entity = {'id': TARGET_ENTITY, 'sequence': target_sequence, 'unpairedMsa': '', 'pairedMsa': '',
                         'templates': [] if arguments.no_template else
                         [{'mmcifPath': template_path, 'queryIndices': resolved, 'templateIndices': resolved}]}
        binder_entity = {'id': BINDER_ENTITY, 'sequence': row['sequence'], 'unpairedMsa': '', 'pairedMsa': '',
                         'templates': []}
        name = job_name(row['design_id'])
        job = {'name': name, 'modelSeeds': [arguments.seed], 'dialect': 'alphafold3', 'version': 2,
               'sequences': [{'protein': target_entity}, {'protein': binder_entity}]}
        with open(os.path.join(arguments.out_dir, f'{name}.json'), 'w') as job_file:
            json.dump(job, job_file, indent=1)
        jobs[name] = {key: row.get(key) for key in
                      ('design_id', 'run', 'trajectory', 'source', 'parent', 'target', 'sequence')}

    with open(os.path.join(arguments.out_dir, 'jobs.json'), 'w') as index:
        json.dump({'target': arguments.target, 'templated': not arguments.no_template,
                   'target_sequence': target_sequence, 'template': None if arguments.no_template else template_path,
                   'seed': arguments.seed, 'jobs': jobs}, index, indent=1, sort_keys=True)
    print(f'{len(jobs)} job(s) -> {arguments.out_dir}  (target {len(target_sequence)} aa, '
          f'{len(resolved)} resolved, templated={not arguments.no_template})')


if __name__ == '__main__':
    main()
