"""Collect every sequence that needs an external score into one manifest.

A scoring run is a matrix: sequences x scorers. This builds the rows axis once, from the
campaign output directories, so that every scorer sees exactly the same set and the join
afterwards is by key rather than by position. The previous session's analysis was invalidated
twice by joins done the other way round - once pairing a post-stage endpoint against a
mid-trajectory probe row, once decoding sequences with the wrong alphabet - and both would have
been impossible if the sequence itself had travelled with its identifier.

Sources, in order of preference per trajectory:

  endpoint.json        written by TrajectoryRecorder.record_endpoint; the sequence the campaign
                       actually scored, stated rather than inferred
  !_Trajectories.csv   Binder_Sequence, for runs made before endpoint.json existed
  !_Refolded.csv       the MPNN candidates, one row each

Decoys are generated here too, from the real sequences, so they carry the same target and the
same identifier stem as the design they came from.

    python dev/cluster/manifest.py --run runs/p_full_drop --target hPDL1 --out manifest.jsonl
    python dev/cluster/manifest.py --run runs/* --decoys scramble,shuffle_pairing --out manifest.jsonl
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random

AMINO_ACIDS = 'ARNDCQEGHILKMFPSTWYV'
TRAJECTORY_TABLE, REFOLD_TABLE = '1_Trajectories/!_Trajectories.csv', '2_Refolded/!_Refolded.csv'


def design_id(run: str, trajectory: str, source: str) -> str:
    return f'{os.path.basename(run.rstrip("/"))}/{trajectory}/{source}'


def binder_only(sequence: str) -> str:
    """One binder chain. A multi-chain binder is written 'AAA/BBB'; the decoys only touch the first."""
    return sequence.split('/')[0].strip().upper()


def read_csv_rows(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline='') as table:
        return list(csv.DictReader(table))


def endpoint_rows(run: str, target: str) -> list[dict]:
    """One row per trajectory, preferring endpoint.json over the campaign table.

    endpoint.json names its sequences '<state>.<chain>'; a single-target campaign has one entry
    and a multitarget one has the binder repeated per state, so the first is taken and the rest
    are identical by construction (transfer_binder_sequences ties them).
    """
    rows, seen = [], set()
    for path in sorted(glob.glob(os.path.join(run, '1_Trajectories', '*', 'endpoint.json'))):
        trajectory = os.path.basename(os.path.dirname(path))
        with open(path) as endpoint_file:
            endpoint = json.load(endpoint_file)
        sequences = endpoint.get('sequences') or {}
        if not sequences:
            continue
        seen.add(trajectory)
        rows.append({'design_id': design_id(run, trajectory, 'endpoint'), 'run': os.path.basename(run.rstrip('/')),
                     'trajectory': trajectory, 'target': target, 'source': 'endpoint',
                     'sequence': binder_only(sequences[sorted(sequences)[0]]),
                     'own_metrics': endpoint.get('metrics') or {}})

    for row in read_csv_rows(os.path.join(run, TRAJECTORY_TABLE)):
        trajectory = row.get('trajectory') or row.get('design') or ''
        #the table keys trajectories by ordinal and the directories by hash, so a run that has
        #both sources is matched on the hash column the table also carries
        key = row.get('hash') or trajectory
        if key in seen or not row.get('Binder_Sequence'):
            continue
        rows.append({'design_id': design_id(run, key, 'endpoint'), 'run': os.path.basename(run.rstrip('/')),
                     'trajectory': key, 'target': target, 'source': 'endpoint_from_table',
                     'sequence': binder_only(row['Binder_Sequence']), 'own_metrics': {}})
    return rows


def mpnn_rows(run: str, target: str) -> list[dict]:
    rows = []
    for index, row in enumerate(read_csv_rows(os.path.join(run, REFOLD_TABLE))):
        if not row.get('Binder_Sequence'):
            continue
        trajectory = row.get('trajectory') or row.get('design') or str(index)
        rows.append({'design_id': design_id(run, trajectory, f'mpnn:{index}'), 'run': os.path.basename(run.rstrip('/')),
                     'trajectory': trajectory, 'target': target, 'source': 'mpnn',
                     'sequence': binder_only(row['Binder_Sequence']), 'own_metrics': {}})
    return rows


def scrambled(sequence: str, generator: random.Random) -> str:
    """Same composition, no design. A confidence head that still says 'bound' here cannot gate."""
    residues = list(sequence)
    for _ in range(64):
        generator.shuffle(residues)
        if ''.join(residues) != sequence:
            break
    return ''.join(residues)


def randomised(sequence: str, generator: random.Random) -> str:
    return ''.join(generator.choice(AMINO_ACIDS) for _ in sequence)


DECOY_GENERATORS = {'scramble': scrambled, 'random': randomised}


def decoy_rows(rows: list[dict], kinds: tuple[str, ...], replicates: int, seed: int) -> list[dict]:
    """Negative controls built from the real designs, so composition and length are matched.

    'shuffle_pairing' is not here: pairing a binder with another target is a change of target,
    not of sequence, so it is expressed by emitting the same sequence against a different target
    name and is done by --cross-target rather than by a generator.
    """
    decoys = []
    for row in rows:
        if row['source'] not in ('endpoint', 'endpoint_from_table'):
            continue
        for kind in kinds:
            generate = DECOY_GENERATORS[kind]
            for replicate in range(replicates):
                #seeded off the parent id, so a rebuilt manifest reproduces the same decoys
                digest = hashlib.sha256(f'{row["design_id"]}:{kind}:{replicate}:{seed}'.encode()).hexdigest()
                generator = random.Random(int(digest[:16], 16))
                decoys.append({'design_id': f'{row["design_id"]}#{kind}{replicate}', 'run': row['run'],
                               'trajectory': row['trajectory'], 'target': row['target'],
                               'source': f'decoy:{kind}', 'parent': row['design_id'],
                               'sequence': generate(row['sequence'], generator), 'own_metrics': {}})
    return decoys


def cross_target_rows(rows: list[dict], targets: tuple[str, ...]) -> list[dict]:
    """Each design against every other campaign's target: a real binder at the wrong address.

    The sharpest negative control available, because the sequence is a genuine folded binder and
    only the partner is wrong, so a scorer cannot reject it on the binder alone.
    """
    crossed = []
    for row in rows:
        if row['source'] not in ('endpoint', 'endpoint_from_table'):
            continue
        for target in targets:
            if target == row['target']:
                continue
            crossed.append({**row, 'design_id': f'{row["design_id"]}@{target}', 'target': target,
                            'source': 'decoy:wrong_target', 'parent': row['design_id']})
    return crossed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', nargs='+', required=True, help='campaign project folders')
    parser.add_argument('--target', required=True, help='target name, or one per --run')
    parser.add_argument('--decoys', default='', help=f'comma-separated: {",".join(DECOY_GENERATORS)}')
    parser.add_argument('--decoy-replicates', type=int, default=1)
    parser.add_argument('--cross-target', action='store_true', help='also pair each design with every other target')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', required=True)
    arguments = parser.parse_args()

    targets = arguments.target.split(',')
    if len(targets) not in (1, len(arguments.run)):
        parser.error(f'--target takes one name or one per --run ({len(arguments.run)}), got {len(targets)}')
    per_run = dict(zip(arguments.run, targets * len(arguments.run) if len(targets) == 1 else targets))

    rows: list[dict] = []
    for run in arguments.run:
        rows += endpoint_rows(run, per_run[run]) + mpnn_rows(run, per_run[run])
    designs = len(rows)

    kinds = tuple(kind for kind in arguments.decoys.split(',') if kind)
    unknown = [kind for kind in kinds if kind not in DECOY_GENERATORS]
    if unknown:
        parser.error(f'unknown decoy kind(s) {", ".join(unknown)}; use {", ".join(DECOY_GENERATORS)}')
    rows += decoy_rows(rows, kinds, arguments.decoy_replicates, arguments.seed)
    if arguments.cross_target:
        rows += cross_target_rows(rows, tuple(dict.fromkeys(per_run.values())))

    duplicates = len(rows) - len({row['design_id'] for row in rows})
    if duplicates:
        raise SystemExit(f'{duplicates} duplicate design_id(s) in the manifest; the sources overlap')

    os.makedirs(os.path.dirname(os.path.abspath(arguments.out)), exist_ok=True)
    with open(arguments.out, 'w') as manifest:
        for row in rows:
            manifest.write(json.dumps(row, sort_keys=True) + '\n')
    sources: dict[str, int] = {}
    for row in rows:
        sources[row['source']] = sources.get(row['source'], 0) + 1
    print(f'{arguments.out}: {len(rows)} rows ({designs} design(s) before decoys)')
    for source in sorted(sources):
        print(f'  {source:28} {sources[source]}')


if __name__ == '__main__':
    main()
