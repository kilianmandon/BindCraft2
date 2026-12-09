"""Read an AlphaFold 3 output tree back into the harness ledger schema.

Pairs with af3_inputs.py: that wrote one job per manifest row and a jobs.json naming which
design each job is, this turns the output directories into the same JSONL rows score_worker.py
produces, so AF3 is one more column of the matrix rather than a separate table to join later.

    python dev/cluster/af3_collect.py --jobs scoring/af3/in/jobs.json \
        --out-dir scoring/af3/out --out scoring/rows/af3.jsonl

**AF3 rounds its confidences to two decimals.** Every value in *_summary_confidences.json is
2dp as shipped - iptm 0.72, ptm 0.83, chain_pair_iptm 0.64 - which is the same resolution
problem that made Protenix's own i_pTM unrankable, this time in the yardstick. Three of the
columns here avoid it:

  i_pAE                      averaged from the raw pae matrix, which is 1dp over ~6600 interface
                             pairs, so the quantisation averages away to ~0.001
  Binder_pLDDT_in_complex    averaged from atom_plddts, 2dp over hundreds of atoms, likewise
  af3_ranking_score          full precision, and only from <job>_ranking_scores.csv; the copy in
                             the summary JSON is rounded like everything else there

So rank AF3 on af3_ranking_score or i_pAE, and treat af3's i_pTM as a 2dp reading.
"""
import argparse
import csv
import glob
import json
import os

PAE_SCALE = 31.0            # the same normalisation chain_pair_pae_loss uses (loss.py:271)
TARGET_CHAIN, BINDER_CHAIN = 'A', 'B'


def chain_means(confidences: dict) -> dict[str, float]:
    """i_pAE and the per-chain pLDDT, computed rather than read, so they keep their precision."""
    token_chains = confidences['token_chain_ids']
    pae = confidences['pae']
    binder_rows = [index for index, chain in enumerate(token_chains) if chain == BINDER_CHAIN]
    target_rows = [index for index, chain in enumerate(token_chains) if chain == TARGET_CHAIN]
    measured: dict[str, float] = {}
    if binder_rows and target_rows:
        #binder rows against target columns, matching ipae_metric's (binder,), (target,) order
        total = sum(pae[row][column] for row in binder_rows for column in target_rows)
        measured['i_pAE'] = total / (len(binder_rows) * len(target_rows)) / PAE_SCALE
    atom_chains, atom_plddts = confidences['atom_chain_ids'], confidences['atom_plddts']
    for chain, name in ((BINDER_CHAIN, 'Binder_pLDDT_in_complex'), (TARGET_CHAIN, 'Target_pLDDT')):
        values = [plddt for plddt, atom_chain in zip(atom_plddts, atom_chains) if atom_chain == chain]
        if values:
            measured[name] = sum(values) / len(values) / 100.0
    return measured


def summary_metrics(summary: dict) -> dict[str, float]:
    measured = {'i_pTM': float(summary['iptm']), 'pTM': float(summary['ptm']),
                'af3_fraction_disordered': float(summary.get('fraction_disordered', 'nan')),
                'af3_has_clash': float(bool(summary.get('has_clash')))}
    chain_pair = summary.get('chain_pair_iptm')
    if chain_pair and len(chain_pair) > 1:
        measured['af3_chain_pair_iptm'] = float(chain_pair[0][1])
    chain_pae_min = summary.get('chain_pair_pae_min')
    if chain_pae_min and len(chain_pae_min) > 1:
        measured['af3_chain_pair_pae_min'] = float(chain_pae_min[0][1])
    return measured


def ranking_scores(directory: str, name: str) -> list[float]:
    """Full-precision per-sample ranking scores, the one unrounded number AF3 writes."""
    paths = glob.glob(os.path.join(directory, f'{name}_ranking_scores.csv')) or \
            glob.glob(os.path.join(directory, '*_ranking_scores.csv'))
    if not paths:
        return []
    with open(paths[0], newline='') as table:
        return [float(row['ranking_score']) for row in csv.DictReader(table) if row.get('ranking_score')]


def read_one(directory: str, name: str) -> tuple[dict, dict] | None:
    """The ranked-best prediction's metrics, and the spread across the diffusion samples."""
    summaries = glob.glob(os.path.join(directory, '*_summary_confidences.json'))
    confidences = glob.glob(os.path.join(directory, '*_confidences.json'))
    confidences = [path for path in confidences if not path.endswith('_summary_confidences.json')]
    if not summaries or not confidences:
        return None
    with open(summaries[0]) as summary_file:
        measured = summary_metrics(json.load(summary_file))
    with open(confidences[0]) as confidence_file:
        measured.update(chain_means(json.load(confidence_file)))

    scores = ranking_scores(directory, name)
    if scores:
        measured['af3_ranking_score'] = scores[0] if len(scores) == 1 else max(scores)

    #per-sample spread: AF3 writes seed-<n>_sample-<k>/ beside the ranked best
    per_sample = []
    for sample_directory in sorted(glob.glob(os.path.join(directory, 'seed-*_sample-*'))):
        sample_summaries = glob.glob(os.path.join(sample_directory, '*_summary_confidences.json'))
        sample_confidences = [path for path in glob.glob(os.path.join(sample_directory, '*_confidences.json'))
                              if not path.endswith('_summary_confidences.json')]
        if not sample_summaries or not sample_confidences:
            continue
        with open(sample_summaries[0]) as summary_file:
            entry = summary_metrics(json.load(summary_file))
        with open(sample_confidences[0]) as confidence_file:
            entry.update(chain_means(json.load(confidence_file)))
        per_sample.append(entry)
    if scores and len(scores) == len(per_sample):
        for entry, score in zip(per_sample, scores):
            entry['af3_ranking_score'] = score

    spread = {}
    for key in sorted(set().union(*(entry.keys() for entry in per_sample))) if per_sample else []:
        values = [entry[key] for entry in per_sample if key in entry and entry[key] == entry[key]]
        spread[key] = (max(values) - min(values)) if len(values) > 1 else 0.0
    return measured, spread


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--jobs', required=True, help='jobs.json written by af3_inputs.py')
    parser.add_argument('--out-dir', required=True, help='AF3 --output_dir')
    parser.add_argument('--settings-label', default='', help='overrides the recorded settings string')
    parser.add_argument('--out', required=True)
    arguments = parser.parse_args()

    with open(arguments.jobs) as index_file:
        index = json.load(index_file)
    label = arguments.settings_label or f"templated={index.get('templated')},seed={index.get('seed')}"

    done, written, missing = set(), 0, []
    if os.path.exists(arguments.out):
        with open(arguments.out) as ledger:
            for line in ledger:
                if line.strip():
                    row = json.loads(line)
                    done.add((row['design_id'], row['scorer'], row['mode']))

    os.makedirs(os.path.dirname(os.path.abspath(arguments.out)), exist_ok=True)
    with open(arguments.out, 'a') as ledger:
        for name, job in sorted(index['jobs'].items()):
            if (job['design_id'], 'af3', 'complex') in done:
                continue
            #AF3 lowercases the job name for its output directory
            candidates = [os.path.join(arguments.out_dir, name), os.path.join(arguments.out_dir, name.lower())]
            directory = next((path for path in candidates if os.path.isdir(path)), None)
            read = read_one(directory, name) if directory else None
            if read is None:
                missing.append(job['design_id'])
                continue
            measured, spread = read
            ledger.write(json.dumps({**{key: job.get(key) for key in
                                        ('design_id', 'run', 'trajectory', 'source', 'parent', 'target', 'sequence')},
                                     'scorer': 'af3', 'mode': 'complex',
                                     'models': ['alphafold3'], 'settings': label,
                                     'metrics': measured, 'spread': spread}, sort_keys=True) + '\n')
            written += 1
    print(f'wrote {written} row(s) to {arguments.out}'
          + (f'; {len(missing)} job(s) had no output ({", ".join(missing[:3])}{"..." if len(missing) > 3 else ""})'
             if missing else ''))


if __name__ == '__main__':
    main()
