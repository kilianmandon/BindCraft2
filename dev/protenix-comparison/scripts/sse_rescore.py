"""Re-score every refolded complex off its coordinates, with the biotite-2 SSE fix in place.

The campaigns themselves ran with filters.py's annotate_sse comparison broken against biotite
2.0, so their CSVs carry Binder_Helix_Fraction=0.0 / Binder_Loop_Fraction=1.0 / SS_pLDDT=0.0 for
every design.  Everything in score_design is a function of the coordinates alone, so the honest
numbers can be recovered after the fact, identically for both arms.
"""
import argparse, csv, json, statistics
import os
import sys
#dev/protenix-comparison/scripts/<this file> -> repo root, so the script runs from anywhere
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO_ROOT)
from bindcraft.score import score_design

SS_KEYS = ('Binder_Helix_Fraction', 'Binder_BetaSheet_Fraction', 'Binder_Loop_Fraction',
           'Interface_Helix_Fraction', 'Interface_BetaSheet_Fraction', 'Interface_Loop_Fraction')

def arm(folder):
    complexes = os.path.join(folder, '2_Refolded', 'Complexes')
    rows = {}
    for name in sorted(os.listdir(complexes)):
        if not name.endswith(('.cif', '.pdb')):
            continue
        try:
            rows[name] = score_design(os.path.join(complexes, name))
        except Exception as failure:          # a design the scorer cannot read is reported, not skipped silently
            print(f'  {name}: not scored, {type(failure).__name__}: {failure}', file=sys.stderr)
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folders', nargs='+', help='campaign folders to re-score')
    parser.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'sse_rescore.json'))
    parsed = parser.parse_args()
    folders = parsed.folders
    out = {}
    for folder in folders:
        label = os.path.basename(folder.rstrip('/'))
        print(f'== {label} ==', flush=True)
        rows = arm(folder)
        out[label] = rows
        print(f'  {len(rows)} complex(es) re-scored')
        for key in SS_KEYS:
            values = [r[key] for r in rows.values() if r.get(key) is not None]
            if values:
                print(f'  {key:30s} median {statistics.median(values):.3f}  '
                      f'min {min(values):.3f}  max {max(values):.3f}  n={len(values)}')
    dest = parsed.out
    with open(dest, 'w') as handle:
        json.dump(out, handle, indent=2)
    print(f'\nwrote {dest}')

if __name__ == '__main__':
    main()
