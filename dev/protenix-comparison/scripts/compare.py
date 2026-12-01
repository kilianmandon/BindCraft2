"""Compare two campaign folders stage by stage."""
import csv, os, statistics, sys

STAGES = {'1_Trajectories': '!_Trajectories.csv', '2_Refolded': '!_Refolded.csv', '3_Ranked': '!_Ranked.csv'}
KEYS = ('pLDDT', 'Binder_pLDDT', 'Unbound_Binder_pLDDT', 'Target_pLDDT', 'pTM', 'i_pTM', 'i_pAE',
        'Interface_Residues', 'Hotspot_Contact_Fraction', 'Binder_RMSD', 'Backbone_Clashes', 'i_pDAE')

def rows_of(folder, stage, name):
    path = os.path.join(folder, stage, name)
    if not os.path.isfile(path):
        return []
    with open(path) as handle:
        return list(csv.DictReader(handle))

def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def summarise(rows, keys=KEYS):
    out = {}
    for key in keys:
        values = [number(r.get(key)) for r in rows]
        values = [v for v in values if v is not None]
        if values:
            out[key] = (statistics.median(values), min(values), max(values), len(values))
    return out

def main():
    folders = sys.argv[1:]
    assert len(folders) >= 2, "give two or more campaign folders"
    labels = [os.path.basename(f.rstrip('/')) for f in folders]
    for stage, name in STAGES.items():
        per_arm = {label: rows_of(folder, stage, name) for label, folder in zip(labels, folders)}
        print(f"\n===== {stage} =====")
        print("  rows: " + "   ".join(f"{label}={len(rows)}" for label, rows in per_arm.items()))
        stats = {label: summarise(rows) for label, rows in per_arm.items()}
        keys = [k for k in KEYS if any(k in s for s in stats.values())]
        if not keys:
            continue
        header = "  " + "metric".ljust(26) + "".join(f"{label[:16]:>26s}" for label in labels)
        print(header); print("  " + "-" * (len(header) - 2))
        for key in keys:
            line = "  " + key.ljust(26)
            for label in labels:
                if key in stats[label]:
                    median, low, high, n = stats[label][key]
                    line += f"{median:>10.3f} [{low:.2f},{high:.2f}]".rjust(26)
                else:
                    line += "-".rjust(26)
            print(line)
    for label, folder in zip(labels, folders):
        path = os.path.join(folder, 'summary.csv')
        if os.path.isfile(path):
            with open(path) as handle:
                print(f"\n----- {label} summary.csv -----\n" + handle.read().strip()[:900])

if __name__ == '__main__':
    main()
