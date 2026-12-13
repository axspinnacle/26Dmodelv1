#!/usr/bin/env python
"""
copy_hpo_params.py - copy tuned HPO params from the run output into the config folder.

For each model, copies <output_path>/results/05b_best_params.yaml (written by 05b)
to config/<model>/<version>/05b_best_params.yaml, replacing the default there,
so the repo records the params the version was trained with.
Output paths come from each model's config.yaml for this machine (current.pc).
A model whose 05b did not save (no 05b_hpo_results.csv) is skipped.

USAGE (from anywhere; paths are resolved from the project root)
  python tools/copy_hpo_params.py v5 --dry-run     # show what would change
  python tools/copy_hpo_params.py v5               # copy
  python tools/copy_hpo_params.py v5 --models car_coll suv_pip
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('version')
    ap.add_argument('--models', nargs='+')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    root = next(d for d in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent.parent]
                if (d / 'current.pc').exists())
    pc_id = f"PC{(root / 'current.pc').read_text().strip()}"
    models = a.models or sorted(p.parent.parent.name for p in (root / 'config').glob(f'*/{a.version}/config.yaml'))
    print(f"Machine {pc_id}, version {a.version}, {len(models)} models{' (DRY RUN)' if a.dry_run else ''}\n")

    counts = {}
    for m in models:
        cfg_dir = root / 'config' / m / a.version
        if not (cfg_dir / 'config.yaml').exists():
            status = 'NO CONFIG - skipped'
        else:
            cfg = yaml.safe_load((cfg_dir / 'config.yaml').read_text())
            out = Path(cfg['machines'][pc_id]['paths']['output_path'])
            res = (out if out.is_absolute() else root / out) / 'results'
            src, dst = res / '05b_best_params.yaml', cfg_dir / '05b_best_params.yaml'
            if not (res / '05b_hpo_results.csv').exists() or not src.exists():
                status = 'NO HPO RESULT - skipped'
            elif dst.exists() and yaml.safe_load(src.read_text()) == yaml.safe_load(dst.read_text()):
                status = 'already same'
            else:
                n = sum(1 for _ in open(res / '05b_hpo_results.csv')) - 1
                header = (f"# {a.version} tuned by 05b ({n} unique trials), "
                          f"copied from {res} on {date.today()}\n")
                if not a.dry_run:
                    dst.write_text(header + src.read_text())
                status = 'would copy' if a.dry_run else 'copied'
                new = yaml.safe_load(src.read_text())
                print(f"{m:<11} {status}: " + ', '.join(f"{k}={v}" for k, v in sorted(new.items())))
                counts[status] = counts.get(status, 0) + 1
                continue
        counts[status] = counts.get(status, 0) + 1
        print(f"{m:<11} {status}")

    print('\n' + ', '.join(f"{v} {k}" for k, v in counts.items()))
    if any('skipped' in k for k in counts):
        sys.exit(1)


if __name__ == '__main__':
    main()
