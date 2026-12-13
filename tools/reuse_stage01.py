#!/usr/bin/env python
"""
reuse_stage01.py - copy stage 01 output (data/01_assembled.parquet) from one version to another.

Use when the new version's stage 01 would give the same output (same load list, filters
and folds), e.g. v6 starts at stage 02 and reuses v5's 01. The v6 runners also do this
copy themselves when stage_01 is off; this script does all models up front.
Output paths come from each model's config.yaml for this machine (current.pc).
Existing target files are left alone.

USAGE (from anywhere; paths are resolved from the project root)
  python tools/reuse_stage01.py v5 v6 --dry-run     # show sizes, free space, what would be copied
  python tools/reuse_stage01.py v5 v6               # copy
  python tools/reuse_stage01.py v5 v6 --models car_coll suv_pip
"""
import argparse
import shutil
import sys
from pathlib import Path

import yaml

FILE = 'data/01_assembled.parquet'


def output_dir(root, model, version, pc_id):
    cfg_file = root / 'config' / model / version / 'config.yaml'
    if not cfg_file.exists():
        return None
    out = Path(yaml.safe_load(cfg_file.read_text())['machines'][pc_id]['paths']['output_path'])
    return out if out.is_absolute() else root / out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('from_version')
    ap.add_argument('to_version')
    ap.add_argument('--models', nargs='+')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    root = next(d for d in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent.parent]
                if (d / 'current.pc').exists())
    pc_id = f"PC{(root / 'current.pc').read_text().strip()}"
    models = a.models or sorted(p.parent.parent.name for p in (root / 'config').glob(f'*/{a.to_version}/config.yaml'))

    plan, problems = [], []
    for m in models:
        src_dir, dst_dir = output_dir(root, m, a.from_version, pc_id), output_dir(root, m, a.to_version, pc_id)
        if src_dir is None or dst_dir is None:
            problems.append(f"{m}: no config for {a.from_version if src_dir is None else a.to_version}"); continue
        src, dst = src_dir / FILE, dst_dir / FILE
        if dst.exists():
            print(f"{m:<11} already there ({dst.stat().st_size / 1e9:.1f} GB)")
        elif not src.exists():
            problems.append(f"{m}: MISSING {src} -> set stage_01: true in config/{m}/{a.to_version}/config.yaml")
        else:
            plan.append((m, src, dst))

    need = sum(s.stat().st_size for _, s, _ in plan)
    if plan:
        d = plan[0][2]
        while not d.exists():
            d = d.parent
        free = shutil.disk_usage(d).free
        print(f"\nTo copy: {len(plan)} files, {need / 1e9:.1f} GB  |  free on disk: {free / 1e9:.0f} GB")
        if need > free * 0.9:
            sys.exit("Not enough free space - nothing copied")

    for m, src, dst in plan:
        if a.dry_run:
            print(f"{m:<11} would copy {src.stat().st_size / 1e9:.1f} GB  {src} -> {dst}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix('.parquet.partial')
        print(f"{m:<11} copying {src.stat().st_size / 1e9:.1f} GB ...", end=' ', flush=True)
        shutil.copy2(src, tmp)
        tmp.rename(dst)          # only a complete copy gets the real name
        print("done")

    if problems:
        print("\nPROBLEMS")
        for p in problems:
            print(f"  {p}")
        sys.exit(1)
    print("\nDry run - nothing copied" if a.dry_run else "\nAll done")


if __name__ == '__main__':
    main()
