#!/usr/bin/env python
"""
feature_importance.py - pull a version's feature importance into the config folder, and cap
another version's features to the top N by that importance.

Importance = stage 06 results/06_feature_importance.csv (mean |SHAP| on the test set, encoded
columns). One-hot columns are summed back to their source column with results/04c_encoding_summary.csv,
so the ranking and the cap count SOURCE columns (a one-hot source counts as 1 feature).

STEP 1 - on prod (reads the output folder, writes into config/ so it can be committed):
  python tools/feature_importance.py pull v5
    -> config/<model>/v5/feature_importance_v5.csv   (source column, importance, pct, cum_pct, rank)
    -> reports/feature_importance_v5.txt              (per-model summary: share in top 20/30/40, ...)
  then: git add config/*/v5/feature_importance_v5.csv reports/feature_importance_v5.txt; commit; push

STEP 2 - on dev (after pulling the files), cap v7 at the top 40 of v5:
  python tools/feature_importance.py cap v5 v7 --top 40 --dry-run
  python tools/feature_importance.py cap v5 v7 --top 40
    Ranks the features that are active in v7 (encoding != skip, not in exclusion.csv) by v5 importance,
    keeps the top N and sets the rest to skip (source 'cap_v5_top40') in master_feature_encoding.csv.
    v7 features with no v5 importance (not in v5, or 0) are cut and listed; with --fill-zero they are used
    (encoding-file order) to top a model up to N when fewer than N features have importance > 0.
    Features already skip (incl. exclusion fields, source 'exclusion') are never turned back on.
    The encoding file before the first cap is kept as master_feature_encoding_precap.csv; reruns start
    from it, so changing --top is safe. --undo restores it.

Options: --models car_coll suv_pip ...
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

ENC = 'config_generated/master_feature_encoding.csv'
PRECAP = 'config_generated/master_feature_encoding_precap.csv'


def project_root():
    return next(d for d in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent.parent]
                if (d / 'current.pc').exists())


def models_for(root, version, only):
    return only or sorted(p.parent.parent.name for p in (root / 'config').glob(f'*/{version}/config.yaml'))


def output_dir(root, model, version):
    pc_id = f"PC{(root / 'current.pc').read_text().strip()}"
    cfg = yaml.safe_load((root / 'config' / model / version / 'config.yaml').read_text())
    out = Path(cfg['machines'][pc_id]['paths']['output_path'])
    return out if out.is_absolute() else root / out


def source_importance(imp, summary):
    """Encoded-column importance -> source-column importance (one-hot columns summed)."""
    to_src = {}
    for _, r in summary.iterrows():
        if str(r['output_columns']) != 'SKIPPED':
            for c in str(r['output_columns']).split(','):
                to_src[c.strip()] = r['original_column']
    imp = imp.copy()
    imp['source_column'] = imp['feature'].map(to_src).fillna(imp['feature'])
    out = (imp.groupby('source_column', as_index=False)
              .agg(importance=('mean_abs_shap', 'sum'), n_encoded=('feature', 'size'))
              .sort_values('importance', ascending=False, ignore_index=True))
    total = out['importance'].sum()
    out['pct'] = 100 * out['importance'] / total if total else 0.0
    out['cum_pct'] = out['pct'].cumsum()
    out['rank'] = range(1, len(out) + 1)
    return out


def cmd_pull(root, a):
    ver, lines, problems = a.version, [], []
    lines.append(f"Feature importance {ver} (mean |SHAP| test set, one-hot summed to source column)")
    lines.append(f"{'model':<11} {'n':>4} {'top20%':>7} {'top30%':>7} {'top40%':>7} "
                 f"{'#20 pct':>8} {'#40 pct':>8} {'n>=0.5%':>8} {'n>0':>5}")
    for m in models_for(root, ver, a.models):
        res = output_dir(root, m, ver) / 'results'
        f_imp, f_sum = res / '06_feature_importance.csv', res / '04c_encoding_summary.csv'
        if not f_imp.exists() or not f_sum.exists():
            problems.append(f"{m}: MISSING {f_imp if not f_imp.exists() else f_sum}")
            continue
        src = source_importance(pd.read_csv(f_imp), pd.read_csv(f_sum))
        dst = root / 'config' / m / ver / f'feature_importance_{ver}.csv'
        src.to_csv(dst, index=False, float_format='%.6g')

        def at(k, col):
            return src[col].iloc[min(k, len(src)) - 1]
        lines.append(f"{m:<11} {len(src):>4} {at(20, 'cum_pct'):>7.1f} {at(30, 'cum_pct'):>7.1f} "
                     f"{at(40, 'cum_pct'):>7.1f} {at(20, 'pct'):>8.2f} {at(40, 'pct'):>8.2f} "
                     f"{int((src['pct'] >= 0.5).sum()):>8} {int((src['importance'] > 0).sum()):>5}")
        print(f"{m:<11} {len(src)} source features -> {dst.relative_to(root)}")
    lines.append("")
    lines.append("topK% = share of total importance in the top K source features; #K pct = share of the K-th;")
    lines.append("n>=0.5% = features with at least 0.5% share; n>0 = features the model used at all.")
    rep = root / 'reports' / f'feature_importance_{ver}.txt'
    rep.parent.mkdir(exist_ok=True)
    rep.write_text('\n'.join(lines) + '\n')
    print('\n' + '\n'.join(lines))
    print(f"\nWrote {rep.relative_to(root)}")
    if problems:
        print("\nPROBLEMS\n  " + "\n  ".join(problems))
        sys.exit(1)


def read_enc(path):
    raw = path.read_bytes().decode()
    eol = '\r\n' if '\r\n' in raw else '\n'
    return pd.read_csv(path, dtype=str, keep_default_na=False), eol


def cmd_cap(root, a):
    src_ver, dst_ver, top = a.from_version, a.to_version, a.top
    tag, problems = f'cap_{src_ver}_top{top}', []
    for m in models_for(root, dst_ver, a.models):
        cdir = root / 'config' / m / dst_ver
        enc_f, pre_f = cdir / ENC, cdir / PRECAP
        if a.undo:
            if pre_f.exists():
                if not a.dry_run:
                    shutil.copy2(pre_f, enc_f)
                    pre_f.unlink()
                print(f"{m:<11} restored pre-cap encoding")
            else:
                print(f"{m:<11} not capped, nothing to undo")
            continue
        imp_f = root / 'config' / m / src_ver / f'feature_importance_{src_ver}.csv'
        if not imp_f.exists():
            problems.append(f"{m}: MISSING {imp_f.relative_to(root)} (run 'pull {src_ver}' on prod first)")
            continue
        enc, eol = read_enc(pre_f if pre_f.exists() else enc_f)
        cfg = yaml.safe_load((cdir / 'config.yaml').read_text())
        vt = str(cfg['experiment']['vehicle_type']).upper()
        excl = pd.read_csv(cdir / 'exclusion.csv')
        excluded = set(excl.loc[excl[vt] == 1, 'field']) if vt in excl.columns else set()

        active = enc[(enc['encoding'] != 'skip') & ~enc['column_name'].isin(excluded)]['column_name']
        imp = pd.read_csv(imp_f).set_index('source_column')['importance']
        ranked = (pd.DataFrame({'column_name': active})
                    .assign(importance=lambda d: d['column_name'].map(imp).fillna(0.0))
                    .sort_values('importance', ascending=False, kind='stable'))
        no_imp = ranked.loc[ranked['importance'] <= 0, 'column_name'].tolist()
        keep = ranked[ranked['importance'] > 0].head(top)['column_name'].tolist()
        filled = []
        if a.fill_zero and len(keep) < top:   # top up with zero-importance active features, encoding-file order
            filled = [c for c in no_imp][:top - len(keep)]
            keep += filled
            no_imp = [c for c in no_imp if c not in set(filled)]
        cut = [c for c in active if c not in set(keep)]
        enc.loc[enc['column_name'].isin(cut), ['encoding', 'source']] = ['skip', tag]

        print(f"{m:<11} active {len(active):>3} -> keep {len(keep):>2}, cut {len(cut):>3}"
              + (f"  | filled with 0-importance: {filled}" if filled else "")
              + (f"  | no {src_ver} importance (cut): {no_imp}" if no_imp else ""))
        if a.verbose:
            print("            keep: " + ", ".join(keep))
        if not a.dry_run:
            if not pre_f.exists():
                shutil.copy2(enc_f, pre_f)
            enc.to_csv(enc_f, index=False, lineterminator=eol)
    if problems:
        print("\nPROBLEMS\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("\nDry run - nothing written" if a.dry_run else "\nAll done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pull', help='output folder -> config/<model>/<ver>/feature_importance_<ver>.csv')
    p.add_argument('version')
    p.add_argument('--models', nargs='+')
    c = sub.add_parser('cap', help='keep only the top N features of <from_version> in <to_version>')
    c.add_argument('from_version')
    c.add_argument('to_version')
    c.add_argument('--top', type=int, default=40)
    c.add_argument('--models', nargs='+')
    c.add_argument('--dry-run', action='store_true')
    c.add_argument('--fill-zero', action='store_true',
                   help='if fewer than N features have importance > 0, top up with zero-importance active features')
    c.add_argument('--undo', action='store_true', help='restore the pre-cap encoding file')
    c.add_argument('-v', '--verbose', action='store_true', help='list the kept features')
    a = ap.parse_args()
    root = project_root()
    cmd_pull(root, a) if a.cmd == 'pull' else cmd_cap(root, a)


if __name__ == '__main__':
    main()
