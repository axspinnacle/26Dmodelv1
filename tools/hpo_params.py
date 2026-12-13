#!/usr/bin/env python
"""
hpo_params.py - report HPO (05b) results and copy tuned params into the config folder.

Run it on the machine that ran 05b (prod). It writes a report into the repo, so
committing reports/ carries the HPO results back to dev.

WHAT IT DOES
  report (always):  for each model, reads <output_path>/results/05b_hpo_results.csv
                    and writes reports/hpo_<version>.txt (readable) and .csv:
                    unique trials, best score, the baseline params' score (if 05b tried
                    them), median score, best trees, and which params changed vs baseline.
  --copy:           also copies <output_path>/results/05b_best_params.yaml over
                    config/<model>/<version>/05b_best_params.yaml (with a header line),
                    so the repo records the params the version was trained with.

  Baseline = the config 05b_best_params.yaml before it was replaced by tuned params
  (taken from git history once it has been replaced).
  Output paths come from each model's config.yaml for this machine (current.pc).

USAGE (from anywhere; paths are resolved from the project root)
  python tools/hpo_params.py v5                      # report only
  python tools/hpo_params.py v5 --copy --dry-run     # show what --copy would change
  python tools/hpo_params.py v5 --copy               # copy tuned params + report
  python tools/hpo_params.py v5 --models car_coll suv_pip

AFTER RUNNING ON PROD
  git add reports/ config/*/<version>/05b_best_params.yaml && git commit && git push
"""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

PARAMS = ['max_depth', 'learning_rate', 'min_child_weight', 'subsample',
          'colsample_bytree', 'reg_lambda', 'tweedie_variance_power']
SHORT = {'max_depth': 'depth', 'learning_rate': 'lr', 'min_child_weight': 'mcw', 'subsample': 'subs',
         'colsample_bytree': 'cols', 'reg_lambda': 'lambda', 'tweedie_variance_power': 'tvp'}


def git(root, *args):
    r = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ''


def tuned_header(version):
    return f"# {version} tuned by 05b"


def baseline_params(root, cfg_dir, version):
    """Config params before the tuned copy: the current file, or the newest git revision without the tuned header."""
    f = cfg_dir / '05b_best_params.yaml'
    if f.exists() and not f.read_text().startswith(tuned_header(version)):
        return yaml.safe_load(f.read_text()), 'config'
    rel = f.relative_to(root).as_posix()
    for sha in git(root, 'log', '--format=%H', '--', rel).split():
        text = git(root, 'show', f'{sha}:{rel}')
        if text and not text.startswith(tuned_header(version)):
            return yaml.safe_load(text), f'git {sha[:7]}'
    return None, 'none'


def fmt(v):
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('version')
    ap.add_argument('--models', nargs='+')
    ap.add_argument('--copy', action='store_true', help='copy tuned params into config/<model>/<version>/')
    ap.add_argument('--dry-run', action='store_true', help='with --copy: show changes, write nothing')
    a = ap.parse_args()

    root = next(d for d in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent.parent]
                if (d / 'current.pc').exists())
    pc_id = f"PC{(root / 'current.pc').read_text().strip()}"
    models = a.models or sorted(p.parent.parent.name for p in (root / 'config').glob(f'*/{a.version}/config.yaml'))

    rows, problems = [], []
    for m in models:
        cfg_dir = root / 'config' / m / a.version
        if not (cfg_dir / 'config.yaml').exists():
            problems.append(f"{m}: no config"); continue
        cfg = yaml.safe_load((cfg_dir / 'config.yaml').read_text())
        out = Path(cfg['machines'][pc_id]['paths']['output_path'])
        res = (out if out.is_absolute() else root / out) / 'results'
        csv, src = res / '05b_hpo_results.csv', res / '05b_best_params.yaml'
        if not csv.exists() or not src.exists():
            problems.append(f"{m}: NO HPO RESULT in {res}"); continue

        df = pd.read_csv(csv)
        best = df.loc[df['lift_opt_score'].idxmax()]
        tuned = yaml.safe_load(src.read_text())
        base, base_from = baseline_params(root, cfg_dir, a.version)

        base_score = None
        if base and set(PARAMS) <= set(df.columns) and set(base) >= set(PARAMS):
            hit = df[(df[PARAMS] == pd.Series({k: base[k] for k in PARAMS})).all(axis=1)]
            if len(hit):
                base_score = float(hit['lift_opt_score'].iloc[0])

        changes = [f"{SHORT.get(k, k)} {fmt(base.get(k))}->{fmt(tuned.get(k))}"
                   for k in PARAMS if base and base.get(k) != tuned.get(k)] if base else ['(no baseline)']

        # --copy
        dst = cfg_dir / '05b_best_params.yaml'
        if dst.exists() and yaml.safe_load(dst.read_text()) == tuned:
            copy = 'already same'
        elif not a.copy:
            copy = 'not copied'
        else:
            copy = 'would copy' if a.dry_run else 'copied'
            if not a.dry_run:
                dst.write_text(f"{tuned_header(a.version)} ({len(df)} unique trials), "
                               f"copied from {res} on {datetime.now():%Y-%m-%d}\n" + src.read_text())

        rows.append({
            'model': m, 'trials': len(df),
            'best_score': round(float(best['lift_opt_score']), 4),
            'baseline_score': None if base_score is None else round(base_score, 4),
            'gain_vs_baseline_pct': None if base_score is None else round(100 * (best['lift_opt_score'] / base_score - 1), 2),
            'median_score': round(float(df['lift_opt_score'].median()), 4),
            'gain_vs_median_pct': round(100 * (best['lift_opt_score'] / df['lift_opt_score'].median() - 1), 2),
            'best_trial': int(best['trial_number']) if 'trial_number' in best else None,
            'best_trees': int(best['best_iteration']) if 'best_iteration' in best else None,
            'test_fit': round(float(best['test_fit']), 4) if 'test_fit' in best else None,
            'test_power': round(float(best['test_power']), 4) if 'test_power' in best else None,
            **{SHORT[k]: tuned.get(k) for k in PARAMS},
            'changed_vs_baseline': '; '.join(changes) or 'none',
            'baseline_from': base_from, 'config_file': copy,
        })

    rep = pd.DataFrame(rows)
    write = not (a.copy and a.dry_run)
    head = [f"HPO report {a.version}  |  machine {pc_id}  |  {datetime.now():%Y-%m-%d %H:%M}  |  "
            f"commit {git(root, 'rev-parse', '--short', 'HEAD').strip() or '?'}",
            "score = 05b lift_opt_score (higher is better). baseline = config params before tuning; "
            "baseline_score is blank when 05b never tried that exact combination.", ""]
    body = []
    if len(rep):
        cols1 = ['model', 'trials', 'best_score', 'baseline_score', 'gain_vs_baseline_pct', 'median_score',
                 'gain_vs_median_pct', 'best_trial', 'best_trees', 'test_fit', 'test_power', 'config_file']
        cols2 = ['model'] + [SHORT[k] for k in PARAMS]
        body += ["SCORES", rep[cols1].to_string(index=False, na_rep='-'), "",
                 "TUNED PARAMS", rep[cols2].to_string(index=False), "",
                 "CHANGED VS BASELINE"] + [f"  {r.model:<11} {r.changed_vs_baseline}" for r in rep.itertuples()]
    if problems:
        body += ["", "PROBLEMS"] + [f"  {p}" for p in problems]
    text = '\n'.join(head + body) + '\n'
    print(text)

    if write:
        out_dir = root / 'reports'
        out_dir.mkdir(exist_ok=True)
        suffix = '' if not a.models else '_' + '_'.join(a.models)
        (out_dir / f'hpo_{a.version}{suffix}.txt').write_text(text)
        rep.to_csv(out_dir / f'hpo_{a.version}{suffix}.csv', index=False)
        print(f"Report written: reports/hpo_{a.version}{suffix}.txt and .csv")
        print(f"Send it to dev:  git add reports/ config/*/{a.version}/05b_best_params.yaml && git commit -m 'HPO {a.version} report' && git push")
    if problems:
        sys.exit(1)


if __name__ == '__main__':
    main()
