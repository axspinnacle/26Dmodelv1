#!/usr/bin/env python
"""
run_pip.py - full pipeline for the PIP all-vehicle models (e.g. Michigan / all states except Michigan).

WHAT IT DOES
  Phase 1 (sources): for every source model in pip_combine.sources (car/suv/truck/van PIP),
    runs the STANDARD templates 01, 02, 03, 04a, 04b (each source config's own stage switches).
    Each source is run once even if several PIP models use it.
  Phase 2 (each PIP model):
    templates/pip/04bx_combine   stack source 04b splits, add vehicle_type, keep states, build lookups
    templates/04c ... 07b        standard, unchanged
    templates/pip/08_scoring     holdout rebuilt per vehicle and stacked
    templates/08b, 09a-09d       standard, unchanged
  Stage switches come from execution.stages in each PIP config (sources: true/false runs phase 1).
  Existing models and runners are not touched.

ENVIRONMENT
  conda activate py311_26v1     # PC3 (Mac)
  conda activate carfax26v1     # PC2 (prod)

USAGE (from anywhere; paths are resolved from the project root)
  python runners/pip/run_pip.py <version> [--models M ...] [--stages S ...] [--skip-sources] [--dry-run] [--stop-on-error]

ARGUMENTS
  <version>            PIP config version, e.g. v4c -> config/pip_*/v4c/config.yaml
  --models M [M ...]   PIP models (default: every config/pip_*/<version>), e.g. pip_mi pip_exmi
  --stages S [S ...]   Only these phase-2 stages (prefix ok: 09 -> 09a-09d); implies --skip-sources
                       unless 'sources' is listed. Example: --stages 08 08b 09
  --skip-sources       Do not run phase 1 (source 04b files already exist)
  --dry-run            Show the plan, run nothing
  --stop-on-error      Stop at the first failed stage (default: config execution.stop_on_error)

OUTPUT
  logs/pip_<version>_<YYYYmmdd_HHMMSS>/run.log (+ one log per model/stage)
  executed notebooks -> <output_path>/notebooks/ of each model (sources: their own output folders)

EXAMPLES
  python runners/pip/run_pip.py v4c --dry-run
  nohup python runners/pip/run_pip.py v4c > /dev/null 2>&1 &
  python runners/pip/run_pip.py v4c --models pip_mi --stages 08 08b 09
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

SOURCE_STAGES = ['01', '02', '03', '04a', '04b']
PIP_STAGES = ['04bx', '04c', '05a', '05b', '05c', '06', '07a', '07b', '08', '08b', '09a', '09b', '09c', '09d']
PIP_TEMPLATES = {'04bx', '08'}   # stages taken from templates/pip/


def find_root():
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for p in (start, *start.parents):
            if (p / 'current.pc').exists():
                return p
    sys.exit('ERROR: current.pc not found (run inside the project)')


def template(root, stage, pip=False):
    folder = root / 'templates' / ('pip' if pip else '')
    hits = sorted(folder.glob(f'{stage}_*.ipynb'))
    if not hits:
        sys.exit(f'ERROR: no template {folder}/{stage}_*.ipynb')
    return hits[0]


def enabled(cfg, stage, default=True):
    st = (cfg.get('execution') or {}).get('stages') or {}
    return bool(st.get(f'stage_{stage}', default))


def fmt(sec):
    return f'{int(sec // 3600)}h{int(sec % 3600 // 60):02d}m{int(sec % 60):02d}s'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('version')
    ap.add_argument('--models', nargs='+')
    ap.add_argument('--stages', nargs='+')
    ap.add_argument('--skip-sources', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--stop-on-error', action='store_true')
    a = ap.parse_args()

    root = find_root()
    pc_id = f"PC{(root / 'current.pc').read_text().strip()}"
    names = a.models or sorted(p.parent.parent.name for p in (root / 'config').glob(f'pip_*/{a.version}/config.yaml'))
    models = []
    for m in names:
        f = root / 'config' / m / a.version / 'config.yaml'
        if not f.exists():
            sys.exit(f'ERROR: {f} not found')
        cfg = yaml.safe_load(f.read_text())
        if not cfg.get('pip_combine'):
            sys.exit(f'ERROR: {f} has no pip_combine section')
        models.append((m, f'config/{m}/{a.version}', cfg))
    if not models:
        sys.exit(f'ERROR: no config/pip_*/{a.version}/config.yaml')

    # phase-2 stages to run per model
    if a.stages:
        want = [s for s in a.stages if s != 'sources']
        sel = [s for s in PIP_STAGES if any(s == w or s.startswith(w) for w in want)]
        bad = [w for w in want if not any(s == w or s.startswith(w) for s in PIP_STAGES)]
        if bad:
            sys.exit(f'ERROR: unknown stages {bad} (available: {" ".join(PIP_STAGES)})')
        run_sources = 'sources' in a.stages
    else:
        sel = None
        run_sources = not a.skip_sources and any(enabled(c, 'sources') for _, _, c in models)
    run_sources = run_sources and not a.skip_sources

    jobs = []   # (label, config path, stage, template, kernel, output path)
    if run_sources:
        seen = []
        for _, _, cfg in models:
            for sp in cfg['pip_combine']['sources']:
                if sp not in seen:
                    seen.append(sp)
        for sp in seen:
            scfg = yaml.safe_load((root / sp / 'config.yaml').read_text())
            mc = scfg['machines'][pc_id]
            for s in SOURCE_STAGES:
                if enabled(scfg, s):
                    jobs.append((sp.split('/')[1], sp, s, template(root, s), mc.get('conda_env', 'python3'),
                                 mc['paths']['output_path']))
    for m, cp, cfg in models:
        mc = cfg['machines'][pc_id]
        for s in PIP_STAGES:
            if (sel is None and enabled(cfg, s)) or (sel is not None and s in sel):
                jobs.append((m, cp, s, template(root, s, s in PIP_TEMPLATES), mc.get('conda_env', 'python3'),
                             mc['paths']['output_path']))

    stop = a.stop_on_error or all((c.get('execution') or {}).get('stop_on_error', True) for _, _, c in models)
    print(f'Project root : {root}')
    print(f'Machine      : {pc_id}')
    print(f'Python       : {sys.executable}')
    print(f'PIP models   : {" ".join(m for m, _, _ in models)}')
    print(f'Sources      : {"run 01-04b" if run_sources else "skipped"}')
    print(f'Stop on error: {stop}')
    for label, cp, s, t, k, out in jobs:
        print(f'  {label:12s} {s:5s} {str(t.relative_to(root)):42s} -> {out}/notebooks')
    if a.dry_run:
        print('Dry run - nothing executed.')
        return

    import papermill as pm
    sys.path.insert(0, str(root / 'lib'))
    import os
    os.chdir(root)
    from utils import seed_best_params

    log_dir = root / 'logs' / f'pip_{a.version}_{datetime.now():%Y%m%d_%H%M%S}'
    log_dir.mkdir(parents=True)
    run_log = open(log_dir / 'run.log', 'a')

    def log(msg):
        line = f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
        print(line, flush=True)
        run_log.write(line + '\n')
        run_log.flush()

    log(f'START version={a.version} machine={pc_id} models={" ".join(m for m, _, _ in models)} jobs={len(jobs)}')
    prepared, summary, t_all, failed_model = set(), [], time.time(), set()
    for label, cp, s, tmpl, kernel, out in jobs:
        out_p = Path(out) if Path(out).is_absolute() else root / out
        if label in failed_model:
            summary.append((label, s, 'SKIPPED', '-'))
            continue
        if cp not in prepared and label in {m for m, _, _ in models}:
            for d in ('notebooks', 'data', 'models', 'results', 'plots'):
                (out_p / d).mkdir(parents=True, exist_ok=True)
            seed_best_params(cp, str(out))
            prepared.add(cp)
        (out_p / 'notebooks').mkdir(parents=True, exist_ok=True)
        log(f'{label} {s}: START')
        t0 = time.time()
        try:
            with open(log_dir / f'{label}_{s}.log', 'w') as fh:
                pm.execute_notebook(str(tmpl), str(out_p / 'notebooks' / tmpl.name),
                                    parameters={'config_path': cp}, kernel_name=kernel, cwd=str(root),
                                    log_output=True, stdout_file=fh, stderr_file=fh, progress_bar=False)
            status = 'OK'
        except Exception as e:
            status = 'FAILED'
            msg = str(e).strip().splitlines()
            log(f'{label} {s}: {type(e).__name__}: {msg[-1][:300] if msg else ""}')
        dur = fmt(time.time() - t0)
        log(f'{label} {s}: {status} ({dur})')
        summary.append((label, s, status, dur))
        if status != 'OK':
            if stop:
                log('Stopping (stop on error)')
                break
            # a failed source breaks every PIP model; a failed PIP stage skips the rest of that model
            if cp.split('/')[1] not in {m for m, _, _ in models}:
                failed_model |= {m for m, _, _ in models}
            else:
                failed_model.add(label)

    n_bad = sum(st == 'FAILED' for _, _, st, _ in summary)
    log(f'END total {fmt(time.time() - t_all)} | {sum(st == "OK" for _, _, st, _ in summary)} OK, '
        f'{n_bad} FAILED | logs: {log_dir}')
    lines = ['', 'SUMMARY', f'{"model":12s} {"stage":6s} {"status":8s} duration']
    lines += [f'{m:12s} {s:6s} {st:8s} {d}' for m, s, st, d in summary]
    print('\n'.join(lines))
    run_log.write('\n'.join(lines) + '\n')
    run_log.close()
    for m, cp, cfg in models:
        out = cfg['machines'][pc_id]['paths']['output_path']
        out_p = Path(out) if Path(out).is_absolute() else root / out
        if out_p.exists():
            res = {s: st for lab, s, st, _ in summary if lab == m}
            (out_p / 'execution_log.yaml').write_text(yaml.dump(
                {'experiment': cfg['experiment']['name'], 'config_path': cp, 'runner': 'runners/pip/run_pip.py',
                 'log_dir': str(log_dir), 'results': res}, default_flow_style=False))
    sys.exit(1 if n_bad else 0)


if __name__ == '__main__':
    main()
