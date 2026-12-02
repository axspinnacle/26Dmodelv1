#!/usr/bin/env python
"""Build templates/pip/*.ipynb (PIP all-vehicle pipeline).

  04bx_combine.ipynb  new stage: stack source 04b splits + write combined lookups (lib/pip_combine.py)
  08_scoring.ipynb    copy of templates/08_scoring.ipynb with two cells swapped:
                        "# Load data based on source type"       -> pip_combine.load_holdout()
                        "# Preserve target and exposure before"   -> no-op (holdout already conditioned per vehicle)

Rerun after changing templates/08_scoring.ipynb so the PIP copy picks up the change:
  python tools/build_pip_templates.py
"""
import copy
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'templates' / 'pip'

SETUP = '''import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'lib'))
from utils import setup_notebook_environment
project_root = setup_notebook_environment()
import pip_combine as pc'''


def code(src, tags=None):
    c = nbformat.v4.new_code_cell(src)
    if tags:
        c.metadata['tags'] = tags
    return c


def build_04bx():
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_markdown_cell(
            '# 04bx: PIP combine (all vehicles)\n\n'
            'Stacks the source models\' 04b train/test splits (config `pip_combine.sources`), adds `vehicle_type`, '
            'keeps this model\'s states, and writes the combined lookup files used by 04c, 08, 08b and 09.\n\n'
            '**Inputs:** `<source output>/data/04b_{train,test}.parquet`, source master/aux/control files\n\n'
            '**Outputs:** `data/04b_{train,test}.parquet`, `combined/pip_{master,aux,ctl}_lookup.parquet`'),
        code('config_path = "config/pip_mi/v4c"', tags=['parameters']),
        code(SETUP + '\nprint("Stage 04bx: PIP combine")'),
        code('cfg = pc.load_cfg(config_path)\n'
             'pcfg = pc.pip_cfg(cfg)\n'
             'print(f"Model:   {cfg[\'experiment\'][\'name\']}")\n'
             'print(f"Output:  {pc.paths(cfg)[\'output_path\']}")\n'
             'print(f"States:  include {pcfg.get(\'states_include\')} / exclude {pcfg.get(\'states_exclude\')}")\n'
             'for sp, scfg, veh in pc.sources(cfg):\n'
             '    print(f"  {veh:5s} {sp} -> {pc.paths(scfg)[\'output_path\']}")\n'
             'pc.check_folds(cfg)\n'
             'pc.check_encoding(config_path, cfg)'),
        code('# Stack source 04b splits\n'
             'counts = pc.stack_04b(config_path)\n'
             'import pandas as pd\n'
             'summary = pd.DataFrame(counts)\n'
             'summary.loc["total"] = summary.sum()\n'
             'print(summary.to_string())'),
        code('# Combined lookups (key -> st_raw/companyid/vehicle_type, fold/Dep_factor, GLM prediction)\n'
             'pc.build_lookups(config_path)'),
        code('print("Stage 04bx done")'),
    ]
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    return nb


LOAD_CELL = '''# Load data (PIP all vehicles): each source's holdout rebuilt like its 01 + 02,
# vehicle_type added, this model's states kept, then stacked. See lib/pip_combine.py.
print(f'\\nLoading data...')
if score_cfg['source'] != 'master':
    raise ValueError("PIP combined scoring supports source: master only")
import pip_combine as pc
df = pc.load_holdout(config_path, score_cfg)
fold_col = cfg['data']['fold_column']
print(f"  Fold distribution: {df[fold_col].value_counts().sort_index().to_dict()}")
print(f"  Vehicles: {df[pc.VEHICLE_COL].value_counts().to_dict()}")
print(f'\\nData loaded: {df.shape}')

# Save target and exposure for metrics (if available)
target_values = None
exposure_values = None
if score_cfg.get('has_target', False):
    target = cfg['experiment']['target']
    exposure = cfg['experiment']['exposure']
    if target in df.columns:
        target_values = df[target].copy()
        print(f'  Saved target for metrics: {target}')
    if exposure in df.columns:
        exposure_values = df[exposure].copy()
        print(f'  Saved exposure for metrics: {exposure}')'''

CONDITION_CELL = '''# Conditioning already done per vehicle in pip_combine.load_holdout
# (each source's type conversions + state x vehicle imputation, target/exposure kept).
print(f'\\nConditioning: done per vehicle while loading. Shape: {df.shape}')'''

SWAPS = {'# Load data based on source type': LOAD_CELL,
         '# Preserve target and exposure before conditioning': CONDITION_CELL}


def build_08():
    nb = nbformat.read(ROOT / 'templates' / '08_scoring.ipynb', as_version=4)
    nb = copy.deepcopy(nb)
    done = set()
    for c in nb.cells:
        if c.cell_type != 'code':
            continue
        for head, new in SWAPS.items():
            if c.source.lstrip().startswith(head):
                c.source = new
                c.outputs, c.execution_count = [], None
                done.add(head)
        if 'parameters' in c.metadata.get('tags', []):
            c.source = c.source.replace("config/car_coll/v1", "config/pip_mi/v4c")
    missing = set(SWAPS) - done
    if missing:
        sys.exit(f'ERROR: templates/08_scoring.ipynb no longer has cells starting with {sorted(missing)} - update SWAPS')
    first = nb.cells[0]
    if first.cell_type == 'markdown':
        first.source += ('\n\n**PIP all vehicles** (generated by tools/build_pip_templates.py - do not edit by hand): '
                         'holdout is rebuilt per source vehicle and stacked (lib/pip_combine.py).')
    return nb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, nb in (('04bx_combine.ipynb', build_04bx()), ('08_scoring.ipynb', build_08())):
        nbformat.validate(nb)
        nbformat.write(nb, OUT / name)
        print(f'Wrote {OUT / name}')


if __name__ == '__main__':
    main()
