"""PIP all-vehicle models: stack car/suv/truck/van PIP data, split by state (e.g. Michigan vs rest).

Used only by templates/pip/* and runners/pip/run_pip.py. Existing models never call it.

Config section (config/pip_<name>/<version>/config.yaml):
    pip_combine:
      sources: [config/car_pip/v4, config/suv_pip/v4, config/truck_pip/v4, config/van_pip/v4]
      state_column: st_raw
      states_include: [MI]        # Michigan model
      # states_exclude: [MI]      # all states except Michigan

Flow:
  sources run standard 01-04b  ->  04bx: stack_04b() + build_lookups()  ->  standard 04c-07
  ->  pip/08: load_holdout()  ->  standard 08b, 09a-d

build_lookups() writes small combined files to {output_path}/combined, and the config points
master_data_path / aux_data_path / master_file / aux_file / control_model_file at them.
That is all the standard 04c, 08b and 09 stages read from the raw files (GLM prediction,
Dep_factor, st_raw, companyid), so they run unchanged.
"""

import gc
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import yaml

LOOKUP_MASTER = 'pip_master_lookup.parquet'   # key, st_raw, companyid, vehicle_type
LOOKUP_AUX = 'pip_aux_lookup.parquet'         # key, fold, Dep_factor
LOOKUP_CTL = 'pip_ctl_lookup.parquet'         # key, GLM prediction column
VEHICLE_COL = 'vehicle_type'


# config

def pc_id():
    return f"PC{open('current.pc').read().strip()}"


def load_cfg(config_path):
    with open(f'{config_path}/config.yaml') as f:
        return yaml.safe_load(f)


def paths(cfg):
    return cfg['machines'][pc_id()]['paths']


def pip_cfg(cfg):
    pc = cfg.get('pip_combine')
    if not pc or not pc.get('sources'):
        raise ValueError('config has no pip_combine.sources - not a PIP combined model')
    if bool(pc.get('states_include')) == bool(pc.get('states_exclude')):
        raise ValueError('pip_combine: set exactly one of states_include / states_exclude')
    return pc


def sources(cfg):
    """[(source config path, source cfg, vehicle label)] in config order."""
    out = []
    for sp in pip_cfg(cfg)['sources']:
        scfg = load_cfg(sp)
        out.append((sp, scfg, str(scfg['experiment']['vehicle_type']).upper()))
    return out


def state_mask(df, cfg):
    """True for rows in this model's states (st_raw stripped, upper case)."""
    pc = pip_cfg(cfg)
    col = pc.get('state_column', 'st_raw')
    st = df[col].astype('string').str.strip().str.upper()
    if pc.get('states_include'):
        return st.isin([s.upper() for s in pc['states_include']]).fillna(False).to_numpy(bool)
    return (~st.isin([s.upper() for s in pc['states_exclude']])).fillna(True).to_numpy(bool)


def check_folds(cfg):
    """Sources must have been split with the same train/test folds as this model."""
    mode = cfg['run_mode']
    want = (sorted(cfg[mode]['train_folds']), sorted(cfg[mode]['test_folds']))
    for sp, scfg, _ in sources(cfg):
        sm = scfg['run_mode']
        got = (sorted(scfg[sm]['train_folds']), sorted(scfg[sm]['test_folds']))
        if got != want:
            raise ValueError(f'{sp}: run_mode {sm} folds train/test {got} != this model ({mode}) {want}. '
                             f'Set the same run_mode folds and rerun the source 01-04b.')
    print(f'  Folds OK: train {want[0]}, test {want[1]} (run_mode {mode}) in all sources')


def check_encoding(config_path, cfg):
    """Sources' encoding rules must match this model's master_feature_encoding.csv (except vehicle_type)."""
    rel = 'config_generated/master_feature_encoding.csv'
    mine = pd.read_csv(f'{config_path}/{rel}')
    if VEHICLE_COL not in set(mine['column_name']):
        raise ValueError(f'{config_path}/{rel} has no {VEHICLE_COL} row (needed to one-hot encode it)')
    mine = dict(zip(mine['column_name'], mine['encoding'].astype(str)))
    for sp, _, _ in sources(cfg):
        theirs = pd.read_csv(f'{sp}/{rel}')
        theirs = dict(zip(theirs['column_name'], theirs['encoding'].astype(str)))
        diff = sorted(c for c in set(mine) | set(theirs) if c != VEHICLE_COL and mine.get(c) != theirs.get(c))
        if diff:
            print(f'  [WARN] {sp}: encoding differs from this model for {len(diff)} columns: {diff[:10]}')
    print(f'  Encoding rules checked against {len(sources(cfg))} sources')


# 04bx: stack source 04b splits

def stack_04b(config_path, drop_prefixes=('pca_',)):
    """Stack source data/04b_{train,test}.parquet, add vehicle_type, keep this model's states.

    Writes {output}/data/04b_train.parquet and 04b_test.parquet (index = join key, as 04b does).
    Returns {split: rows by vehicle}.
    """
    from utils import save_parquet
    cfg = load_cfg(config_path)
    out = paths(cfg)['output_path']
    os.makedirs(f'{out}/data', exist_ok=True)
    srcs = sources(cfg)
    counts = {}
    for split in ('train', 'test'):
        parts, cols = [], None
        counts[split] = {}
        for sp, scfg, veh in srcs:
            f = f"{paths(scfg)['output_path']}/data/04b_{split}.parquet"
            if not os.path.exists(f):
                raise FileNotFoundError(f'{f} missing - run 01-04b for {sp} first')
            names = pq.read_schema(f).names
            keep = [c for c in names if not c.startswith(drop_prefixes)]
            d = pd.read_parquet(f, columns=keep)
            n_all = len(d)
            d = d[state_mask(d, cfg)]
            d[VEHICLE_COL] = veh
            counts[split][veh] = len(d)
            print(f'  {split} {veh:5s}: {n_all:>11,} rows -> {len(d):>11,} in states')
            cols = list(d.columns) if cols is None else cols
            if set(d.columns) != set(cols):
                a, b = set(cols) - set(d.columns), set(d.columns) - set(cols)
                print(f'  [WARN] {veh}: columns differ from first source (missing {sorted(a)[:10]}, extra {sorted(b)[:10]})')
            parts.append(d)
        data = pd.concat(parts, axis=0, join='outer')
        del parts
        gc.collect()
        if not data.index.is_unique:
            raise ValueError(f'{split}: duplicate {data.index.name} across vehicles')
        save_parquet(data, f'{out}/data/04b_{split}.parquet')
        print(f'  Saved {out}/data/04b_{split}.parquet: {data.shape}')
        del data
        gc.collect()
    return counts


# 04bx: combined lookup files for 04c / 08 / 08b / 09

def _read(path, cols, key=None, keys=None):
    """Read columns from parquet, optionally only rows whose key is in keys (stream-filtered)."""
    flt = ds.field(key).isin(pa_array(keys)) if keys is not None else None
    return ds.dataset(str(path)).to_table(columns=cols, filter=flt).to_pandas()


def pa_array(values):
    import pyarrow as pa
    return pa.array(np.asarray(values, dtype=object))


def build_lookups(config_path):
    """Write combined master / aux / control lookups (this model's states only) to the config's lookup folder."""
    from utils import save_parquet
    cfg = load_cfg(config_path)
    key = cfg['data']['join_key']
    lk = paths(cfg)['master_data_path']
    if paths(cfg)['aux_data_path'] != lk:
        raise ValueError('master_data_path and aux_data_path must both point at the lookup folder')
    os.makedirs(lk, exist_ok=True)
    glm_col = cfg['model']['glm_prediction_column']
    st_col = pip_cfg(cfg).get('state_column', 'st_raw')
    m_parts, a_parts, c_parts = [], [], []
    for sp, scfg, veh in sources(cfg):
        p, d = paths(scfg), scfg['data']
        m = _read(f"{p['master_data_path']}/{d['master_file']}", [key, st_col, 'companyid'])
        m = m[state_mask(m, cfg)].drop_duplicates(key)
        m[VEHICLE_COL] = veh
        keys = m[key].to_numpy()
        a = _read(f"{p['aux_data_path']}/{d['aux_file']}", [key, d['fold_column'], 'Dep_factor'], key, keys)
        c = _read(f"{p['aux_data_path']}/{d['control_model_file']}", [key, glm_col], key, keys)
        print(f'  {veh:5s}: master {len(m):>11,}  aux {len(a):>11,}  control {len(c):>11,}')
        m_parts.append(m), a_parts.append(a), c_parts.append(c)
    for parts, name in ((m_parts, LOOKUP_MASTER), (a_parts, LOOKUP_AUX), (c_parts, LOOKUP_CTL)):
        t = pd.concat(parts, ignore_index=True)
        if t[key].duplicated().any():
            raise ValueError(f'{name}: duplicate {key} across vehicles')
        save_parquet(t, f'{lk}/{name}', index=False)
        print(f'  Saved {lk}/{name}: {t.shape}')
    return lk


# pip/08: holdout rebuilt per vehicle exactly like 01 + 02

def _assemble_source(sp, scfg, folds):
    """Stage 01 for one source, restricted to `folds`: master (load-list columns) + aux, same join rules."""
    from utils import add_combined_columns
    p, d = paths(scfg), scfg['data']
    key, fold_col = d['join_key'], d['fold_column']
    aux_path = f"{p['aux_data_path']}/{d['aux_file']}"
    master_path = f"{p['master_data_path']}/{d['master_file']}"
    aux = ds.dataset(aux_path).to_table(filter=ds.field(fold_col).isin(folds)).to_pandas()
    load = d.get('columns_to_load_file')
    have = pq.read_schema(master_path).names
    if load and os.path.exists(f'{sp}/{load}'):
        want = pd.read_csv(f'{sp}/{load}', comment='#')['column_name'].tolist()
        cols = [c for c in dict.fromkeys(want + [key]) if c in have]
    else:
        cols = have
    master = _read(master_path, cols, key, aux[key].to_numpy())
    dup = [c for c in aux.columns if c in master.columns and c != key]   # master wins, as in 01
    df = master.merge(aux.drop(columns=dup), on=key, how=d['join_type'])
    del master, aux
    gc.collect()
    return add_combined_columns(df, scfg, verbose=False)


def _condition_source(df, sp, scfg):
    """Stage 02 for one source (its own type conversions + state x vehicle imputation), target/exposure kept."""
    from preprocessing import condition_data
    from utils import downcast_frame
    keep = [c for c in (scfg['experiment']['target'], scfg['experiment']['exposure']) if c in df.columns]
    saved = df[keep].copy()
    df = condition_data(df, scfg, type_conversions_path=f'{sp}/type_conversions.csv', copy=False)
    for c in keep:
        df[c] = saved[c]
    return downcast_frame(df, verbose=False).copy()   # 02 saves float32, so training saw float32; copy defragments


def load_holdout(config_path, score_cfg):
    """Holdout rows for this model: per source 01 (holdout folds) + 02, add vehicle_type, keep states, stack.

    Returned frame looks like standard 08's after loading + conditioning (join key as a column).
    """
    cfg = load_cfg(config_path)
    folds = list(score_cfg['folds'])
    parts = []
    for sp, scfg, veh in sources(cfg):
        df = _assemble_source(sp, scfg, folds)
        n_all = len(df)
        df = df[state_mask(df, cfg)]
        df = _condition_source(df, sp, scfg)
        df[VEHICLE_COL] = veh
        print(f'  {veh:5s}: folds {folds} {n_all:>11,} rows -> {len(df):>11,} in states')
        parts.append(df)
        gc.collect()
    df = pd.concat(parts, axis=0, join='outer', ignore_index=True)
    key = cfg['data']['join_key']
    if df[key].duplicated().any():
        raise ValueError(f'holdout: duplicate {key} across vehicles')
    return df
