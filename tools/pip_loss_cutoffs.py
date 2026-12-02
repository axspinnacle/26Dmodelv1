#!/usr/bin/env python
"""Large-loss table for a PIP combined model: claims above each cutoff, all folds (raw source files).

Supports choosing experiment.loss_cap. Writes to <output_path>/results/:
  loss_cutoffs.csv           one row per cutoff (count above, per fold, % loss removed, excess factor)
  loss_cutoffs_by_fold.csv   count above each cutoff by fold
  loss_cutoffs.png           count above each cutoff (bars) + size histogram of large claims

Usage (project root):
  python tools/pip_loss_cutoffs.py config/pip_mi/v4c [--cutoffs 100000 125000 ...]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'lib'))
os.chdir(ROOT)
import pip_combine as pc  # noqa: E402

DEFAULT_CUTOFFS = [50e3, 100e3, 125e3, 150e3, 200e3, 250e3, 500e3, 750e3, 1e6, 1.5e6, 2e6, 3e6]


def load_losses(config_path):
    """One row per key in this model's states: vehicle, fold, exposure (floored), loss = pp * exposure."""
    cfg = pc.load_cfg(config_path)
    exp = cfg['experiment']
    tgt, ee_col, floor = exp['target'], exp['exposure'], exp.get('exposure_floor') or 0
    st_col = pc.pip_cfg(cfg).get('state_column', 'st_raw')
    parts = []
    for sp, scfg, veh in pc.sources(cfg):
        p, d = pc.paths(scfg), scfg['data']
        key = d['join_key']
        m = pc._read(f"{p['master_data_path']}/{d['master_file']}", [key, st_col, ee_col])
        m = m[pc.state_mask(m, cfg)].drop_duplicates(key)
        a = pc._read(f"{p['aux_data_path']}/{d['aux_file']}", [key, tgt, d['fold_column']], key, m[key].to_numpy())
        a = a.rename(columns={d['fold_column']: 'fold'})
        df = m[[key, ee_col]].merge(a, on=key, how='inner')
        df = df[df[ee_col] > 0]
        ee = np.maximum(df[ee_col].astype(float), floor)
        parts.append(pd.DataFrame({'vehicle': veh, 'fold': df['fold'].to_numpy(), 'exposure': ee.to_numpy(),
                                   'loss': (df[tgt].astype(float) * ee).to_numpy()}))
        print(f'  {veh:5s}: {len(df):>10,} rows, {(parts[-1].loss > 0).sum():>6,} claims')
    return cfg, pd.concat(parts, ignore_index=True)


def table(df, cutoffs, current_cap=None):
    loss, exp = df['loss'], df['exposure'].sum()
    total, n_folds = loss.sum(), df['fold'].nunique()
    rows = []
    for c in cutoffs:
        above = loss > c
        capped = loss.clip(upper=c).sum()
        per_fold = df[above].groupby('fold').size().reindex(sorted(df['fold'].unique()), fill_value=0)
        rows.append({
            'cutoff': int(c),
            'claims_above': int(above.sum()),
            'per_fold_avg': above.sum() / n_folds,
            'per_fold_min': int(per_fold.min()),
            'per_fold_max': int(per_fold.max()),
            'per_1M_exposure': above.sum() / exp * 1e6,
            'pct_of_claims': 100 * above.sum() / (loss > 0).sum(),
            'pct_loss_removed': 100 * (total - capped) / total,
            'capped_loss_per_exposure': capped / exp,
            'excess_factor_to_uncapped': total / capped,
            'current_cap': current_cap is not None and int(c) == int(current_cap),
        })
    return pd.DataFrame(rows)


def by_fold(df, cutoffs):
    out = {f'>{int(c / 1e3)}k': df[df['loss'] > c].groupby('fold').size() for c in cutoffs}
    t = pd.DataFrame(out).reindex(sorted(df['fold'].unique())).fillna(0).astype(int)
    t.insert(0, 'exposure', df.groupby('fold')['exposure'].sum().round(0))
    t.insert(1, 'claims', df[df['loss'] > 0].groupby('fold').size())
    return t


def plot(df, t, cap, name, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    labels = [f'{c / 1e6:g}M' if c >= 1e6 else f'{c / 1e3:g}k' for c in t['cutoff']]
    colors = ['#d62728' if c == cap else '#1f77b4' for c in t['cutoff']]
    bars = ax1.bar(labels, t['claims_above'], color=colors)
    for b, n, pct in zip(bars, t['claims_above'], t['pct_loss_removed']):
        ax1.annotate(f'{n:,}\n{pct:.0f}% loss', (b.get_x() + b.get_width() / 2, b.get_height()),
                     ha='center', va='bottom', fontsize=8)
    ax1.set_yscale('log')
    ax1.set_ylim(top=t['claims_above'].max() * 4)
    ax1.set_xlabel('Cutoff')
    ax1.set_ylabel('Claims above cutoff (log scale)')
    ax1.set_title(f'{name}: claims above each cutoff, all folds\n(label: count and % of loss above cutoff; red = cap)')

    big = df.loc[df['loss'] > 50e3, 'loss'] / 1e3
    edges = np.arange(50, max(big.max(), 500) + 25, 25)
    ax2.hist(big, bins=edges, color='#1f77b4')
    ax2.set_yscale('log')
    if cap:
        ax2.axvline(cap / 1e3, color='#d62728', ls='--', label=f'cap {cap / 1e3:g}k')
        ax2.legend()
    ax2.set_xlabel('Claim size ($k, bins of 25k)')
    ax2.set_ylabel('Number of claims (log scale)')
    ax2.set_title(f'{name}: size of claims above $50k, all folds (n={len(big):,})')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config_path')
    ap.add_argument('--cutoffs', nargs='+', type=float, default=DEFAULT_CUTOFFS)
    a = ap.parse_args()
    cfg, df = load_losses(a.config_path)
    cap = cfg['experiment'].get('loss_cap')
    cutoffs = sorted(set(a.cutoffs) | ({float(cap)} if cap else set()))
    out = Path(pc.paths(cfg)['output_path']) / 'results'
    out.mkdir(parents=True, exist_ok=True)
    t, f = table(df, cutoffs, cap), by_fold(df, cutoffs)
    t.to_csv(out / 'loss_cutoffs.csv', index=False)
    f.to_csv(out / 'loss_cutoffs_by_fold.csv')
    plot(df, t, cap, cfg['experiment']['name'], out / 'loss_cutoffs.png')
    pos = df.loc[df['loss'] > 0, 'loss']
    print(f"\n{cfg['experiment']['name']}: {len(df):,} rows, exposure {df['exposure'].sum():,.0f}, "
          f"{len(pos):,} claims, loss {pos.sum() / 1e6:,.1f}M, largest {pos.max():,.0f}, folds {sorted(df['fold'].unique())}")
    show = t.drop(columns='current_cap').copy()
    print(show.to_string(index=False, float_format='{:,.2f}'.format))
    print('\nClaims above cutoff by fold:')
    print(f.to_string())
    print(f'\nWrote {out}/loss_cutoffs.csv, loss_cutoffs_by_fold.csv, loss_cutoffs.png')


if __name__ == '__main__':
    main()
