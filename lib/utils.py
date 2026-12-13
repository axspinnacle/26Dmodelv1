"""
Utility functions for GBMFirst project.
"""
import yaml
import os
from pathlib import Path


def get_project_root() -> Path:
    """Find project root by searching up for current.pc file. Usage: root = get_project_root()"""
    current = Path.cwd()
    
    for directory in [current] + list(current.parents):
        if (directory / 'current.pc').exists():
            return directory
    
    raise FileNotFoundError(
        "Could not find project root. No current.pc file found in current directory or parents."
    )


def get_machine_id() -> int:
    """Read machine ID from current.pc file (returns 1-4). Usage: pc_id = get_machine_id()"""
    root = get_project_root()
    with open(root / 'current.pc') as f:
        return int(f.read().strip())


def setup_notebook_environment():
    """Setup notebook: detect root, cd to it, return path. Usage: root = setup_notebook_environment()"""
    project_root = get_project_root()
    os.chdir(project_root)
    return project_root


def get_machine_config(config_path: str) -> dict:
    """Get machine-specific config from current.pc file. Usage: cfg = get_machine_config('config/car_coll/v1/config.yaml')"""
    config_file = Path(config_path)
    project_root = config_file.parent
    while not (project_root / 'current.pc').exists() and project_root != project_root.parent:
        project_root = project_root.parent
    
    pc_file = project_root / 'current.pc'
    if not pc_file.exists():
        raise FileNotFoundError(
            f"current.pc file not found. Create a current.pc file in the project root with a number (1-4)."
        )
    
    with open(pc_file, 'r') as f:
        pc_num = f.read().strip()
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    pc_key = f'PC{pc_num}'
    if pc_key not in config.get('machines', {}):
        raise ValueError(f"Machine '{pc_key}' not found in config. Available: {list(config['machines'].keys())}")
    
    return config['machines'][pc_key]


def seed_best_params(config_path: str, output_base: str):
    """Copy the config's 05b_best_params.yaml into results/ if 05b left none there.

    Returns 'config_default' (same content as the config file), '05b', or None if neither exists.
    """
    import shutil
    src = Path(config_path) / '05b_best_params.yaml'
    dst = Path(output_base) / 'results' / '05b_best_params.yaml'
    # hyperparameter_optimization.best_params_from: another version's config folder (e.g. config/car_coll/v5):
    # use that run's tuned results/05b_best_params.yaml (on this machine) instead of the config default.
    cfg = yaml.safe_load((Path(config_path) / 'config.yaml').read_text())
    from_cfg = (cfg.get('hyperparameter_optimization') or {}).get('best_params_from')
    if from_cfg:
        pc_id = f"PC{Path('current.pc').read_text().strip()}"
        other = yaml.safe_load((Path(from_cfg) / 'config.yaml').read_text())
        src = Path(other['machines'][pc_id]['paths']['output_path']) / 'results' / '05b_best_params.yaml'
        if not src.exists():
            raise FileNotFoundError(f"best_params_from={from_cfg}: {src} not found (run its 05b first)")
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
            print(f"Best params: copied {src} -> {dst}")
        same = yaml.safe_load(src.read_text()) == yaml.safe_load(dst.read_text())
        source = f'tuned_{Path(from_cfg).name}' if same else '05b'
        print(f"Best params: {dst} (source: {source})")
        return source
    if not dst.exists():
        if not src.exists():
            print(f"Best params: none in {src} or {dst} (stage 05b must run)")
            return None
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
        print(f"Best params: copied {src} -> {dst}")
    same = src.exists() and yaml.safe_load(src.read_text()) == yaml.safe_load(dst.read_text())
    source = 'config_default' if same else '05b'
    print(f"Best params: {dst} (source: {source})")
    return source


def aux_feature_columns(cfg, config_path, master_columns, aux_columns):
    """Columns 01 takes from the aux file (in aux and master, not in the load list).

    Scoring must take them from aux too - e.g. cef_est_curr_mi_grp_imps differs between the two files on ~34% of rows.
    """
    import pandas as pd
    join_key = cfg['data']['join_key']
    load_file = cfg['data'].get('columns_to_load_file')
    path = Path(config_path) / load_file if load_file else None
    if path is None or not path.exists():
        return []           # 01 loaded all master columns -> master wins
    loaded = set(pd.read_csv(path, comment='#')['column_name'])
    return [c for c in aux_columns if c in set(master_columns) and c not in loaded and c != join_key]


PARQUET_COMPRESSION = 'zstd'
PARQUET_LEVEL = 3


def save_parquet(df, path, **kwargs):
    """Write parquet with zstd level 3 (~25% smaller than snappy, same read speed).
    Usage: save_parquet(df, f'{output_base}/data/02_conditioned.parquet')"""
    kwargs.setdefault('compression', PARQUET_COMPRESSION)
    if kwargs['compression'] == 'zstd':
        kwargs.setdefault('compression_level', PARQUET_LEVEL)
    df.to_parquet(path, **kwargs)


def downcast_frame(df, verbose=True):
    """Floats -> float32 and ints -> smallest int type, in place. Text/bool/dates untouched."""
    import numpy as np
    import pandas as pd
    before = df.memory_usage(deep=False).sum()
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_float_dtype(s) and s.dtype != np.float32:
            df[col] = s.astype(np.float32)
        elif pd.api.types.is_integer_dtype(s) and not pd.api.types.is_bool_dtype(s):
            if s.isna().any():          # nullable Int with NA -> keep NaN via float32
                df[col] = s.astype(np.float32)
            else:
                df[col] = pd.to_numeric(s, downcast='integer')
    if verbose:
        after = df.memory_usage(deep=False).sum()
        print(f"  Downcast numeric columns: {before/1e9:.2f} GB -> {after/1e9:.2f} GB in memory")
    return df


def load_config(config_path: str) -> dict:
    """Load full config + add current machine paths. Usage: cfg = load_config('config/car_coll/v1/config.yaml')"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    machine_config = get_machine_config(config_path)
    config['machine'] = machine_config
    
    # Machine paths override common paths
    if 'paths' in machine_config and 'paths' in config:
        merged_paths = config['paths'].copy()
        for key, value in machine_config['paths'].items():
            if value is not None:  # Only override if machine path is not null
                merged_paths[key] = value
        config['paths'] = merged_paths
    elif 'paths' in machine_config:
        config['paths'] = machine_config['paths']
    
    return config


def get_data_root(config_path: str = 'config/car_coll/v1/config.yaml') -> str:
    """Get data_root for current machine. Usage: data_root = get_data_root()"""
    config = load_config(config_path)
    data_root = config['paths']['data_root']
    
    if data_root is None:
        pc_num = get_machine_id()
        raise ValueError(
            f"data_root not configured for PC{pc_num}. "
            f"Please edit {config_path} and set machines.PC{pc_num}.paths.data_root"
        )
    
    return data_root


def plot_learning_curve(history_df, output_path, metric='rmse'):
    """Plot train/test learning curve. Usage: plot_learning_curve(df, 'path.png', 'tweedie-nloglik')"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    # Find train/test columns dynamically
    train_col = [c for c in history_df.columns if c.startswith('train_')][0]
    test_col = [c for c in history_df.columns if c.startswith('test_')][0]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history_df['iteration'], history_df[train_col], label='Train', color='blue', linewidth=2)
    ax.plot(history_df['iteration'], history_df[test_col], label='Test', color='orange', linewidth=2)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel(metric.upper(), fontsize=12)
    ax.set_title(f'XGBoost Learning Curve ({metric})', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    fig.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    
    return output_path


def combine_source_columns(cfg):
    """Source columns needed to build combined target/exposure ([] if no experiment.combine block)."""
    comb = cfg.get('experiment', {}).get('combine') or {}
    return list(comb.get('target', [])) + list(comb.get('exposure', []))


def add_combined_columns(df, cfg, verbose=True):
    """Build combined target/exposure when config has experiment.combine (e.g. BI+PD). No-op otherwise.

    exposure = max(ee_1, ee_2), target = (pp_1*ee_1 + pp_2*ee_2) / exposure (0 when exposure is 0).
    """
    import numpy as np
    comb = cfg.get('experiment', {}).get('combine')
    if not comb:
        return df
    pp_cols, ee_cols = list(comb['target']), list(comb['exposure'])
    if len(pp_cols) != len(ee_cols):
        raise ValueError(f"experiment.combine: target {pp_cols} and exposure {ee_cols} must have the same length")
    missing = [c for c in pp_cols + ee_cols if c not in df.columns]
    if missing:
        if verbose:
            print(f"  [combine] Skipped - missing source columns: {missing}")
        return df
    target_col, exposure_col = cfg['experiment']['target'], cfg['experiment']['exposure']
    ee = np.maximum.reduce([df[c].fillna(0).to_numpy(dtype=float) for c in ee_cols])
    loss = sum(df[p].fillna(0).to_numpy(dtype=float) * df[e].fillna(0).to_numpy(dtype=float)
               for p, e in zip(pp_cols, ee_cols))
    pp = np.divide(loss, ee, out=np.zeros_like(loss), where=ee > 0)
    df[exposure_col] = ee
    df[target_col] = pp
    if verbose:
        print(f"  [combine] {target_col} = sum(pp*ee) / {exposure_col}, {exposure_col} = max({', '.join(ee_cols)})")
        print(f"  [combine] Rows: {len(df):,}, total loss: {loss.sum():,.0f}, mean {target_col}: {pp.mean():.4f}")
    return df


def validate_critical_columns(df, cfg, stage_name, check_nulls=True):
    """Validate critical columns exist and optionally check for nulls. Usage: validate_critical_columns(df, cfg, 'Stage 01')"""
    critical = [
        cfg['data']['join_key'],
        cfg['data']['fold_column'],
        cfg['experiment']['target'],
        cfg['experiment']['exposure']
    ]
    
    missing = [c for c in critical if c not in df.columns]
    if missing:
        raise ValueError(f"[{stage_name}] Missing critical columns: {missing}")
    
    if check_nulls:
        for col in critical:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                null_pct = null_count / len(df) * 100
                print(f"[{stage_name}] WARNING: {col} has {null_count:,} nulls ({null_pct:.1f}%)")
    
    print(f"[{stage_name}] [OK] Critical columns validated: {', '.join(critical)}")
    return True
