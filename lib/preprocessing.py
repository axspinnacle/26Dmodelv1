"""Stage 02 conditioning, shared with 08 scoring."""
import pandas as pd
import numpy as np


def apply_type_conversions(data, type_conversions_path, verbose=True):
    """Stage 02 type conversions: text columns listed as 'numeric' -> pd.to_numeric(errors='coerce')."""
    import os
    if not type_conversions_path or not os.path.exists(type_conversions_path):
        return data
    conversions = pd.read_csv(type_conversions_path)
    done = []
    for _, row in conversions.iterrows():
        col = row['column_name']
        if col in data.columns and row['target_dtype'] == 'numeric':
            data[col] = pd.to_numeric(data[col], errors='coerce')
            done.append(col)
    if verbose:
        print(f"  Type conversions applied: {len(done)} columns")
    return data


def apply_state_filter(data, cfg, verbose=True):
    """Keep rows by state (config 'data_filter': state_column + states_include or states_exclude).

    No 'data_filter' section = no change. Used by stage 01 and 08 scoring so both see the same states.
    """
    flt = cfg.get('data_filter') or {}
    inc, exc = flt.get('states_include'), flt.get('states_exclude')
    if not inc and not exc:
        return data
    if inc and exc:
        raise ValueError("data_filter: give states_include or states_exclude, not both")
    st = data[flt.get('state_column', 'st_raw')].astype('string').str.strip().str.upper()
    if inc:
        keep = st.isin([s.upper() for s in inc]).fillna(False).to_numpy(bool)
    else:
        keep = (~st.isin([s.upper() for s in exc])).fillna(True).to_numpy(bool)
    if verbose:
        rule = f"include {inc}" if inc else f"exclude {exc}"
        print(f"  State filter ({rule}): {len(data):,} -> {int(keep.sum()):,} rows")
    out = data.loc[keep]
    # A plain row-number index is renumbered so parquet does not save it as a column
    return out.reset_index(drop=True) if isinstance(data.index, pd.RangeIndex) else out


def impute_from_defaults(data, cfg, verbose=True):
    """Fill missing values from a state x vehicle_type defaults table (config 'imputation' section).

    Only NaN is filled; real values are kept. States not in the table get the median of the
    vehicle type's values across states. Optional {col}_missing_ind flag (1 = was missing).
    """
    imp = cfg.get('imputation') or {}
    cols = {c: v for c, v in (imp.get('columns') or {}).items() if c in data.columns}
    if not cols:
        return data
    vt = str(cfg['experiment']['vehicle_type']).upper()
    st_col = imp.get('state_column', 'st_raw')
    table = pd.read_csv(imp['defaults_file'])
    table = table[table['vehicle_type'].astype(str).str.upper() == vt].set_index('state')
    if table.empty:
        raise ValueError(f"No rows for vehicle_type={vt} in {imp['defaults_file']}")
    state = data[st_col].astype('string').str.strip().str.upper()
    for col, src in cols.items():
        miss = data[col].isna()
        if imp.get('add_missing_flag', False):
            data[f'{col}_missing_ind'] = miss.astype('int8')
        fill = state[miss].map(table[src]).astype('float64').fillna(float(table[src].median()))
        data.loc[miss, col] = fill.to_numpy()
        if verbose:
            print(f"  Imputed {col}: {int(miss.sum()):,} missing -> {src} by {st_col} ({vt})")
    return data


def blank_when_present(data, cfg, verbose=True):
    """Set a column to NaN on rows where another column has a value (config imputation.blank_when_present).

    blank_when_present: {target: source} - target becomes NaN where source is non-null and non-zero.
    Runs after defaults imputation, so blanked rows end as 0 in condition_data.
    e.g. {amc_modeled_annual_mileage_raw: amc_annual_mileage_estimate_raw}: MAM only where AME is missing.
    """
    pairs = (cfg.get('imputation') or {}).get('blank_when_present') or {}
    for target, source in pairs.items():
        if target not in data.columns or source not in data.columns:
            raise KeyError(f"blank_when_present: {target} or {source} not in data")
        src = pd.to_numeric(data[source], errors='coerce')
        present = (src.notna() & (src != 0)).to_numpy()
        data.loc[present, target] = np.nan
        if verbose:
            print(f"  Blanked {target} where {source} is present: {int(present.sum()):,} of {len(data):,} rows")
    return data


def condition_data(df, cfg, type_conversions_path=None, copy=True):
    """Stage 02 conditioning, also used by 08 scoring so both match.

    Order: type conversions, defaults imputation, blank_when_present, then remaining numeric NaN -> 0.
    type_conversions_path: {config_path}/type_conversions.csv (scoring must pass it).
    """
    data = df.copy() if copy else df

    data = apply_type_conversions(data, type_conversions_path)
    data = impute_from_defaults(data, cfg)
    data = blank_when_present(data, cfg)

    # Fill missing values in numeric columns with 0
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if data[col].isnull().any():
            data[col] = data[col].fillna(0)
    
    return data


def load_and_condition(file_path, cfg, folds=None):
    """Read a parquet file, optionally keep some folds, and condition it."""
    df = pd.read_parquet(file_path)
    
    if folds and 'fold' in df.columns:
        df = df[df['fold'].isin(folds)]
    
    return condition_data(df, cfg)