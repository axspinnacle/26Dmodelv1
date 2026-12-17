"""Zip the v7 run outputs needed for scoring checks on the server, to move them to the Mac.

Run on the server (PC2) from the project root:
    python tools/collect_v7_models.py
It writes one zip, output/v7_collect.zip (about 20 MB; output/ is git-ignored). Nothing is copied into
the code folder and nothing goes through git. Move the zip to the Mac, then from the project root:
    unzip -o output/v7_collect.zip
Files land in output/<model>/v7/ with the same subfolders as the server run.
Options: --sample-rows N (holdout sample size, default 5000), --plots, --notebooks, --zip PATH.

For each of the 16 models it reads output_path in config/<model>/v7/config.yaml for the chosen
machine and puts in the zip:

1. Model files: models/05c_model.json and models/04c_encoding_map.json.
2. Every small text output (csv, yaml, txt, json; under 1 MB) in results/ (including results/09/),
   reports/, scoring/ and config_generated/: metrics, best params, lift tables, feature importance
   (06/07a), residual tables (07b), Gini (08b), value/company/segment/state lift (09a-d), loss cutoffs.
3. results/v7_pred_summary.csv: row count, mean and percentiles of the prediction for the train,
   test and holdout sets (the prediction files themselves are 80-300 MB each and are not included).
4. scoring/holdout/predictions_sample.parquet: a fixed random sample (seed 7) of the holdout
   predictions: VIN, state, model inputs, GBM prediction and GLM prediction. Used to check the
   scoring notebooks against the pipeline VIN by VIN.
Plus output/v7_models_manifest.csv: size, sha256 and server source of every file.

Not included: data/, the full prediction/debug/SHAP parquets, encoders.pkl; plots/ and notebooks/
only with --plots / --notebooks.
"""
import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = [f"{kind}_{cov}" for kind in ("car", "suv", "truck", "van")
          for cov in ("comp", "coll", "liab", "pip")]
MODEL_FILES = ["models/05c_model.json", "models/04c_encoding_map.json"]
TEXT_FOLDERS = ["results", "reports", "scoring", "config_generated"]
TEXT_SUFFIXES = {".csv", ".yaml", ".yml", ".txt", ".json"}
MAX_TEXT_BYTES = 1_000_000
PRED_FILES = {
    "train": ("results/05c_predictions_train.parquet", "pred"),
    "test": ("results/05c_predictions_test.parquet", "pred"),
    "holdout": ("scoring/holdout/predictions.parquet", "prediction"),
}
HOLDOUT = "scoring/holdout/predictions.parquet"
SAMPLE = "scoring/holdout/predictions_sample.parquet"
PERCENTILES = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def files_to_copy(source_root, plots, notebooks):
    names = [name for name in MODEL_FILES if (source_root / name).is_file()]
    for folder in TEXT_FOLDERS:
        for path in sorted((source_root / folder).rglob("*")):
            if path.is_file() and path.suffix in TEXT_SUFFIXES and path.stat().st_size <= MAX_TEXT_BYTES:
                names.append(str(path.relative_to(source_root)))
    for flag, folder, pattern in ((plots, "plots", "*.png"), (notebooks, "notebooks", "*.ipynb")):
        if flag:
            names += [str(p.relative_to(source_root)) for p in sorted((source_root / folder).rglob(pattern))]
    return names


def prediction_summary(model, source_root):
    rows = []
    for split, (name, column) in PRED_FILES.items():
        path = source_root / name
        if not path.is_file():
            continue
        pred = pd.read_parquet(path, columns=[column])[column]
        row = {"model": model, "split": split, "rows": len(pred), "mean": pred.mean()}
        row.update({f"p{int(q * 100):02d}": pred.quantile(q) for q in PERCENTILES})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pc", default="PC2", help="machine block in config.yaml to read output_path from (default PC2)")
    parser.add_argument("--version", default="v7")
    parser.add_argument("--sample-rows", type=int, default=5000, help="holdout rows to sample per model (0 = none)")
    parser.add_argument("--plots", action="store_true", help="also include plots/*.png")
    parser.add_argument("--notebooks", action="store_true", help="also include the executed notebooks")
    parser.add_argument("--zip", type=Path, default=None,
                        help="zip file to write (default: output/<version>_collect.zip)")
    args = parser.parse_args()
    zip_path = args.zip or ROOT / "output" / f"{args.version}_collect.zip"

    missing, manifest = [], []
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:

        def add(model, name, data, source):
            archive.writestr(f"output/{model}/{args.version}/{name}", data)
            manifest.append(f'{model},{name},{len(data)},{sha256(data)},"{source}"')

        for model in MODELS:
            config_path = ROOT / "config" / model / args.version / "config.yaml"
            config = yaml.safe_load(config_path.read_text())
            source_root = Path(config["machines"][args.pc]["paths"]["output_path"])
            if not source_root.is_absolute():
                source_root = ROOT / source_root
            if not source_root.is_dir():
                missing.append(str(source_root))
                print(f"{model}: output folder not found: {source_root}")
                continue

            names = files_to_copy(source_root, args.plots, args.notebooks)
            missing += [str(source_root / n) for n in MODEL_FILES if n not in names]
            for name in names:
                add(model, name, (source_root / name).read_bytes(), source_root / name)

            summary = prediction_summary(model, source_root)
            if len(summary):
                add(model, "results/v7_pred_summary.csv", summary.to_csv(index=False).encode(),
                    "derived from prediction parquets")

            holdout = source_root / HOLDOUT
            if args.sample_rows and holdout.is_file():
                frame = pd.read_parquet(holdout)
                sample = frame.sample(n=min(args.sample_rows, len(frame)), random_state=7)
                buffer = io.BytesIO()
                sample.to_parquet(buffer, index=False)
                add(model, SAMPLE, buffer.getvalue(),
                    f"sample of {holdout} ({len(sample)} of {len(frame)} rows, seed 7)")
            elif args.sample_rows:
                missing.append(str(holdout))

            print(f"{model}: {len(names)} files from {source_root}")

        archive.writestr(f"output/{args.version}_models_manifest.csv",
                         "model,file,bytes,sha256,source\n" + "\n".join(manifest) + "\n")

    print(f"\nWrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB, {len(manifest)} files + manifest)")
    print("On the Mac, from the project root: unzip -o output/" + zip_path.name + "  (files land in output/<model>/" + args.version + "/)")
    if missing:
        print(f"\nNot found ({len(missing)}):")
        for path in missing:
            print("  " + path)


if __name__ == "__main__":
    main()
