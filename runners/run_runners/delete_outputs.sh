#!/usr/bin/env bash
# Delete old version output folders on prod (PC2): Dmodel_output_data/<model>/<version>/
# Configs, runners and other versions are not touched.
# Dry run by default: lists folders and sizes. Add --yes to delete.
#   bash runners/run_runners/delete_outputs.sh v1 v3          # list only
#   bash runners/run_runners/delete_outputs.sh v1 v3 --yes    # delete
# Versions in PROTECTED are refused (current work); edit the list when that changes.

set -euo pipefail

BASE="/home/carfax_shared/dmodel_carfax/exploration/Dmodel_output_data"
MODELS="car_coll car_comp car_liab car_pip suv_coll suv_comp suv_liab suv_pip
        truck_coll truck_comp truck_liab truck_pip van_coll van_comp van_liab van_pip"
PROTECTED="v4 v4c v5 v5c v5_mi_src v6"

DELETE=0
VERSIONS=()
for arg in "$@"; do
    case "$arg" in
        --yes) DELETE=1 ;;
        -*)    echo "Unknown option: $arg"; exit 1 ;;
        *)     VERSIONS+=("$arg") ;;
    esac
done

[[ ${#VERSIONS[@]} -gt 0 ]] || { echo "Usage: $0 <version> [<version> ...] [--yes]   e.g. $0 v1 v3"; exit 1; }
[[ -d "$BASE" ]] || { echo "Not found: $BASE (run this on prod)"; exit 1; }

for v in "${VERSIONS[@]}"; do
    [[ "$v" =~ ^[A-Za-z0-9_]+$ ]] || { echo "Bad version name: '$v'"; exit 1; }
    for p in $PROTECTED; do
        [[ "$v" == "$p" ]] && { echo "Refusing to delete protected version $v (see PROTECTED in this script)"; exit 1; }
    done
done

DIRS=()
for v in "${VERSIONS[@]}"; do
    for m in $MODELS; do
        d="$BASE/$m/$v"
        [[ -d "$d" ]] || continue
        DIRS+=("$d")
        echo "$(du -sh "$d" | cut -f1)  $d"
    done
done

if [[ ${#DIRS[@]} -eq 0 ]]; then
    echo "No output folders left for: ${VERSIONS[*]}"
    exit 0
fi

echo "Total: $(du -sch "${DIRS[@]}" | tail -1 | cut -f1) in ${#DIRS[@]} folders"

if [[ $DELETE -eq 0 ]]; then
    echo "Dry run. Re-run with --yes to delete."
    exit 0
fi

for d in "${DIRS[@]}"; do
    rm -rf -- "$d" && echo "Deleted $d"
done
echo "Done. Free space now: $(df -h "$BASE" | tail -1 | awk '{print $4}')"
