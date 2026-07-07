#!/bin/bash

set -euo pipefail

OUT_CSV="${1:-result/metrics/dual_fid.csv}"
DEVICE="${2:-cuda:0}"
shift 2 || true

python eval/dual_fid.py --harmonized_dir data/naive/eval/images --out_csv "$OUT_CSV" --device "$DEVICE" "$@"
python eval/dual_fid.py --harmonized_dir data/harmonized/pctnet/eval/images --out_csv "$OUT_CSV" --device "$DEVICE" "$@"

if [ -d "data/harmonized/lbm/eval/images" ]; then
    python eval/dual_fid.py --harmonized_dir data/harmonized/lbm/eval/images --out_csv "$OUT_CSV" --device "$DEVICE" "$@"
else
    echo "Skipping LBM dual FID: data/harmonized/lbm/eval/images does not exist."
fi

