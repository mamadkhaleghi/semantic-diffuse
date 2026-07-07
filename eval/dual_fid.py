"""Run in the `semantic-diffuse` conda env."""

import argparse
import csv
import tempfile
from pathlib import Path

from pytorch_fid.fid_score import calculate_fid_given_paths

from resize_for_fid import resize_image


def append_row(out_csv, row):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()
    with out_csv.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["harmonized_dir", "legacy_fid", "real_photo_fid"])
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmonized_dir", type=str, required=True, help='e.g. "data/harmonized/pctnet/eval/images"')
    parser.add_argument("--legacy_ref", type=str, default="graplus/dataset/OPA/com_pic_testpos299", help="Legacy 299px reference")
    parser.add_argument("--real_ref", type=str, default="data/coco_fid_ref", help="Real-photo reference directory")
    parser.add_argument("--out_csv", type=str, default="result/metrics/dual_fid.csv", help="Output CSV path")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device for FID computation")
    parser.add_argument("--batch_size", type=int, default=32, help="FID batch size")
    parser.add_argument("--dims", type=int, default=2048, help="Inception feature dimensionality")
    args = parser.parse_args()

    harmonized_dir = Path(args.harmonized_dir)
    legacy_ref = Path(args.legacy_ref)
    real_ref = Path(args.real_ref)

    assert harmonized_dir.exists(), f"Missing harmonized directory: {harmonized_dir}"
    assert legacy_ref.exists(), f"Missing legacy reference directory: {legacy_ref}"
    assert real_ref.exists(), f"Missing real-photo reference directory: {real_ref}"

    with tempfile.TemporaryDirectory() as tmp_dir:
        resized_dir = Path(tmp_dir) / "images299"
        real_resized_dir = Path(tmp_dir) / "real299"
        resized_dir.mkdir(parents=True, exist_ok=True)
        real_resized_dir.mkdir(parents=True, exist_ok=True)
        for img_path in sorted(harmonized_dir.glob("*.jpg")):
            resize_image(img_path, resized_dir)
        for img_path in sorted(real_ref.glob("*.jpg")):
            resize_image(img_path, real_resized_dir)

        legacy_fid = calculate_fid_given_paths(
            [str(resized_dir), str(legacy_ref)],
            batch_size=args.batch_size,
            device=args.device,
            dims=args.dims,
            num_workers=1,
        )
        real_photo_fid = calculate_fid_given_paths(
            [str(resized_dir), str(real_resized_dir)],
            batch_size=args.batch_size,
            device=args.device,
            dims=args.dims,
            num_workers=1,
        )

    print(
        f"legacy_fid_vs_opa_testpos299 (caveat: reference is itself unharmonized): {legacy_fid:.6f}"
    )
    print(
        f"real_photo_fid_vs_coco_subset (meaningful photorealism number): {real_photo_fid:.6f}"
    )

    append_row(
        args.out_csv,
        {
            "harmonized_dir": str(harmonized_dir),
            "legacy_fid": float(legacy_fid),
            "real_photo_fid": float(real_photo_fid),
        },
    )


if __name__ == "__main__":
    main()
