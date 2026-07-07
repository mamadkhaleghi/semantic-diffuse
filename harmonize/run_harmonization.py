# Run in the `semantic-diffuse` conda env.

import argparse
import shutil
import time
from glob import glob
from pathlib import Path

import cv2
from tqdm import tqdm

from libcom_compat import PCTNetHarmonizationModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--naive_dir", type=str, default="data/naive/eval", help="Must contain images/ and masks/")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for harmonized results")
    parser.add_argument("--model_type", type=str, choices=["PCTNet", "LBM"], default="PCTNet", help="Harmonization backend")
    parser.add_argument("--lbm_steps", type=int, default=4, help="LBM sampling steps")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N images")
    parser.add_argument("--device", type=int, default=0, help="CUDA device id")
    args = parser.parse_args()

    naive_dir = Path(args.naive_dir)
    out_dir = Path(args.out_dir)
    naive_images_dir = naive_dir / "images"
    naive_masks_dir = naive_dir / "masks"
    out_images_dir = out_dir / "images"
    out_masks_dir = out_dir / "masks"

    assert naive_images_dir.exists(), f"Missing images directory: {naive_images_dir}"
    assert naive_masks_dir.exists(), f"Missing masks directory: {naive_masks_dir}"

    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_masks_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(naive_masks_dir, out_masks_dir, dirs_exist_ok=True)

    if args.model_type != "PCTNet":
        raise SystemExit("This environment's libcom install is missing LBM source files; only PCTNet is available.")
    model = PCTNetHarmonizationModel(device=args.device)

    img_paths = sorted(glob(str(naive_images_dir / "*.jpg")))
    if args.limit is not None:
        img_paths = img_paths[:args.limit]

    start_time = time.perf_counter()
    processed = 0

    for img_path in tqdm(img_paths):
        img_path = Path(img_path)
        mask_path = naive_masks_dir / f"{img_path.stem}.png"
        if not mask_path.exists():
            print(f"Warning: missing mask for {img_path.name}, skipping")
            continue

        result = model(str(img_path), str(mask_path))
        out_path = out_images_dir / f"{img_path.stem}.jpg"
        cv2.imwrite(str(out_path), result)
        processed += 1

    elapsed = time.perf_counter() - start_time
    images_per_sec = processed / elapsed if elapsed > 0 else 0.0
    print(f"Elapsed time: {elapsed:.2f} sec")
    print(f"Images/sec: {images_per_sec:.2f}")


if __name__ == "__main__":
    main()
