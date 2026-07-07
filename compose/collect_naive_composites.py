"""Run in either env. Copy GraPLUS naive composite outputs into the local data tree."""

import argparse
import shutil
from pathlib import Path


def count_images(image_dir):
    if not image_dir.exists():
        return 0
    return sum(1 for path in image_dir.rglob("*") if path.is_file())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graplus_root", type=str, default="graplus", help="Path to the GraPLUS repo")
    parser.add_argument("--expid", type=str, default="graplus", help="GraPLUS experiment id")
    parser.add_argument("--epoch", type=int, default=21, help="GraPLUS checkpoint epoch")
    parser.add_argument("--out_root", type=str, default="data/naive", help="Output root for copied composites")
    args = parser.parse_args()

    graplus_root = Path(args.graplus_root)
    out_root = Path(args.out_root)

    counts = {}
    for eval_type in ["eval", "evaluni"]:
        src = graplus_root / "result" / args.expid / eval_type / str(args.epoch)
        dst = out_root / eval_type

        assert src.exists(), (
            f"Missing source directory: {src}. "
            "Run Step 3's shell script or Step 2's infer_checkpoint.sh first."
        )

        if dst.exists():
            raise SystemExit(f"Destination already exists: {dst}")

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        counts[eval_type] = count_images(dst / "images")

    print(
        f"Copied {counts['eval']} eval images and {counts['evaluni']} evaluni images "
        f"into {out_root}."
    )


if __name__ == "__main__":
    main()
