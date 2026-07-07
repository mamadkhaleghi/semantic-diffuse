"""Run in the `semantic-diffuse` conda env."""

import argparse
import sys
from glob import glob
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harmonize"))
from libcom_compat import load_harmony_score_model_class

HarmonyScoreModel = load_harmony_score_model_class()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before_dir", type=str, required=True, help='e.g. "data/naive/eval"')
    parser.add_argument("--after_dir", type=str, required=True, help='e.g. "data/harmonized/pctnet/eval"')
    parser.add_argument("--out_csv", type=str, default="result/metrics/harmony_score.csv", help="Output CSV path")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N images")
    parser.add_argument("--device", type=int, default=0, help="CUDA device id")
    args = parser.parse_args()

    before_dir = Path(args.before_dir)
    after_dir = Path(args.after_dir)
    before_images_dir = before_dir / "images"
    before_masks_dir = before_dir / "masks"
    after_images_dir = after_dir / "images"

    assert before_images_dir.exists(), f"Missing images directory: {before_images_dir}"
    assert before_masks_dir.exists(), f"Missing masks directory: {before_masks_dir}"
    assert after_images_dir.exists(), f"Missing images directory: {after_images_dir}"

    net = HarmonyScoreModel(device=args.device, model_type="BargainNet")

    before_paths = sorted(glob(str(before_images_dir / "*.jpg")))
    after_paths = sorted(glob(str(after_images_dir / "*.jpg")))

    before_map = {Path(path).stem: Path(path) for path in before_paths}
    after_map = {Path(path).stem: Path(path) for path in after_paths}
    shared_stems = sorted(before_map.keys() & after_map.keys())
    if args.limit is not None:
        shared_stems = shared_stems[:args.limit]

    rows = []
    for stem in tqdm(shared_stems):
        before_img = before_map[stem]
        after_img = after_map[stem]
        mask = before_masks_dir / f"{stem}.png"
        if not mask.exists():
            print(f"Warning: missing mask for {stem}, skipping")
            continue

        score_before = net(str(before_img), str(mask))
        score_after = net(str(after_img), str(mask))
        rows.append(
            {
                "stem": stem,
                "score_before": score_before,
                "score_after": score_after,
                "delta": score_after - score_before,
            }
        )

    df = pd.DataFrame(rows)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    if len(df) == 0:
        print("No valid image pairs were scored.")
        return

    mean_before = df["score_before"].mean()
    mean_after = df["score_after"].mean()
    mean_delta = df["delta"].mean()
    improved_fraction = (df["delta"] > 0).mean()

    print(f"mean(score_before): {mean_before:.6f}")
    print(f"mean(score_after):  {mean_after:.6f}")
    print(f"mean(delta):        {mean_delta:.6f}")
    print(f"fraction improved:  {improved_fraction:.6f}")
    print(f"Saved per-image scores to: {out_csv}")


if __name__ == "__main__":
    main()
