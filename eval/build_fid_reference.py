"""Run in the `semantic-diffuse` conda env."""

import argparse
import shutil
from pathlib import Path

import pandas as pd
from pycocotools.coco import COCO


def normalize_name(name):
    return str(name).replace("_", " ").lower().strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_csv", type=str, default="data/naive/eval/eval.csv", help="GraPLUS eval CSV")
    parser.add_argument("--coco_ann", type=str, required=True, help="Path to instances_val2017.json")
    parser.add_argument("--coco_images", type=str, required=True, help="Path to COCO val2017 images")
    parser.add_argument("--out_dir", type=str, default="data/coco_fid_ref", help="Output reference directory")
    parser.add_argument("--per_category_cap", type=int, default=None, help="Optional cap per category")
    args = parser.parse_args()

    eval_df = pd.read_csv(args.eval_csv)
    if "catnm" not in eval_df.columns:
        raise SystemExit(f"Missing 'catnm' column in {args.eval_csv}")

    cat_counts = eval_df["catnm"].value_counts()
    coco = COCO(args.coco_ann)

    coco_cat_name_to_id = {}
    for cat in coco.loadCats(coco.getCatIds()):
        coco_cat_name_to_id[normalize_name(cat["name"])] = cat["id"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coco_images_dir = Path(args.coco_images)

    used_image_ids = set()
    summary_rows = []

    for opa_catnm, requested_count in cat_counts.items():
        normalized = normalize_name(opa_catnm)
        cat_id = coco_cat_name_to_id.get(normalized)
        if cat_id is None:
            print(f"Warning: no COCO match for OPA category '{opa_catnm}'")
            summary_rows.append(
                {
                    "category": opa_catnm,
                    "requested_count": int(requested_count),
                    "matched_count": 0,
                    "hit_cap": False,
                }
            )
            continue

        target_count = int(requested_count)
        hit_cap = False
        if args.per_category_cap is not None and target_count > args.per_category_cap:
            target_count = args.per_category_cap
            hit_cap = True

        candidate_img_ids = coco.getImgIds(catIds=[cat_id])
        selected_img_ids = []
        for img_id in candidate_img_ids:
            if img_id in used_image_ids:
                continue
            selected_img_ids.append(img_id)
            used_image_ids.add(img_id)
            if len(selected_img_ids) >= target_count:
                break

        matched_count = len(selected_img_ids)
        if matched_count < int(requested_count):
            hit_cap = hit_cap or (args.per_category_cap is not None and int(requested_count) > args.per_category_cap)

        for img_id in selected_img_ids:
            img_info = coco.loadImgs([img_id])[0]
            src_path = coco_images_dir / img_info["file_name"]
            if not src_path.exists():
                raise SystemExit(f"Missing COCO image: {src_path}")
            dst_path = out_dir / img_info["file_name"]
            if not dst_path.exists():
                shutil.copy2(src_path, dst_path)

        summary_rows.append(
            {
                "category": opa_catnm,
                "requested_count": int(requested_count),
                "matched_count": int(matched_count),
                "hit_cap": bool(hit_cap),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    print(f"Copied {len(list(out_dir.glob('*')))} images into {out_dir}")


if __name__ == "__main__":
    main()

