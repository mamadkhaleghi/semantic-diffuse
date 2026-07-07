"""Run in the `semantic-diffuse` conda env."""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stems", type=str, default=None, help="Comma-separated image stems to include")
    parser.add_argument("--n_samples", type=int, default=8, help="Number of random shared stems to sample when --stems is omitted")
    parser.add_argument("--naive_dir", type=str, default="data/naive/eval/images", help="Directory with naive composite images")
    parser.add_argument("--pctnet_dir", type=str, default="data/harmonized/pctnet/eval/images", help="Directory with PCTNet harmonized images")
    parser.add_argument("--lbm_dir", type=str, default="data/harmonized/lbm/eval/images", help="Optional directory with LBM harmonized images")
    parser.add_argument("--out_path", type=str, default="result/metrics/comparison_grid.jpg", help="Output grid image path")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducible sampling")
    parser.add_argument("--cell_size", type=int, default=256, help="Square image size for each grid cell")
    return parser.parse_args()


def collect_image_map(directory):
    image_map = {}
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.suffix.lower() in VALID_SUFFIXES:
            image_map[path.stem] = path
    return image_map


def parse_stems_arg(stems_text):
    stems = [stem.strip() for stem in stems_text.split(",")]
    return [stem for stem in stems if stem]


def select_stems(common_stems, args):
    if args.stems is not None:
        stems = parse_stems_arg(args.stems)
        missing = [stem for stem in stems if stem not in common_stems]
        if missing:
            raise ValueError(f"Requested stems are not present in all required directories: {', '.join(missing)}")
        return stems

    common_stems = sorted(common_stems)
    if not common_stems:
        raise ValueError("No shared image stems found across the available directories")
    if args.n_samples <= 0:
        raise ValueError("--n_samples must be positive when --stems is omitted")
    rng = random.Random(args.seed)
    sample_count = min(args.n_samples, len(common_stems))
    return rng.sample(common_stems, sample_count)


def render_image_cell(image_path, label, cell_size, font):
    image = Image.open(image_path).convert("RGB")
    image = ImageOps.contain(image, (cell_size, cell_size), Image.Resampling.LANCZOS)
    cell = Image.new("RGB", (cell_size, cell_size + 24), "white")
    offset_x = (cell_size - image.width) // 2
    offset_y = 24 + (cell_size - image.height) // 2
    cell.paste(image, (offset_x, offset_y))
    draw = ImageDraw.Draw(cell)
    draw.rectangle((0, 0, cell_size, 24), fill=(240, 240, 240))
    draw.text((6, 6), label, fill="black", font=font)
    return cell


def build_grid(columns, stems, cell_size):
    font = ImageFont.load_default()
    row_height = cell_size + 24
    grid = Image.new("RGB", (len(columns) * cell_size, len(stems) * row_height), "white")
    for row_index, stem in enumerate(stems):
        for col_index, (label, image_map) in enumerate(columns):
            cell = render_image_cell(image_map[stem], label, cell_size, font)
            grid.paste(cell, (col_index * cell_size, row_index * row_height))
    return grid


def main():
    args = parse_args()
    naive_dir = Path(args.naive_dir)
    pctnet_dir = Path(args.pctnet_dir)
    lbm_dir = Path(args.lbm_dir)

    if not naive_dir.is_dir():
        raise FileNotFoundError(f"Missing naive directory: {naive_dir}")
    if not pctnet_dir.is_dir():
        raise FileNotFoundError(f"Missing PCTNet directory: {pctnet_dir}")

    columns = [
        ("naive", collect_image_map(naive_dir)),
        ("pctnet", collect_image_map(pctnet_dir)),
    ]
    if lbm_dir.is_dir():
        columns.append(("lbm", collect_image_map(lbm_dir)))
    else:
        print(f"Skipping missing optional LBM directory: {lbm_dir}")

    for label, image_map in columns:
        if not image_map:
            raise ValueError(f"No images found in {label} directory")

    common_stems = set(columns[0][1])
    for _, image_map in columns[1:]:
        common_stems &= set(image_map)

    stems = select_stems(common_stems, args)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid = build_grid(columns, stems, args.cell_size)
    grid.save(out_path, quality=95)

    print(f"Saved comparison grid to: {out_path}")
    print(f"Columns: {', '.join(label for label, _ in columns)}")
    print("Stems:")
    for stem in stems:
        print(stem)


if __name__ == "__main__":
    main()
