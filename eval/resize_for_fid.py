"""Run in the `semantic-diffuse` conda env."""

import argparse
from pathlib import Path

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode


def resize_image(path, out_dir):
    comp_img = Image.open(path).convert("RGB")
    comp_img_299 = transforms.Resize((299, 299), interpolation=InterpolationMode.BILINEAR)(comp_img)
    out_path = Path(out_dir) / Path(path).name
    comp_img_299.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", type=str, required=True, help="Directory with input images")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory for resized images")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(in_dir.glob("*")):
        if path.is_file():
            resize_image(path, out_dir)


if __name__ == "__main__":
    main()

