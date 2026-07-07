# Run in the `semantic-diffuse` conda env.

import time
from glob import glob
from pathlib import Path

import torch

from libcom_compat import get_lbm_unavailable_message


def main():
    naive_dir = Path("data/naive/eval")
    images_dir = naive_dir / "images"
    masks_dir = naive_dir / "masks"

    lbm_unavailable_message = get_lbm_unavailable_message()
    if lbm_unavailable_message is not None:
        print(lbm_unavailable_message)
        return

    if not torch.cuda.is_available():
        print("Warning: CUDA is not available; cannot probe LBM memory on GPU.")
        return

    from libcom import ImageHarmonizationModel

    img_paths = sorted(glob(str(images_dir / "*.jpg")))
    if len(img_paths) == 0:
        print(f"Warning: no images found in {images_dir}; nothing to probe.")
        return

    img_path = Path(img_paths[0])
    mask_path = masks_dir / f"{img_path.stem}.png"
    if not mask_path.exists():
        print(f"Warning: missing mask for {img_path.name}; nothing to probe.")
        return

    model = ImageHarmonizationModel(device=0, model_type="LBM")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start_time = time.perf_counter()
    _ = model(str(img_path), str(mask_path), steps=4)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    print(f"Peak VRAM: {peak_vram_mb:.2f} MB")
    print(f"Wall-clock: {elapsed:.2f} sec")

    if peak_vram_mb > 7000:
        print(
            "LBM is close to or over the 8GB budget on this image size; consider skipping the LBM baseline "
            "or resizing composites down before harmonizing."
        )


if __name__ == "__main__":
    main()
