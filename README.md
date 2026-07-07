# semantic-diffuse

[![Python 3.10.20](https://img.shields.io/badge/python-3.10.20-blue.svg)](environment.yaml)
[![PyTorch 2.6.0](https://img.shields.io/badge/pytorch-2.6.0-orange.svg)](https://pytorch.org/)
[![libcom 0.1.7](https://img.shields.io/badge/libcom-0.1.7-green.svg)](https://github.com/bcmi/libcom)
[![GraPLUS Python 3.8.20](https://img.shields.io/badge/graplus_python-3.8.20-blue.svg)](graplus/environment.yaml)

**Status:** Core tier complete (`v0.1-core`).

`semantic-diffuse` is a standalone sequel to GraPLUS.

GraPLUS predicts where to place a foreground object, then renders a naive composite image with
`loader/utils.py::gen_composite_image()` from the `graplus/` submodule. This repository keeps that
placement stage as an external dependency and adds a learned harmonization stage on top.

## 📑 Table of Contents

- [What this builds on](#-what-this-builds-on)
- [Goal](#-goal)
- [Directory Structure](#-directory-structure)
- [Repository Rules](#-repository-rules)
- [Environment Setup](#-environment-setup)
- [Setup & Data Requirements](#-setup--data-requirements)
- [Reproducing the pipeline](#-reproducing-the-pipeline)
- [Pipeline Overview](#-pipeline-overview)
- [Results](#-results)
- [Harmonization effect: small and image-dependent](#-harmonization-effect-small-and-image-dependent)
- [Why two FIDs, and why LPIPS doesn't move](#-why-two-fids-and-why-lpips-doesnt-move)
- [Limitations](#-limitations)
- [Citation](#-citation)
- [Contact](#-contact)
- [Citation as portfolio item](#-citation-as-portfolio-item)

## 🔗 What this builds on

This project builds on [GraPLUS](https://github.com/mamadkhaleghi/GraPLUS) for object placement and
keeps that stage pinned to a fixed upstream commit. The `graplus/` submodule is pinned to commit `a109be9c4b186c278929d6e5392f5eb36347b072`, which includes a small upstream fix in `loader/base.py` (correcting the scene-graph directory name to `sg_background_n{num_nodes}`) plus an executable-bit fix for `evaluate.sh`; placement behavior and outputs are otherwise unaffected. In the upstream code, `loader/utils.py::gen_composite_image()` takes the
predicted relative `(scale, x, y)` placement, optionally crops the foreground by bbox, resizes the
foreground and mask with `transforms.Resize`, and composites them by NumPy alpha-paste onto the
background. It is an unmodified resize-and-paste utility, not a learned warp and not a
`grid_sample`-based renderer.
GraPLUS does also contain a separate differentiable `grid_sample` path in `models/graplus/model.py::gen_blend()`, but that branch is used only during GraPLUS's own training when `is_train=True` to compute training losses; the inference-time composites saved to `result/.../images/` and copied into `data/naive/` still come from `loader/utils.py::gen_composite_image()`, which is the only rendering path this repository depends on.

OPA composite images are naive composites. They are not harmonized. FID against OPA composites
therefore measures similarity to the naive baseline, not harmonization quality.

License note: the `semantic-diffuse` code in this repository is [MIT-licensed](LICENSE); `graplus/` still ships
without an explicit license file in its root, so treat it as all rights reserved by default and see
the upstream repo for any updates; `libcom` is Apache-2.0; the OPA dataset has its own citation
requirement, already covered in the Citation section.

## 🎯 Goal

The goal of this repo is to:

1. Reuse GraPLUS for object placement.
2. Apply learned harmonization to the resulting composite image.
3. Evaluate harmonization with metrics that are explicit about the reference set being used.

## 🗂️ Directory Structure

```text
semantic-diffuse/
  .gitignore
  .gitmodules
  LICENSE
  README.md
  environment.yaml
  checkpoints/
  compose/
  harmonize/
  eval/
  tool/
  scripts/
  data/
  result/
    debug/
    metrics/
  graplus/   # git submodule
```

- `compose/`: `collect_naive_composites.py`, plus local `__pycache__/` files from running it.
- `harmonize/`: `libcom_compat.py`, `probe_lbm_memory.py`, `run_harmonization.py`, plus local `__pycache__/` files from running them.
- `eval/`: `build_fid_reference.py`, `build_results_table.py`, `dual_fid.py`, `harmony_score.py`, `resize_for_fid.py`, plus local `__pycache__/` files from running them.
- `tool/`: `check_setup.py`, plus local `__pycache__/` files from running it.
- `scripts/`: `00_generate_naive_composites.sh`, `01_harmonize_pctnet.sh`, `02_harmonize_lbm.sh`, `03_harmony_score.sh`, `04_dual_fid.sh`.
- `checkpoints/`: currently holds `libcom/pretrained_models/` with `BargainNet.pth`, `PCTNet.pth`, `IdentityLUT33.txt`, and a local `.cache/` directory.
- `data/`: currently holds `naive/`, `coco_raw/`, `coco_fid_ref/`, and `harmonized/pctnet/eval/`; `harmonized/lbm/` is still empty because no persisted LBM probe log exists in the repo and a re-run of `python harmonize/probe_lbm_memory.py` in the current environment failed before the VRAM check with `ModuleNotFoundError: No module named 'cv2'`, so LBM was not run here and PCTNet alone remains the complete required Core baseline for this project's scope. The original project's optional human preference study is also deliberately excluded from this v0.1-core release so the evaluation protocol stays fully automated and reproducible without human raters; the reference-free harmony score and dual-FID protocol are the quantitative substitute.
- `result/debug/`: currently holds `pctnet_mask_crops/`, tracked crop-level visual debug images for the naive-versus-PCTNet comparisons.
- `result/metrics/`: `harmony_score.csv`, `dual_fid.csv`, `results_table.md`, `comparison_grid.jpg`, and `.gitkeep`.
- `graplus/`: upstream submodule kept read-only in this repo.

## 📏 Repository Rules

- Do not edit anything inside `graplus/`.
- Keep scripts flat and CLI-driven.
- Use explicit `--flag` arguments instead of config-file-driven entry points.
- Prefer sequential processing and batch size 1 for smoke tests.

## 🧪 Environment Setup

- `graplus` env:
  - Only for `scripts/00_generate_naive_composites.sh` and the GraPLUS submodule it calls.
- `semantic-diffuse` env:
  - Everything else in this repo.

Do not mix them.

## 🧩 Setup & Data Requirements

1. Clone with submodule.

```bash
git clone --recurse-submodules <this-repo-url>
# or, if you already cloned without it:
git submodule update --init --recursive
```

2. Create the two conda environments and use the right one for each stage.

```bash
conda env create -f graplus/environment.yaml && conda activate graplus
conda env create -f environment.yaml && conda activate semantic-diffuse
```

`scripts/00_generate_naive_composites.sh` runs in `graplus`; everything else runs in `semantic-diffuse`.

3. Prepare GraPLUS prerequisites.

See [GraPLUS Data Preparation](graplus/README.md#data-preparation) and [GraPLUS Pre-trained Models](graplus/README.md#pre-trained-models) for the full upstream instructions. The condensed sequence is:

```bash
cd graplus
python tool/preprocess.py --data_root /path/to/downloaded/OPA_dataset
mkdir -p dataset/OPA && mv /path/to/downloaded/OPA_dataset/* dataset/OPA/
# extract scene graph download to dataset/OPA_SG/
# extract pretrained checkpoint zip so result/graplus/models/21.pth exists
./infer_checkpoint.sh eval graplus
./infer_checkpoint.sh evaluni graplus
cd ..
python compose/collect_naive_composites.py
```

4. Download COCO val2017 and build the FID reference set.

```bash
mkdir -p data/coco_raw/annotations && cd data/coco_raw
curl -O http://images.cocodataset.org/zips/val2017.zip
unzip val2017.zip && rm val2017.zip                         # ~1GB, 5000 images
curl -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -j annotations_trainval2017.zip "annotations/instances_val2017.json" -d annotations/
rm annotations_trainval2017.zip                              # instances_val2017.json is ~20MB
cd ../..
python eval/build_fid_reference.py --coco_ann data/coco_raw/annotations/instances_val2017.json \
  --coco_images data/coco_raw/val2017 --out_dir data/coco_fid_ref
```

5. Let libcom fetch its own model weights on first use.

`PCTNet`, `BargainNet`, and `LBM` are not manually downloaded in this repo. libcom auto-downloads each model's weights into its own installation directory the first time that model class is instantiated, and the first call can take a while. If your connection is slow, you can pre-download the files from [Hugging Face](https://huggingface.co/BCMIZB/Libcom_pretrained_models/tree/main) or [ModelScope](https://modelscope.cn/models/bcmizb/Libcom_pretrained_models/files) and place them in the directory libcom prints during that first automatic download.

Run `python tool/check_setup.py` at any point to see exactly what's missing and the command to fix it.

## 🔁 Reproducing the pipeline

Run `python tool/check_setup.py` first — it tells you exactly which of the above you're missing and the fix command for each.

1. Generate naive composites (env: `graplus`)

```bash
./scripts/00_generate_naive_composites.sh
```

Produces `graplus/result/graplus/{eval,evaluni}/21/...`.

2. Collect naive composites (either env)

```bash
python compose/collect_naive_composites.py
```

Produces `data/naive/eval/` and `data/naive/evaluni/`.

3. Harmonize with PCTNet (env: `semantic-diffuse`)

```bash
./scripts/01_harmonize_pctnet.sh
```

Produces `data/harmonized/pctnet/eval/images/`.

4. Probe and optionally run LBM (env: `semantic-diffuse`)

```bash
python harmonize/probe_lbm_memory.py
# then, only if it does not warn:
./scripts/02_harmonize_lbm.sh
```

Produces `data/harmonized/lbm/eval/images/` for the optional LBM baseline subset.

5. Compute harmony score (env: `semantic-diffuse`)

```bash
./scripts/03_harmony_score.sh
```

Produces `result/metrics/harmony_score.csv`.

6. Build the real-photo FID reference (env: `semantic-diffuse`)

```bash
python eval/build_fid_reference.py --coco_ann data/coco_raw/annotations/instances_val2017.json \
  --coco_images data/coco_raw/val2017 --out_dir data/coco_fid_ref
```

Produces `data/coco_fid_ref/`, a one-time real-photo FID reference that gets reused across FID runs.

7. Compute dual FID metrics (env: `semantic-diffuse`)

```bash
./scripts/04_dual_fid.sh
```

Produces `result/metrics/dual_fid.csv`.

8. Run LPIPS evaluation (env: `graplus`)

```bash
cd graplus && ./evaluate.sh graplus 21 lpips && cd ..
```

Produces the LPIPS row in `graplus/result/graplus/eval_metrics_graplus.csv`.

9. Build the results table (env: `semantic-diffuse`)

```bash
python3 eval/build_results_table.py
```

Produces `result/metrics/results_table.md`.

10. Generate the comparison grid (env: `semantic-diffuse`)

```bash
python tool/make_comparison_grid.py --stems 1123_1088202_414401_134_288_362_345,\
1147_2175259_257958_101_151_377_322,1841_157189_15016_250_143_114_184,\
887_1078236_379285_218_279_159_160,2422_704378_78478_251_325_179_95,\
568_159573_580029_193_272_230_60,2553_1056828_298623_203_167_202_183 \
--out_path result/metrics/comparison_grid.jpg
```

Produces `result/metrics/comparison_grid.jpg`, the exact figure embedded in the Results section below.

## 🔧 Pipeline Overview

```mermaid
flowchart TD
    a["OPA background + OPA foreground"] --> b["GraPLUS, pinned upstream commit"]
    b --> c["predicted (scale, x, y)"]
    c --> d["gen_composite_image() [unmodified]"]
    d --> e["naive composite"]
    e --> f["PCTNet"]
    f --> g["harmonized composite"]
    g --> h["evaluation (harmony score + legacy FID + real-photo FID)"]
    b --> i["GraPLUS evaluni outputs"]
    i --> j["LPIPS baseline (unchanged)"]
    e -. optional, not run in v0.1-core .-> k["LBM branch"]
```

## 📊 Results

No persisted LBM probe log exists in the repo, and a re-run of `python harmonize/probe_lbm_memory.py` in the current environment failed before the VRAM check with `ModuleNotFoundError: No module named 'cv2'`, so LBM was not run here and PCTNet alone remains the complete required Core baseline for this project's scope.
The original project's optional human preference study is deliberately excluded from this v0.1-core release so the evaluation protocol stays fully automated and reproducible without human raters; the reference-free harmony score and dual-FID protocol are the quantitative substitute.

Current contents of `result/metrics/results_table.md`:

| metric | computed on | what it tells you | how to use it | value |
| --- | --- | --- | --- | --- |
| Placement metrics (Mean IoU / Center Distance / Scale Ratio / % > 50 IoU) | GraPLUS OPA test split (thesis citation, not recomputed) | cited unchanged from thesis — this project doesn't touch placement | Use as a placement sanity baseline only; do not attribute changes to harmonization | Mean IoU 0.921; Center Distance 0.203; Scale Ratio 141.77; %>50 IoU 16.5% |
| LPIPS (Variety) | graplus/result/graplus/evaluni/21/ | placement diversity sanity check from the unchanged GraPLUS baseline | Treat as a stability check; this sequel should not be expected to move it | 0.054 ± 0.003281 |
| Harmony score | paired before/after composites and shared masks | how much the harmonizer improves libcom's harmony scorer | Higher after and positive delta are better on the same composites | mean_before=0.470850, mean_after=0.473199, mean_delta=0.002348, improved=50.6% |
| Dual FID | data/naive/eval/images | legacy FID compares to the unharmonized OPA reference; real-photo FID measures photorealism | Use legacy FID as a compatibility check and real-photo FID as the actual harmonization target | legacy=28.7390, real_photo=102.5106 |
| Dual FID | data/harmonized/pctnet/eval/images | legacy FID compares to the unharmonized OPA reference; real-photo FID measures photorealism | Use legacy FID as a compatibility check and real-photo FID as the actual harmonization target | legacy=28.5989, real_photo=104.4659 |

No placeholder rows are present in the current table.

## 🖼️ Harmonization effect: small and image-dependent

PCTNet harmonization has a small, image-dependent effect: mean harmony-score delta +0.0023, and only 50.6% of images improved.
Real-photo FID also did not improve after PCTNet harmonization, moving from 102.5106 on the naive composites to 104.4659 after harmonization. The most defensible reading is not that the overall pipeline is invalid, but that this particular off-the-shelf, generic harmonizer is not specialized to the specific hard-edged resize-and-paste artifact produced by this repo's own `gen_composite_image()` step; that leaves a domain-adapted approach, such as training a small adapter on that artifact style, as the natural next question to test rather than a conclusion that it would necessarily succeed.

![Naive vs PCTNet comparison across best/worst/median/random cases](result/metrics/comparison_grid.jpg)

| Case | Stem | Δ harmony score |
|---|---|---:|
| Best | 1123_1088202_414401_134_288_362_345 | +0.2465 |
| Worst | 1147_2175259_257958_101_151_377_322 | -0.1723 |
| Median | 1841_157189_15016_250_143_114_184 | +0.0001 |
| Random | 887_1078236_379285_218_279_159_160 | -0.0324 |
| Random | 2422_704378_78478_251_325_179_95 | +0.0011 |
| Random | 568_159573_580029_193_272_230_60 | -0.0030 |
| Random | 2553_1056828_298623_203_167_202_183 | -0.0016 |

The best and worst cases span roughly 0.42 harmony-score points apart (+0.2465 to -0.1723), which is the concrete shape behind the small mean delta reported above — most images sit near zero while a minority swing strongly in either direction.

## 🧮 Why two FIDs, and why LPIPS doesn't move

OPA's own composite reference images are naive, unharmonized pastes, so FID against them measures closeness to an already-unharmonized distribution rather than realism. The COCO-subset FID is the one that answers the question "does this look like a real photo". LPIPS is inherited unchanged from GraPLUS because this project changes appearance, not placement, so a stable LPIPS number is a placement sanity check, not something to optimize.

## ⚠️ Limitations

OPA does not provide valid per-pair harmonization ground truth because the foreground and background always come from two different real photos. Every metric here is therefore either reference-free, like harmony score, or measured against an imperfect or mismatched reference, like legacy FID against naive OPA composites and real-photo FID against a COCO subset.

## 🖊️ Citation

This project's OPA test-set composites and placement metrics come from the OPA dataset; if you use them, please also cite:

```bibtex
@article{liu2021OPA,
  title={OPA: Object Placement Assessment Dataset},
  author={Liu, Liu and Liu, Zhenchen and Zhang, Bo and Li, Jiangtong and Niu, Li and Liu, Qingyang and Zhang, Liqing},
  journal={arXiv preprint arXiv:2107.01889},
  year={2021}
}
```

If you find **GraPLUS** useful, please cite our paper:

```bibtex
@article{khaleghi2025graplus,
  title={GraPLUS: Graph-based Placement Using Semantics for image composition},
  author={Khaleghi, Mir Mohammad and Safayani, Mehran and Mirzaei, Abdolreza},
  journal={Computer Vision and Image Understanding},
  volume={259},
  pages={104427},
  year={2025},
  month={September},
  publisher={Elsevier},
  doi={10.1016/j.cviu.2025.104427},
  url={https://www.sciencedirect.com/science/article/abs/pii/S107731422500150X}
}
```

**arXiv preprint version:**

```bibtex
@article{khaleghi2025graplus_arxiv,
  title={GraPLUS: Graph-based Placement Using Semantics for Image Composition},
  author={Khaleghi, Mir Mohammad and Safayani, Mehran and Mirzaei, Abdolreza},
  journal={arXiv preprint arXiv:2503.15761},
  year={2025}
}
```

If you use the harmonization and evaluation stack here, please also cite libcom's survey paper:

```bibtex
@article{niu2021making,
  title={Making images real again: A comprehensive survey on deep image composition},
  author={Niu, Li and Cong, Wenyan and Liu, Liu and Hong, Yan and Zhang, Bo and Liang, Jing and Zhang, Liqing},
  journal={arXiv preprint arXiv:2106.14490},
  year={2021}
}
```

## 📧 Contact

If you have any technical questions or suggestions, please open a new issue or feel free to contact:

- Mir Mohammad Khaleghi (m.khaleghi@ec.iut.ac.ir, mamadkhaleghi1994@gmail.com)
- Mehran Safayani (safayani@iut.ac.ir) - Corresponding author

## 🧾 Citation as portfolio item

```latex
\item \href{https://github.com/mamadkhaleghi/semantic-diffuse}{\textbf{SemanticDiffuse: Learned Harmonization for Semantic Object Placement}} -- Sequel to published thesis (GraPLUS); integrated pretrained image-harmonization models into GraPLUS's placement pipeline and designed a reference-set-aware evaluation protocol (dual FID, no-reference harmony scoring) after identifying that the standard OPA benchmark's composite images are themselves unharmonized. \textit{PyTorch, libcom, Diffusers}
```
