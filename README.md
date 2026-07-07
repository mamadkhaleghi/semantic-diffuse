# semantic-diffuse

`semantic-diffuse` is a standalone sequel to GraPLUS.

GraPLUS predicts where to place a foreground object, then renders a naive composite image with
`loader/utils.py::gen_composite_image()` from the `graplus/` submodule. This repository keeps that
placement stage as an external dependency and adds a learned harmonization stage on top.

## Goal

The goal of this repo is to:

1. Reuse GraPLUS for object placement.
2. Apply learned harmonization to the resulting composite image.
3. Evaluate harmonization with metrics that are explicit about the reference set being used.

Important note:

- OPA composite images are naive composites.
- They are not harmonized.
- FID against OPA composites measures similarity to the naive baseline, not harmonization quality.

## Current Skeleton

```text
semantic-diffuse/
  .gitignore
  README.md
  compose/
  harmonize/
  eval/
  tool/
  human_study/
  scripts/
  data/
  result/
    metrics/
  graplus/   # git submodule
```

## Repository Rules

- Do not edit anything inside `graplus/`.
- Keep scripts flat and CLI-driven.
- Use explicit `--flag` arguments instead of config-file-driven entry points.
- Prefer sequential processing and batch size 1 for smoke tests.

## Environment Setup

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

## Reproducing the pipeline

1. Generate naive composites with GraPLUS.
2. Harmonize the composites with libcom.
3. Evaluate the harmonized outputs.
4. Save results and summaries under `result/metrics/`.

## Directory Intent

- `compose/`
  - Placeholder for composition helpers or generated composite assets.
- `harmonize/`
  - Placeholder for harmonization runners, wrappers, or outputs.
- `eval/`
  - Placeholder for evaluation scripts and metric implementations.
- `tool/`
  - Placeholder for small utilities used across the project.
- `human_study/`
  - Placeholder for UI, study assets, or annotation instructions.
- `scripts/`
  - Shell or Python entry points for the pipeline.
- `data/`
  - Local datasets and intermediate files.
- `result/metrics/`
  - Metric tables, summaries, and small reports.

## TODOs To Fill In Later

### Data Paths

- `TODO: path to the OPA dataset`
- `TODO: path to generated naive composites`
- `TODO: path to harmonized outputs`
- `TODO: path to any human-study assets`

### Run Commands

- `TODO: command for generating naive composites`
- `TODO: command for harmonizing composites`
- `TODO: command for running inference`
- `TODO: command for running evaluation`
- `TODO: command for smoke-testing a small subset with --limit N`

### Training

If you add any trainable component later, document:

- `TODO: training entry point`
- `TODO: training data location`
- `TODO: checkpoint save path`
- `TODO: resume command`
- `TODO: GPU and batch-size expectations`

### Testing

If you add tests later, document:

- `TODO: unit test command`
- `TODO: integration test command`
- `TODO: small validation subset`
- `TODO: expected outputs`

### Inference

If you add an inference script later, document:

- `TODO: inference command`
- `TODO: input directory`
- `TODO: output directory`
- `TODO: model checkpoint path`
- `TODO: supported flags`

### Evaluation

If you add metrics later, document:

- `TODO: exact reference set used for FID`
- `TODO: whether the reference is harmonized or naive`
- `TODO: CSV column names`
- `TODO: summary table location`
- `TODO: figure export location`

## Suggested README Additions For Later

- Full setup instructions for the `semantic-diffuse` env.
- Exact dataset preparation steps.
- Example commands for each stage.
- Metric definitions and reporting protocol.
- A results table for the thesis/paper experiments.
