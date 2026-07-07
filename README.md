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

## Environment Split

- `graplus` env:
  - Only for naive composite generation that calls the GraPLUS submodule.
- `semantic-diffuse` env:
  - Everything else in this repo.

Do not mix them.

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

## Planned Workflow

1. Generate naive composites with GraPLUS.
2. Harmonize the composites with libcom.
3. Evaluate the harmonized outputs.
4. Save results and summaries under `result/metrics/`.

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

