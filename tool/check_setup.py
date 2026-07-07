"""Run in the `semantic-diffuse` conda env."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def count_files(path):
    return sum(1 for item in path.rglob("*") if item.is_file())


def count_csv_rows(path):
    with path.open("r", newline="") as handle:
        reader = csv.reader(handle)
        rows = sum(1 for _ in reader)
    return max(rows - 1, 0)


def print_result(label, status, detail="", fix=None):
    line = f"{status} {label}"
    if detail:
        line += f": {detail}"
    print(line)
    if fix:
        print(f"  Fix: {fix}")


def run_cmd(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)


def check_submodule():
    result = run_cmd(["git", "submodule", "status", "--", "graplus"], cwd=REPO_ROOT)
    output = result.stdout.strip().splitlines()
    fix = "git submodule update --init --recursive"
    if result.returncode != 0:
        print_result("1 graplus submodule", "FAIL", f"git submodule status failed: {result.stderr.strip()}", fix)
        return False
    if not output:
        print_result("1 graplus submodule", "MISSING", "no submodule entry found for graplus", fix)
        return False
    line = output[0].strip()
    if line.startswith("-"):
        print_result("1 graplus submodule", "MISSING", f"graplus is not initialized: {line}", fix)
        return False
    if not line:
        print_result("1 graplus submodule", "MISSING", "empty submodule status output", fix)
        return False
    detail = line
    if line.startswith("+"):
        detail += " (checked out at a different commit than the index)"
    print_result("1 graplus submodule", "PASS", detail)
    return True


def check_conda_envs():
    fix = "conda env create -f graplus/environment.yaml && conda activate graplus\nconda env create -f environment.yaml && conda activate semantic-diffuse"
    try:
        result = subprocess.run(["conda", "env", "list", "--json"], capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        print_result("2 conda environments", "FAIL", f"conda not found: {exc}", fix)
        return False
    if result.returncode != 0:
        print_result("2 conda environments", "FAIL", f"conda env list failed: {result.stderr.strip()}", fix)
        return False
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        print_result("2 conda environments", "FAIL", f"could not parse conda JSON: {exc}", fix)
        return False
    env_names = {Path(env_path).name for env_path in data.get("envs", [])}
    missing = [name for name in ("graplus", "semantic-diffuse") if name not in env_names]
    if missing:
        print_result("2 conda environments", "FAIL", f"missing envs: {', '.join(missing)}; found: {', '.join(sorted(env_names))}", fix)
        return False
    print_result("2 conda environments", "PASS", f"found: {', '.join(sorted(env_names & {'graplus', 'semantic-diffuse'}))}")
    return True


def load_opa_expected_paths():
    readme = REPO_ROOT / "graplus" / "dataset" / "README.md"
    if not readme.exists():
        return None, f"missing {readme}"
    text = readme.read_text(encoding="utf-8", errors="replace")
    expected_tokens = ["OPA/", "background/", "foreground/", "composite/", "com_pic_testpos299/", "OPA_SG/"]
    missing_tokens = [token for token in expected_tokens if token not in text]
    if missing_tokens:
        return None, f"dataset README is missing expected tokens: {', '.join(missing_tokens)}"
    return [
        REPO_ROOT / "graplus" / "dataset" / "OPA" / "background",
        REPO_ROOT / "graplus" / "dataset" / "OPA" / "foreground",
        REPO_ROOT / "graplus" / "dataset" / "OPA" / "composite",
        REPO_ROOT / "graplus" / "dataset" / "OPA" / "com_pic_testpos299",
        REPO_ROOT / "graplus" / "dataset" / "OPA_SG",
        REPO_ROOT / "graplus" / "result" / "graplus" / "models" / "21.pth",
    ], None


def check_required_paths():
    fix = (
        "cd graplus\n"
        "python tool/preprocess.py --data_root /path/to/downloaded/OPA_dataset\n"
        "mkdir -p dataset/OPA && mv /path/to/downloaded/OPA_dataset/* dataset/OPA/\n"
        "# extract scene graph download to dataset/OPA_SG/\n"
        "# extract pretrained checkpoint zip so result/graplus/models/21.pth exists\n"
        "./infer_checkpoint.sh eval graplus\n"
        "./infer_checkpoint.sh evaluni graplus\n"
        "cd ..\n"
        "python compose/collect_naive_composites.py"
    )
    paths, readme_error = load_opa_expected_paths()
    if paths is None:
        print_result("3 GraPLUS OPA prerequisites", "FAIL", readme_error, fix)
        return False

    missing = []
    for path in paths[:-1]:
        if not path.exists() or not path.is_dir() or count_files(path) == 0:
            missing.append(str(path))
    checkpoint = paths[-1]
    if not checkpoint.exists() or checkpoint.stat().st_size == 0:
        missing.append(str(checkpoint))
    if missing:
        print_result("3 GraPLUS OPA prerequisites", "FAIL", f"missing or empty: {', '.join(missing)}", fix)
        return False
    print_result("3 GraPLUS OPA prerequisites", "PASS", "OPA background/foreground/composite/com_pic_testpos299, OPA_SG, and checkpoint are present")
    return True


def check_naive_outputs():
    fix = (
        "cd graplus\n"
        "./infer_checkpoint.sh eval graplus\n"
        "./infer_checkpoint.sh evaluni graplus\n"
        "cd ..\n"
        "python compose/collect_naive_composites.py"
    )
    eval_images = REPO_ROOT / "data" / "naive" / "eval" / "images"
    eval_csv = REPO_ROOT / "data" / "naive" / "eval" / "eval.csv"
    evaluni_dir = REPO_ROOT / "data" / "naive" / "evaluni"

    missing = []
    if not eval_images.exists() or count_files(eval_images) == 0:
        missing.append(str(eval_images))
    if not evaluni_dir.exists() or count_files(evaluni_dir) == 0:
        missing.append(str(evaluni_dir))
    if not eval_csv.exists():
        missing.append(str(eval_csv))
    if missing:
        print_result("4 naive composites", "FAIL", f"missing or empty: {', '.join(missing)}", fix)
        return False

    image_count = count_files(eval_images)
    csv_rows = count_csv_rows(eval_csv)
    if image_count != csv_rows:
        print_result("4 naive composites", "FAIL", f"image count {image_count} does not match eval.csv row count {csv_rows}", fix)
        return False
    print_result("4 naive composites", "PASS", f"eval/images={image_count}, eval.csv rows={csv_rows}, evaluni present")
    return True


def check_coco_raw():
    fix = (
        "mkdir -p data/coco_raw/annotations && cd data/coco_raw\n"
        "curl -O http://images.cocodataset.org/zips/val2017.zip\n"
        "unzip val2017.zip && rm val2017.zip                         # ~1GB, 5000 images\n"
        "curl -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip\n"
        "unzip -j annotations_trainval2017.zip \"annotations/instances_val2017.json\" -d annotations/\n"
        "rm annotations_trainval2017.zip                              # instances_val2017.json is ~20MB\n"
        "cd ../..\n"
        "python eval/build_fid_reference.py --coco_ann data/coco_raw/annotations/instances_val2017.json \\\n"
        "  --coco_images data/coco_raw/val2017 --out_dir data/coco_fid_ref"
    )
    val_dir = REPO_ROOT / "data" / "coco_raw" / "val2017"
    ann_path = REPO_ROOT / "data" / "coco_raw" / "annotations" / "instances_val2017.json"
    if not val_dir.exists() or not val_dir.is_dir():
        print_result("5 COCO raw data", "MISSING", f"missing directory: {val_dir}", fix)
        return False
    if not ann_path.exists() or ann_path.stat().st_size <= 1_000_000:
        print_result("5 COCO raw data", "FAIL", f"annotation missing or too small: {ann_path}", fix)
        return False
    file_count = count_files(val_dir)
    if file_count != 5000:
        print_result("5 COCO raw data", "FAIL", f"val2017 has {file_count} files, expected 5000", fix)
        return False
    print_result("5 COCO raw data", "PASS", f"val2017 files={file_count}, annotation size={ann_path.stat().st_size} bytes")
    return True


def check_coco_fid_ref():
    fix = "python eval/build_fid_reference.py --coco_ann data/coco_raw/annotations/instances_val2017.json --coco_images data/coco_raw/val2017 --out_dir data/coco_fid_ref"
    ref_dir = REPO_ROOT / "data" / "coco_fid_ref"
    if not ref_dir.exists() or count_files(ref_dir) == 0:
        print_result("6 COCO FID reference", "MISSING", f"missing or empty: {ref_dir}", fix)
        return False
    print_result("6 COCO FID reference", "PASS", f"{count_files(ref_dir)} files in {ref_dir}")
    return True


def run_libcom_probe(model_type, model_cls_name):
    import numpy as np

    from libcom import HarmonyScoreModel, ImageHarmonizationModel

    dummy_img = (np.random.rand(64, 64, 3) * 255).astype("uint8")
    dummy_mask = np.ones((64, 64), dtype="uint8") * 255
    model_cls = ImageHarmonizationModel if model_cls_name == "ImageHarmonizationModel" else HarmonyScoreModel
    model = model_cls(device=0, model_type=model_type)
    return model(dummy_img, dummy_mask)


def check_libcom(skip_libcom_check):
    if skip_libcom_check:
        print_result("7 libcom functional check", "SKIPPED", "requested by --skip_libcom_check")
        return None

    ok = True
    import_exc = None
    try:
        import numpy as np  # noqa: F401
        from libcom import HarmonyScoreModel, ImageHarmonizationModel  # noqa: F401
    except Exception as exc:
        import_exc = exc

    fix = "conda activate semantic-diffuse; rerun this checker after libcom/PyTorch/CUDA are installed and libcom weights can auto-download"
    if import_exc is not None:
        print_result("7 libcom imports", "FAIL", str(import_exc), fix)
        print_result("7 libcom functional check", "FAIL", "imports failed", fix)
        return False

    checks = [
        ("PCTNet", "ImageHarmonizationModel"),
        ("BargainNet", "HarmonyScoreModel"),
    ]
    for model_type, cls_name in checks:
        try:
            run_libcom_probe(model_type, cls_name)
            print_result(f"7 libcom {cls_name}({model_type})", "PASS", "dummy forward call succeeded")
        except Exception as exc:
            ok = False
            print_result(f"7 libcom {cls_name}({model_type})", "FAIL", str(exc), fix)
    if ok:
        print_result("7 libcom functional check", "PASS", "both models instantiated and ran on the dummy pair")
    else:
        print_result("7 libcom functional check", "FAIL", "one or more model checks failed", fix)
    return ok


def check_optional():
    optional_items = [
        ("8 optional harmonized images", REPO_ROOT / "data" / "harmonized" / "pctnet" / "eval" / "images"),
        ("8 optional harmony score CSV", REPO_ROOT / "result" / "metrics" / "harmony_score.csv"),
        ("8 optional dual FID CSV", REPO_ROOT / "result" / "metrics" / "dual_fid.csv"),
        ("8 optional results table", REPO_ROOT / "result" / "metrics" / "results_table.md"),
    ]
    for label, path in optional_items:
        if path.is_dir():
            status = "PASS" if count_files(path) > 0 else "MISSING"
            detail = f"{count_files(path)} files in {path}" if status == "PASS" else f"empty directory: {path}"
        else:
            status = "PASS" if path.exists() and path.is_file() and path.stat().st_size > 0 else "MISSING"
            detail = f"present: {path}" if status == "PASS" else f"missing: {path}"
        print_result(label, f"OPTIONAL {status}", detail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_libcom_check", action="store_true", help="Skip the slow libcom warm-up probe")
    args = parser.parse_args()

    required_checks = [
        check_submodule,
        check_conda_envs,
        check_required_paths,
        check_naive_outputs,
        check_coco_raw,
        check_coco_fid_ref,
        lambda: check_libcom(args.skip_libcom_check),
    ]

    passed = 0
    total = 7 if not args.skip_libcom_check else 6
    for check in required_checks:
        result = check()
        if result is True:
            passed += 1

    check_optional()
    print(f"{passed}/{total} required checks passed")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
