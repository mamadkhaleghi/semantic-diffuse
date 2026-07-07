"""Run in the `semantic-diffuse` conda env."""

from pathlib import Path

import pandas as pd


def warn_missing(path):
    print(f"Warning: missing {path}, skipping")


def fmt_float(value, digits=3):
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def render_fixed_width_table(rows, headers):
    widths = {}
    for header in headers:
        widths[header] = len(header)
    for row in rows:
        for header in headers:
            widths[header] = max(widths[header], len(str(row.get(header, ""))))

    def format_row(row):
        cells = [str(row.get(header, "")).ljust(widths[header]) for header in headers]
        return " | ".join(cells)

    print(format_row({header: header for header in headers}))
    print("-+-".join("-" * widths[header] for header in headers))
    for row in rows:
        print(format_row(row))


def write_markdown_table(rows, headers, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        handle.write("| " + " | ".join(headers) + " |\n")
        handle.write("| " + " | ".join("---" for _ in headers) + " |\n")
        for row in rows:
            handle.write("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |\n")


def load_placement_row():
    return {
        "metric": "Placement metrics (Mean IoU / Center Distance / Scale Ratio / % > 50 IoU)",
        "computed on": "GraPLUS OPA test split (thesis citation, not recomputed)",
        "what it tells you": "cited unchanged from thesis — this project doesn't touch placement",
        "how to use it": "Use as a placement sanity baseline only; do not attribute changes to harmonization",
        "value": "Mean IoU 0.921; Center Distance 0.203; Scale Ratio 141.77; %>50 IoU 16.5%",
    }


def load_lpips_row(eval_csv):
    if not eval_csv.exists():
        warn_missing(eval_csv)
        return None

    df = pd.read_csv(eval_csv)
    if "lpips_dist_avg" not in df.columns:
        print(f"Warning: missing lpips_dist_avg in {eval_csv}, skipping")
        return None

    valid = df.dropna(subset=["lpips_dist_avg"])
    if valid.empty:
        print(f"Warning: no LPIPS row found in {eval_csv}, skipping")
        return None

    row = valid.iloc[-1]
    value = fmt_float(row["lpips_dist_avg"], digits=3)
    stderr = fmt_float(row.get("lpips_stderr"), digits=6)
    return {
        "metric": "LPIPS (Variety)",
        "computed on": "graplus/result/graplus/evaluni/21/",
        "what it tells you": "placement diversity sanity check from the unchanged GraPLUS baseline",
        "how to use it": "Treat as a stability check; this sequel should not be expected to move it",
        "value": f"{value} ± {stderr}",
    }


def load_harmony_rows(path):
    if not path.exists():
        warn_missing(path)
        return []

    df = pd.read_csv(path)
    required = {"score_before", "score_after", "delta"}
    if not required.issubset(df.columns):
        print(f"Warning: {path} is missing one of {sorted(required)}, skipping")
        return []

    valid = df.dropna(subset=["score_before", "score_after", "delta"])
    if valid.empty:
        print(f"Warning: no valid rows found in {path}, skipping")
        return []

    mean_before = valid["score_before"].mean()
    mean_after = valid["score_after"].mean()
    mean_delta = valid["delta"].mean()
    improved = (valid["delta"] > 0).mean() * 100.0
    return [
        {
            "metric": "Harmony score",
            "computed on": "paired before/after composites and shared masks",
            "what it tells you": "how much the harmonizer improves libcom's harmony scorer",
            "how to use it": "Higher after and positive delta are better on the same composites",
            "value": (
                f"mean_before={fmt_float(mean_before, 6)}, "
                f"mean_after={fmt_float(mean_after, 6)}, "
                f"mean_delta={fmt_float(mean_delta, 6)}, "
                f"improved={improved:.1f}%"
            ),
        }
    ]


def load_dual_fid_rows(path):
    if not path.exists():
        warn_missing(path)
        return []

    df = pd.read_csv(path)
    required = {"harmonized_dir", "legacy_fid", "real_photo_fid"}
    if not required.issubset(df.columns):
        print(f"Warning: {path} is missing one of {sorted(required)}, skipping")
        return []

    rows = []
    for _, row in df.dropna(subset=["harmonized_dir", "legacy_fid", "real_photo_fid"]).iterrows():
        rows.append(
            {
                "metric": "Dual FID",
                "computed on": str(row["harmonized_dir"]),
                "what it tells you": "legacy FID compares to the unharmonized OPA reference; real-photo FID measures photorealism",
                "how to use it": "Use legacy FID as a compatibility check and real-photo FID as the actual harmonization target",
                "value": (
                    f"legacy={fmt_float(row['legacy_fid'], 4)}, "
                    f"real_photo={fmt_float(row['real_photo_fid'], 4)}"
                ),
            }
        )
    return rows


def main():
    headers = ["metric", "computed on", "what it tells you", "how to use it", "value"]
    rows = [load_placement_row()]

    lpips_row = load_lpips_row(Path("graplus/result/graplus/eval_metrics_graplus.csv"))
    if lpips_row is not None:
        rows.append(lpips_row)

    rows.extend(load_harmony_rows(Path("result/metrics/harmony_score.csv")))
    rows.extend(load_dual_fid_rows(Path("result/metrics/dual_fid.csv")))

    out_path = Path("result/metrics/results_table.md")
    write_markdown_table(rows, headers, out_path)
    render_fixed_width_table(rows, headers)
    print(f"Saved results table to: {out_path}")


if __name__ == "__main__":
    main()
