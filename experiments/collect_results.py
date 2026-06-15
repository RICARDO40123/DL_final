#!/usr/bin/env python3
"""扫描 results/ 下所有 test_metrics.json，汇总为 CSV。"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="Collect test_metrics.json into CSV")
    p.add_argument(
        "--results_root",
        type=str,
        default=str(ROOT / "results"),
        help="results directory (default: /home/Final/results)",
    )
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="output CSV path (default: {results_root}/all_results.csv)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_root)
    out_csv = Path(args.output) if args.output else results_dir / "all_results.csv"

    rows = []
    for json_path in sorted(results_dir.glob("*/test_metrics.json")):
        with open(json_path) as f:
            m = json.load(f)
        model = m.get("model", "")
        llm = m.get("llm_mode") or "-"
        if model == "CMUNeXt-LLM" and llm != "-":
            display = f"CMUNeXt-LLM-{llm.capitalize()}"
        elif model in ("CMUNeXt-LLM-AttnPost", "CMUNeXt-LLM-AttnPre") and llm != "-":
            suffix = "AttnPost" if model == "CMUNeXt-LLM-AttnPost" else "AttnPre"
            display = f"CMUNeXt-LLM-{suffix}-{llm.capitalize()}"
        elif model == "U_Net-LLM" and llm != "-":
            display = f"U_Net-LLM-{llm.capitalize()}"
        else:
            display = model
        rows.append({
            "Model": display,
            "LLM": llm,
            "Dataset": m.get("dataset", ""),
            "Epochs": m.get("epochs", ""),
            "Split": m.get("split", "test"),
            "IoU": m.get("IoU", ""),
            "F1": m.get("F1", ""),
            "NumSamples": m.get("num_samples", ""),
            "Source": str(json_path),
        })

    if not rows:
        print(f"No test_metrics.json found under {results_dir}. Run experiments/eval.py first.")
        sys.exit(1)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "Model", "LLM", "Dataset", "Epochs", "Split", "IoU", "F1", "NumSamples", "Source"
        ])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows -> {out_csv}")


if __name__ == "__main__":
    main()
