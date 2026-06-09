#!/usr/bin/env python3
"""扫描 results/ 下所有 test_metrics.json，汇总为 CSV。"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_CSV = RESULTS / "all_results.csv"


def main():
    rows = []
    for json_path in sorted(RESULTS.glob("*/test_metrics.json")):
        with open(json_path) as f:
            m = json.load(f)
        model = m.get("model", "")
        llm = m.get("llm_mode") or "-"
        if model == "CMUNeXt-LLM" and llm != "-":
            display = f"CMUNeXt-LLM-{llm.capitalize()}"
        else:
            display = model
        rows.append({
            "Model": display,
            "LLM": llm,
            "Dataset": m.get("dataset", ""),
            "Split": m.get("split", "test"),
            "IoU": m.get("IoU", ""),
            "F1": m.get("F1", ""),
            "NumSamples": m.get("num_samples", ""),
            "Source": str(json_path),
        })

    if not rows:
        print("No test_metrics.json found. Run experiments/eval.py first.")
        sys.exit(1)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "Model", "LLM", "Dataset", "Split", "IoU", "F1", "NumSamples", "Source"
        ])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows -> {OUT_CSV}")


if __name__ == "__main__":
    main()
