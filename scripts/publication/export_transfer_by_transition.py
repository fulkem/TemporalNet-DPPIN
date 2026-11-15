#!/usr/bin/env python3
"""Reconstruct transfer_by_transition.csv from saved transfer and reference result.json files.

Requires the full saved result directory trees, not just the three released
summary CSVs. No training, inference or checkpoint loading is performed.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

COLUMNS = (
    "construction", "direction", "model", "seed", "target_t",
    "transfer_AP", "in_domain_AP", "AP_difference",
    "prevalence", "n_candidates", "positives",
)

def make_rows(project_root: Path, detailed_csv: Path):
    with detailed_csv.open(newline="", encoding="utf-8") as f:
        detailed = list(csv.DictReader(f))
    if len(detailed) != 144:
        raise ValueError(f"Expected 144 transfer records, found {len(detailed)}")
    rows = []
    for record in detailed:
        transfer_file = project_root / record["transfer_result"]
        reference_file = project_root / record["reference_result"]
        for path in (transfer_file, reference_file):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing original result JSON: {path}. "
                    "Restore saved result trees; summary CSVs alone are insufficient."
                )
        transfer = json.loads(transfer_file.read_text(encoding="utf-8"))
        reference = json.loads(reference_file.read_text(encoding="utf-8"))
        ts = {int(s["target_t"]): s for s in transfer["steps"]}
        rs = {int(s["target_t"]): s for s in reference["steps"]}
        if set(ts) != set(range(24, 36)) or set(rs) != set(range(24, 36)):
            raise ValueError(f"Incorrect test timestamps in {transfer_file}")
        for t in range(24, 36):
            a, b = ts[t], rs[t]
            for field in ("n_candidates", "positives", "prevalence"):
                if not math.isclose(float(a[field]), float(b[field]), rel_tol=0, abs_tol=1e-12):
                    raise ValueError(
                        f"Target candidate mismatch at t={t} for {record['model']}: {field}"
                    )
            transfer_ap = float(a["AP"])
            reference_ap = float(b["AP"])
            rows.append({
                "construction": record["construction"],
                "direction": record["direction"],
                "model": record["model"],
                "seed": int(record["seed"]),
                "target_t": t,
                "transfer_AP": transfer_ap,
                "in_domain_AP": reference_ap,
                "AP_difference": transfer_ap - reference_ap,
                "prevalence": float(b["prevalence"]),
                "n_candidates": int(b["n_candidates"]),
                "positives": int(b["positives"]),
            })
    if len(rows) != 1728:
        raise ValueError(f"Expected 1728 transition rows, got {len(rows)}")
    return rows

def write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

def check_rows(expected: Path, rows):
    with expected.open(newline="", encoding="utf-8") as f:
        prior = list(csv.DictReader(f))
    if len(prior) != len(rows):
        raise ValueError("Existing transition table has different row count")
    for i, (a, b) in enumerate(zip(rows, prior)):
        for key in COLUMNS:
            if key in ("construction", "direction", "model", "seed", "target_t"):
                if str(a[key]) != str(b[key]):
                    raise ValueError(f"Row {i}, {key}: identity mismatch")
            elif not math.isclose(float(a[key]), float(b[key]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Row {i}, {key}: numeric mismatch")
    print(f"Verified {len(rows)} rows against {expected}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="Original project root containing the saved result trees")
    parser.add_argument("--detailed", type=Path,
                        default=Path("results_cross_transfer/transfer_detailed.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("results_cross_transfer/transfer_by_transition.csv"))
    parser.add_argument("--verify-against", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    detailed = args.detailed if args.detailed.is_absolute() else root / args.detailed
    rows = make_rows(root, detailed)
    if args.verify_against:
        expected = args.verify_against
        if not expected.is_absolute():
            expected = root / expected
        check_rows(expected, rows)
    output = args.output if args.output.is_absolute() else root / args.output
    write_rows(output, rows)
    print(f"Wrote {len(rows)} rows to {output}")

if __name__ == "__main__":
    main()
