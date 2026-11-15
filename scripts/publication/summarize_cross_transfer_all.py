#!/usr/bin/env python3

import csv
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean

MODELS = {
    "GCNGRU": "results_composite_holdout",
    "GATGRU": "results_composite_holdout",
    "GConvGRU": "results_reference_holdout",
    "EvolveGCNH": "results_reference_holdout",
    "EvolveGCNO": "results_reference_holdout",
    "DySAT": "results_paper_ports",
    "VGRNN": "results_paper_ports",
    "SMTGNN": "results_smtgnn_matched"
}

NETWORKS = ("causal", "original", "hybrid")

DIRECTIONS = (
    ("Ito_to_Lambert", "DPPIN-Ito", "DPPIN-Lambert"),
    ("Lambert_to_Ito", "DPPIN-Lambert", "DPPIN-Ito")
)

ROOT = Path("results_cross_transfer")
rows = []

for network in NETWORKS:
    for direction, source, target in DIRECTIONS:
        for model, family in MODELS.items():
            for seed in (42, 43, 44):

                transfer_path = (
                    ROOT / network / direction /
                    model / f"seed{seed}" / "result.json"
                )

                reference_path = (
                    Path(family) / network / "static_all" /
                    target / model / f"seed{seed}" / "result.json"
                )

                transfer = json.loads(transfer_path.read_text())
                reference = json.loads(reference_path.read_text())

                actual_source = transfer.get(
                    "source_dataset", transfer.get("source")
                )
                actual_target = transfer.get(
                    "target_dataset", transfer.get("target")
                )

                if actual_source != source or actual_target != target:
                    raise ValueError(
                        f"Incorrect transfer identity: {transfer_path}"
                    )

                if reference["dataset"] != target:
                    raise ValueError(
                        f"Incorrect reference identity: {reference_path}"
                    )

                if reference["network_mode"] != network:
                    raise ValueError("Incorrect reference construction")

                test_targets = [
                    int(step["target_t"])
                    for step in transfer["steps"]
                ]

                if test_targets != list(range(24, 36)):
                    raise ValueError(
                        f"Incorrect test targets in {transfer_path}"
                    )

                ap_t = float(transfer["summary"]["mean_AP"])
                ap_r = float(reference["summary"]["mean_AP"])

                rows.append({
                    "construction": network,
                    "direction": direction,
                    "source": source,
                    "target": target,
                    "model": model,
                    "seed": seed,
                    "transfer_AP": ap_t,
                    "in_domain_AP": ap_r,
                    "AP_difference": ap_t - ap_r,
                    "retention_ratio": ap_t / ap_r,
                    "transfer_result": str(transfer_path),
                    "reference_result": str(reference_path)
                })

if len(rows) != 144:
    raise ValueError(f"Expected 144 results, found {len(rows)}")

ROOT.mkdir(parents=True, exist_ok=True)

with (ROOT / "transfer_detailed.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

groups = defaultdict(list)

for row in rows:
    key = (
        row["construction"],
        row["direction"],
        row["model"]
    )
    groups[key].append(row)

summary = []

for (network, direction, model), group in sorted(groups.items()):
    if len(group) != 3:
        raise ValueError(f"Incomplete seed group: {network}/{direction}/{model}")

    transfer_ap = mean(x["transfer_AP"] for x in group)
    reference_ap = mean(x["in_domain_AP"] for x in group)

    summary.append({
        "construction": network,
        "direction": direction,
        "model": model,
        "n_seeds": len(group),
        "transfer_AP": transfer_ap,
        "in_domain_AP": reference_ap,
        "AP_difference": transfer_ap - reference_ap,
        "retention_ratio": transfer_ap / reference_ap
    })

with (ROOT / "transfer_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

print("COMPLETE")
print("Seed-level results:", len(rows))
print("Three-seed summaries:", len(summary))
print("Saved:", ROOT / "transfer_detailed.csv")
print("Saved:", ROOT / "transfer_summary.csv")

print("\nCAUSAL CONSTRUCTION")
for row in summary:
    if row["construction"] != "causal":
        continue
    print(
        f"{row['direction']:17s} "
        f"{row['model']:12s} "
        f"Transfer={row['transfer_AP']:.6f} "
        f"In-domain={row['in_domain_AP']:.6f} "
        f"Delta={row['AP_difference']:+.6f} "
        f"Retention={100*row['retention_ratio']:.2f}%"
    )
