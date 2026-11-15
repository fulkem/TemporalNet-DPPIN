#!/usr/bin/env python3
"""Full-budget, training-time information ablations on the two composites.

No manipulation of test labels, and no reuse of full-input checkpoints.
No-topology leaves self loops in the GCN/GAT operator as in Graph(empty,...).
No-edge removes the shared decoder's current edge weight on train, val, test.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from dppin.data import NAMES
from dppin.protocol import PROTOCOL_ID

MODELS = ('GCNGRU', 'GATGRU')
NETWORKS = ('original', 'causal', 'hybrid')
SEEDS = (42, 43, 44)
ABLATIONS = ('no_topology', 'no_edge_weight', 'neither')


def plan(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['task_id', 'network', 'dataset',
                                               'model', 'seed', 'input_ablation'],
                                lineterminator='\n')
        writer.writeheader()
        for net in NETWORKS:
            for ds in NAMES:
                for model in MODELS:
                    for seed in SEEDS:
                        for ablation in ABLATIONS:
                            writer.writerow(dict(task_id=count, network=net, dataset=ds,
                                                 model=model, seed=seed,
                                                 input_ablation=ablation))
                            count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='configs/matched_controls_manifest.csv')
    a = parser.parse_args()
    count = plan(a.output)
    assert count == 648
    print(json.dumps(dict(planned=count, array_elements=47, group_size=14,
                          concurrency=8, protocol=PROTOCOL_ID, models=MODELS,
                          ablations=ABLATIONS, output=a.output), indent=2))


if __name__ == '__main__':
    main()
