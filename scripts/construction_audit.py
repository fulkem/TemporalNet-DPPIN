#!/usr/bin/env python3
"""CPU-only generator-dependence report, separate from forecasting benchmarks."""
import argparse
from pathlib import Path
from dppin.data import NAMES, load
from dppin.construction_audit import write_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed', default='data/processed_cycle_holdout_original')
    p.add_argument('--output', default='results_cycle_holdout/construction_audit.csv')
    a=p.parse_args()
    datasets = [load(Path(a.processed)/f'{name}.npz') for name in NAMES]
    count=write_report(datasets,a.output)
    print(f'Wrote {count} generator intervention comparisons to {a.output}')


if __name__ == '__main__':
    main()
