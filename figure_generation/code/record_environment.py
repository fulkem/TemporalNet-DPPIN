#!/usr/bin/env python3
"""Capture reproducibility-critical versions at figure-generation time."""
from __future__ import annotations
import argparse
import importlib.metadata as md
import json
import platform
from pathlib import Path

REQUIRED = ("numpy", "pandas", "matplotlib")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outdir", type=Path, required=True)
    a=p.parse_args(); a.outdir.mkdir(parents=True, exist_ok=True)
    versions={name:md.version(name) for name in REQUIRED}
    record={"python":platform.python_version(),"implementation":platform.python_implementation(),
            "packages":versions,"platform":platform.system()+" "+platform.machine(),
            "note":"Captured from the interpreter used to regenerate the figures; not a claim about other hosts."}
    (a.outdir/"figure_environment_versions.json").write_text(json.dumps(record,indent=2)+"\n")
    (a.outdir/"requirements.figure-pinned.txt").write_text("".join(f"{name}=={version}\n" for name,version in versions.items()))
    print("Recorded figure environment:",versions,"Python",record["python"])

if __name__ == "__main__":main()
