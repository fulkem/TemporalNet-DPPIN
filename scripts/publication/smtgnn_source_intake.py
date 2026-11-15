#!/usr/bin/env python3
"""Inspect the *actual* Dileo/Sottoriva SM-TGNN author-code ZIP and export DPPIN.

This is a reproducibility bridge, NOT an undocumented replacement for SM-TGNN.
A model adapter can only be written after inspecting the real author source.
Test labels deliberately stay out of exported testing NPZ files.
"""
from __future__ import annotations
import argparse,hashlib,json,re,zipfile,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dppin.data import NAMES,load
from dppin.protocol import PROTOCOL_ID
from scripts.publication.smtgnn_bridge import export

SOURCE='https://anonymous.4open.science/r/tgl-ppi-4886/README.md'


def inspect_zip(path,output):
    path=Path(path);out=Path(output)
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    with zipfile.ZipFile(path) as z:
        bad=z.testzip()
        if bad:raise ValueError(f'Corrupt file {bad}')
        names=[n for n in z.namelist() if not n.endswith('/')]
        if not names or len(names)>20000:raise ValueError('Empty or excessively large source archive')
        if any(n.startswith('/') or '..' in Path(n).parts for n in names):
            raise ValueError('Unsafe source archive path')
        code=[n for n in names if Path(n).suffix.lower() in ('.py','.ipynb')]
        if len(code)<1:raise ValueError('No Python source files in supplied archive')
        # This is an inventory, not architecture or provenance equivalence proof.
        entries=[]
        for n in code:
            info=z.getinfo(n)
            if info.file_size>3*1024*1024:continue
            b=z.read(n)
            raw=b.decode('utf8',errors='replace')
            lines=[line for line in raw.splitlines() if re.search(r'\b(class|def)\s+[^(:]*(Memory|State|TGNN|GNN)',line,re.I)]
            entries.append(dict(file=n,sha256=hashlib.sha256(b).hexdigest(),
                 possible_state_memory_definitions=lines[:20]))
        manifests=[n for n in names if Path(n).name.lower() in ('requirements.txt','environment.yml','environment.yaml','pyproject.toml','readme.md','readme')]
        result=dict(author_code_claim='UNVERIFIED: source audit only, not matched SM-TGNN training',
            reference_link=SOURCE,archive_filename=path.name,archive_sha256=sha,
            total_files=len(names),python_code_files=len(code),source_entries=entries,
            dependency_and_readme_files=manifests,
            next_step='Manually inspect source, locate architecture/data loader/trainer, adapt to frozen cycle-held-out test; then verify numerical provenance')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
    return result


def export_all(root,output,networks=('causal',)):
    root,output=map(Path,(root,output))
    manifest=[]
    for network in networks:
        for name in NAMES:
            d=load(root/f'data/processed_cycle_holdout_{network}/{name}.npz')
            if d.protocol_id!=PROTOCOL_ID or d.network_mode!=network:
                raise ValueError('Mismatched DPPIN protocol/construction')
            dest=output/network/name
            n=export(d,dest)
            manifest.append(dict(network=network,dataset=name,records=n,protocol=d.protocol_id,
                         source_hash=d.source_hash,manifest=str(dest/'manifest.json')))
    output.mkdir(parents=True,exist_ok=True)
    (output/'source_export_status.json').write_text(json.dumps(dict(
        protocol=PROTOCOL_ID,rows=manifest,
        information_policy='test_t*.npz have no target labels; all 12 test targets 24..35; no online gradient updates allowed during testing',
        implementation='Author SM-TGNN adaptation PENDING until real author code inspected'),indent=2))
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--source-zip',help='ZIP you downloaded from the actual Anonymous GitHub link')
    group.add_argument('--export-data',action='store_true',help='Export protocol-safe author-model inputs')
    p.add_argument('--output',default='results_publication/smtgnn_author_bridge')
    p.add_argument('--root',default='.')
    p.add_argument('--networks',default='causal',help='Comma separated original,causal,hybrid')
    args=p.parse_args()
    if args.source_zip:
        result=inspect_zip(args.source_zip,Path(args.output)/'author_source_inventory.json')
        print('Author ZIP inventoried, not yet trained:',result['archive_sha256'])
    else:
        print('Safely exported',len(export_all(args.root,args.output,tuple(args.networks.split(',')))),'datasets')
