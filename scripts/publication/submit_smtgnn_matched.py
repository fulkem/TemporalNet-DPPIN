#!/usr/bin/env python3
"""Plan or submit pinned SM-TGNN author-class adaptation on VALAR (dry-run default)."""
import argparse,csv,os,subprocess,sys
from pathlib import Path

MODELS=('original','causal','hybrid')
DATASETS=('DPPIN-Babu','DPPIN-Breitkreutz','DPPIN-Gavin','DPPIN-Hazbun','DPPIN-Ho',
          'DPPIN-Ito','DPPIN-Krogan(LCMS)','DPPIN-Krogan(MALDI)','DPPIN-Lambert',
          'DPPIN-Tarassov','DPPIN-Uetz','DPPIN-Yu')
SEEDS=(42,43,44)

def prepare(root,archive):
    import zipfile,hashlib,ast
    assert Path(archive).is_file(),f'Author ZIP missing: {archive}'
    with zipfile.ZipFile(archive) as z:
        models=[n for n in z.namelist() if n.endswith('/models.py') or n=='models.py']
        assert len(models)==1,'Expected exactly one models.py in SM-TGNN archive'
        classes=[n.name for n in ast.parse(z.read(models[0]).decode('utf-8-sig')).body if isinstance(n,ast.ClassDef)]
        assert 'TGNNMEM' in classes,'Archive does not contain original TGNNMEM'
    import torch
    assert torch.version.cuda is not None,'Active environment is CPU-only; cannot submit A40 job'
    for net in MODELS:
        for d in DATASETS:
            assert (root/'data'/f'processed_cycle_holdout_{net}'/f'{d}.npz').is_file(),f'Missing {net}/{d}'
    return hashlib.sha256(Path(archive).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--author-zip',default=str(Path.home()/'tgl-ppi-4886.zip'))
    p.add_argument('--submit',action='store_true')
    p.add_argument('--gpu',default='ampere_a40')
    p.add_argument('--partition',default='ai')
    p.add_argument('--time',default='06:00:00')
    p.add_argument('--concurrency',type=int,default=8)
    a=p.parse_args()
    root=Path.cwd();(root/'configs').mkdir(exist_ok=True);(root/'logs').mkdir(exist_ok=True)
    sha=prepare(root,a.author_zip)
    path=root/'configs'/'smtgnn_matched_manifest.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['network','dataset','seed'])
        writer.writeheader();writer.writerows([{'network':n,'dataset':d,'seed':s}
                                                  for n in MODELS for d in DATASETS for s in SEEDS])
    cmd=['sbatch','--parsable',f'--array=0-35%{a.concurrency}',f'--partition={a.partition}',
         f'--gres=gpu:{a.gpu}:1',f'--time={a.time}',
         '--export=ALL,SMTGNN_AUTHOR_ZIP='+str(Path(a.author_zip).resolve())+',SMTGNN_MANIFEST='+str(path),
         'slurm/smtgnn_matched_array.sbatch']
    print('Author archive SHA256:',sha,flush=True)
    print('108 runs = 36 elements x 3 seeds, max',a.concurrency,'GPUs',flush=True)
    print('Plan:',' '.join(cmd),flush=True)
    if a.submit:
        result=subprocess.run(cmd,capture_output=True,text=True,check=True)
        out=result.stdout.strip()
        assert out.split(';')[0].isdigit(),f'Unexpected sbatch output: {out}'
        print('Submitted:',out,flush=True)
    else:print('DRY RUN ONLY: add --submit after checking the plan',flush=True)

if __name__=='__main__':main()
