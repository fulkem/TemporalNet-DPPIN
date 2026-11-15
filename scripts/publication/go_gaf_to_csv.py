#!/usr/bin/env python3
"""Convert official GO GAF (2.x, optionally .gz) into gene/go_id CSV.

No network access or inferred annotation. Includes SGD symbols, DB object IDs,
and official synonyms. Filter NOT annotations, exact rows only. Record the source
snapshot for reproducibility. Join success must be inspected by the researcher.
"""
import argparse,csv,gzip,hashlib
from pathlib import Path

def convert(src, out):
    opener = gzip.open if str(src).endswith('.gz') else open
    pairs=set(); n=0
    with opener(src,'rt',encoding='utf8') as f:
        for line in f:
            if not line.strip() or line.startswith('!'):continue
            fields=line.rstrip('\n').split('\t')
            if len(fields)<15:raise ValueError('Not a GAF 2.x file')
            if fields[0] not in ('SGD','UniProtKB'):continue
            if 'NOT' in fields[3].split('|'):continue
            for ident in [fields[1],fields[2]]+fields[10].split('|'):
                if ident.strip():pairs.add((ident.strip(),fields[4]))
            n+=1
    dst=Path(out);dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['gene','go_id']);w.writerows(sorted(pairs))
    sha=hashlib.sha256(Path(src).read_bytes()).hexdigest()
    (dst.parent/(dst.name+'.source.txt')).write_text(f'GAF file: {src}\nSHA256: {sha}\nGAF annotations considered: {n}\n')
    return len(pairs)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('gaf');ap.add_argument('output');a=ap.parse_args()
    print(convert(a.gaf,a.output),'mapped gene/GO pairs')
