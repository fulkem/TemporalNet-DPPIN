#!/usr/bin/env python3
"""Independent cross-check of generated plot-data files against numbers printed in the manuscript.

Unlike the plotting functions, this verification-only script contains expected values
(rounded to four decimal places, as printed). It never supplies plot data.

Checks with --main-dir only:
  Table 2 macro AP (15 cells), Table 3 topology effects (6), and the target-31/32
  AP and candidate-prevalence values quoted in the main text (Results, Fig. 4).
Additional checks with --supp-dir (all required; missing files fail):
  Supplementary Fig. S1 contrasts and intervals quoted in the main text,
  the transfer gap range/median/sign count and 7/48 seed-noise comparison
  (main text and Supplementary Fig. S2), and the GO correction totals (Table S6 text).
Additional checks with --paired-errors:
  target-32 disappearing-edge false-positive excess and top-K precision (main text).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

TOL = 0.000051  # four-decimal rounding as printed in the manuscript

EXPECTED_AP={
 ('original','GCN-GRU'):.1843,('causal','GCN-GRU'):.2056,('hybrid','GCN-GRU'):.1702,
 ('original','GAT-GRU'):.1793,('causal','GAT-GRU'):.2058,('hybrid','GAT-GRU'):.1636,
 ('original','SM-TGNN (adapted)'):.1669,('causal','SM-TGNN (adapted)'):.1842,('hybrid','SM-TGNN (adapted)'):.1514,
 ('original','Seasonal rule (hard)'):.1532,('causal','Seasonal rule (hard)'):.2222,('hybrid','Seasonal rule (hard)'):.1532,
 ('original','Seasonal rule (soft)'):.1925,('causal','Seasonal rule (soft)'):.2626,('hybrid','Seasonal rule (soft)'):.1915
}
EXPECTED_TOPO={('original','GCN-GRU'):.0137,('causal','GCN-GRU'):-.0017,('hybrid','GCN-GRU'):.0055,
               ('original','GAT-GRU'):.0146,('causal','GAT-GRU'):.0029,('hybrid','GAT-GRU'):.0034}
# Main-text Results, causal targets 31 and 32 (also Fig. 4 and Supplementary Table S5).
EXPECTED_TRANSITION_AP={('GCN-GRU',31):.6549,('GCN-GRU',32):.1453,
                        ('GAT-GRU',31):.6460,('GAT-GRU',32):.1518}
EXPECTED_PREVALENCE={31:.2413,32:.0608}
# Supplementary Fig. S1 values quoted in the main text: (mean, low, high); None = not quoted.
EXPECTED_S1={('GCNGRU',31):(.0205,None,None),('GCNGRU',32):(-.0652,-.1030,-.0295),
             ('GATGRU',31):(.0204,None,None),('GATGRU',32):(-.0522,-.0825,-.0244)}
# Main-text transfer paragraph and Supplementary Fig. S2.
EXPECTED_TRANSFER={'min':-.0323,'max':.0310,'median':-.0028,'n_negative':27,'n_groups':48,
                   'median_target_sd':.0086,'n_exceed':7}
EXPECTED_GO=(9322,105,102,82)
# Main-text target-32 edge-error paragraph (checkpoint replay, data_inputs/paired_edge_error_contrasts.csv):
# (expected value, tolerance for the printed precision).
EXPECTED_EDGE={('GCNGRU','extra_disappearing_FP_full'):(352.5,.051),
               ('GATGRU','extra_disappearing_FP_full'):(314.7,.051),
               ('GCNGRU','full_precision_at_K'):(.1799,TOL),('GCNGRU','masked_precision_at_K'):(.2675,TOL),
               ('GATGRU','full_precision_at_K'):(.1907,TOL),('GATGRU','masked_precision_at_K'):(.2565,TOL)}


def close(found,expected):
    return abs(float(found)-expected)<=TOL


def fail(msg):
    raise SystemExit('FAILED '+msg)


def need(path):
    if not path.is_file():
        fail(f'missing required file {path}')
    return path


def check_main(d):
    macro=pd.read_csv(need(d/'macro_AP_bootstrap.csv'))
    topo=pd.read_csv(need(d/'topology_bootstrap.csv'))
    trans=pd.read_csv(need(d/'causal_transition_macro_AP.csv'))
    prev=pd.read_csv(need(d/'causal_positive_prevalence.csv'))
    for (reg,model),exp in EXPECTED_AP.items():
        row=macro[(macro.regime==reg)&(macro.model==model)]
        if len(row)!=1 or not close(row.iloc[0].AP,exp):
            fail(f'AP: {reg}/{model}: expected {exp}, found {row.AP.tolist()}')
    for (reg,model),exp in EXPECTED_TOPO.items():
        row=topo[(topo.regime==reg)&(topo.model==model)]
        if len(row)!=1 or not close(row.iloc[0].delta,exp):
            fail(f'topology: {reg}/{model}: expected {exp}, found {row.delta.tolist()}')
    for (model,target),exp in EXPECTED_TRANSITION_AP.items():
        row=trans[(trans.model==model)&(trans.target==target)]
        if len(row)!=1 or not close(row.iloc[0].AP,exp):
            fail(f'transition AP: {model}/target {target}: expected {exp}, found {row.AP.tolist()}')
    for target,exp in EXPECTED_PREVALENCE.items():
        row=prev[prev.target==target]
        if len(row)!=1 or not close(row.iloc[0].prevalence,exp):
            fail(f'prevalence: target {target}: expected {exp}, found {row.prevalence.tolist()}')
    return len(EXPECTED_AP),len(EXPECTED_TOPO),len(EXPECTED_TRANSITION_AP)+len(EXPECTED_PREVALENCE)


def check_supp(d):
    s1=pd.read_csv(need(d/'SFig_2_bootstrap_summary.csv'))
    n_s1=0
    for (model,target),values in EXPECTED_S1.items():
        row=s1[(s1.raw_model==model)&(s1.target==target)]
        if len(row)!=1:
            fail(f'Supplementary Fig. S1: no unique row for {model}/target {target}')
        for col,exp in zip(('mean','low','high'),values):
            if exp is None: continue
            n_s1+=1
            if not close(row.iloc[0][col],exp):
                fail(f'Supplementary Fig. S1 {col}: {model}/target {target}: expected {exp}, found {row.iloc[0][col]}')
    gaps=pd.read_csv(need(d/'SFig_3_transfer_input.csv')).AP_difference
    noise=json.loads(need(d/'SFig_3_noise_summary.json').read_text())
    found={'min':gaps.min(),'max':gaps.max(),'median':gaps.median(),'n_negative':int((gaps<0).sum()),
           'n_groups':len(gaps),'median_target_sd':noise['median_target_trained_seed_sd'],
           'n_exceed':int(noise['groups_exceeding_twice_own_sd'])}
    for key,exp in EXPECTED_TRANSFER.items():
        ok=(found[key]==exp) if isinstance(exp,int) else close(found[key],exp)
        if not ok:
            fail(f'transfer {key}: expected {exp}, found {found[key]}')
    go_json=d/'GO_FDR_QC_ONLY.json'
    go_txt=d/'SFig_5_GO_correction_totals.txt'  # legacy v1 output name
    if go_json.is_file():
        g=json.loads(go_json.read_text())
        go=(g['tests'],g['positive_within_group'],g['positive_all_test'],g['positive_intersection'])
    elif go_txt.is_file():
        g=dict(line.strip().split('=') for line in go_txt.read_text().splitlines())
        go=(int(g['all_tests']),int(g['positive_within_q05']),int(g['positive_global_q05']),int(g['positive_both']))
    else:
        fail(f'missing GO QC output in {d} (run with --go-enrichment)')
    if tuple(go)!=EXPECTED_GO:
        fail(f'GO totals: expected {EXPECTED_GO}, found {go}')
    return n_s1,len(EXPECTED_TRANSFER)


def check_edges(path):
    d=pd.read_csv(need(path))
    e=d[(d.network=='causal')&(d.condition=='no_topology')&(d.target_t==32)&
        d.model.isin(['GCNGRU','GATGRU'])]
    if len(e)!=72 or e.groupby(['model','dataset']).size().ne(3).any():
        fail(f'edge errors: expected 2 models x 12 priors x 3 seeds at causal target 32, found {len(e)} rows')
    cols=sorted({c for _,c in EXPECTED_EDGE})
    # Average seeds within each PPI prior, then across the twelve priors.
    m=e.groupby(['model','dataset'])[cols].mean().groupby('model').mean()
    for (model,col),(exp,tol) in EXPECTED_EDGE.items():
        if abs(float(m.loc[model,col])-exp)>tol:
            fail(f'edge errors {col}: {model}: expected {exp}, found {m.loc[model,col]}')
    return len(EXPECTED_EDGE)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--main-dir',required=True,type=Path)
    p.add_argument('--supp-dir',type=Path)
    p.add_argument('--paired-errors',type=Path,
                   help='data_inputs/paired_edge_error_contrasts.csv; checks the target-32 edge-error numbers')
    a=p.parse_args()
    n_ap,n_topo,n_trans=check_main(a.main_dir)
    print(f'PASS: {n_ap} Table 2 AP cells, {n_topo} Table 3 topology effects, '
          f'{n_trans} target-31/32 AP and prevalence values.')
    if a.supp_dir:
        n_s1,n_tr=check_supp(a.supp_dir)
        print(f'PASS: {n_s1} Supplementary Fig. S1 values quoted in the main text, '
              f'{n_tr} transfer/seed-noise values, GO totals {EXPECTED_GO}.')
    else:
        print('Supplementary checks skipped: pass --supp-dir to verify Figs S1/S2 and GO totals.')
    if a.paired_errors:
        print(f'PASS: {check_edges(a.paired_errors)} target-32 edge-error and top-K precision values.')
    else:
        print('Edge-error checks skipped: pass --paired-errors to verify the target-32 counts.')
    print('No expected numerical values are used during plotting.')


if __name__=='__main__':main()
