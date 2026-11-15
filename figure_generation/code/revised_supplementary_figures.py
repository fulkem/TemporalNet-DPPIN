#!/usr/bin/env python3
"""Supplementary figures for the DPPIN temporal PPI forecasting study.

SF2: paired, target-wise causal topology effect (Supplementary Fig. S1).
SF3: Ito/Lambert transfer gaps with a per-group seed-SD comparison (Supplementary Fig. S2).
SF1: dataset-level AP heatmaps with a sequential palette (not in the article).
GO: false-discovery-rate QC of the GO tests (no figure; Supplementary Table S6 reports the counts).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from main_result_figures import ingest, bootstraps, style, save, MAIN, CONSTR

MAIN_ORDER=['GCN-GRU','GAT-GRU','SM-TGNN (adapted)','GConvGRU',
            'EvolveGCN-O','DySAT (adapted)','EvolveGCN-H','VGRNN (adapted)']


def bootstrap_by_dataset(df, group_cols, value, seed=2026, reps=10000):
    rows=[]
    for grp,g in df.groupby(group_cols,sort=True):
        vals=g.sort_values('dataset')[value].to_numpy(dtype=float)
        if len(vals)!=12:
            raise ValueError(f'Expected 12 source-prior values for {grp}, got {len(vals)}')
        rng=np.random.default_rng(seed)
        draw=vals[rng.integers(0,12,size=(reps,12))].mean(axis=1)
        keys=grp if isinstance(grp,tuple) else (grp,)
        record=dict(zip(group_cols,keys))
        record.update(mean=float(vals.mean()),low=float(np.quantile(draw,.025)),
                      high=float(np.quantile(draw,.975)))
        rows.append(record)
    return pd.DataFrame(rows)


def sf1_dataset_heatmaps(dataset_AP,out):
    """Sequential blue AP colormap on a COMMON scale for all three constructions."""
    subset=dataset_AP[dataset_AP.model.isin(MAIN_ORDER)]
    hi=float(subset.AP.max())
    datasets=sorted(subset.dataset.unique())
    if len(datasets)!=12: raise ValueError(f'Expected 12 datasets, got {len(datasets)}')
    for reg in CONSTR:
        table=subset[subset.regime==reg].pivot(index='model',columns='dataset',values='AP')
        table=table.reindex(index=MAIN_ORDER,columns=datasets)
        if table.isna().any().any():raise ValueError(f'Missing {reg} model/dataset AP')
        fig,ax=plt.subplots(figsize=(178/25.4,82/25.4))
        fig.subplots_adjust(left=.19,right=.915,top=.965,bottom=.26)
        im=ax.imshow(table.to_numpy(),aspect='auto',vmin=0,vmax=hi,cmap='Blues')
        ax.set_xticks(range(12),[x.replace('DPPIN-','') for x in datasets],
                      rotation=55,ha='right',fontsize=6.9)
        ax.set_yticks(range(8),MAIN_ORDER,fontsize=7.2)
        ax.tick_params(length=0)
        cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.018)
        cb.set_label('Mean test AP (shared 0-to-max scale)',fontsize=7.1)
        cb.ax.tick_params(labelsize=7)
        save(fig,out/f'SFig_1_dataset_AP_{reg}')
        table.to_csv(out/f'SFig_1_dataset_AP_{reg}.csv')


def sf2_temporal_topology(ts,out):
    """Full-minus-no-topology paired AP by target, descriptive source-prior bootstrap."""
    full=ts[(ts.kind=='main')&(ts.regime=='causal')&
            ts.raw_model.isin(['GCNGRU','GATGRU'])]
    mask=ts[(ts.kind=='control')&(ts.regime=='causal')&
            ts.raw_model.isin(['GCNGRU','GATGRU'])&(ts['mask']=='no_topology')]
    keys=['regime','dataset','raw_model','seed','target']
    m=full.merge(mask,on=keys,validate='one_to_one',suffixes=('_full','_masked'))
    if len(m)!=864:raise ValueError(f'Expected 864 paired causal transition rows, got {len(m)}')
    m['delta']=m.AP_full-m.AP_masked
    by_ds=m.groupby(['raw_model','target','dataset'],as_index=False).delta.mean()
    smry=bootstrap_by_dataset(by_ds,['raw_model','target'],'delta')
    fig,ax=plt.subplots(figsize=(178/25.4,74/25.4))
    fig.subplots_adjust(left=.095,right=.98,top=.945,bottom=.19)
    for mod,label,color in [('GCNGRU','GCN-GRU','#416E9D'),
                            ('GATGRU','GAT-GRU','#B96B6B')]:
        g=smry[smry.raw_model==mod].sort_values('target')
        ax.plot(g.target,g['mean'],marker='o',ms=3.5,lw=1.45,
                color=color,label=label)
        ax.fill_between(g.target,g.low,g.high,color=color,alpha=.13)
    ax.axhline(0,color='#394F61',lw=.9,ls='--')
    ax.axvspan(31.5,32.5,color='#E7D8D8',alpha=.48)
    ax.set_xticks(range(24,36))
    ax.set_xlabel('Third-cycle target snapshot (0-based)',fontsize=8)
    ax.set_ylabel('AP(full) − AP(no topology)',fontsize=8)
    ax.legend(loc='lower left',ncol=2,frameon=False,fontsize=7.3)
    ax.tick_params(labelsize=7.3);ax.grid(axis='y',alpha=.2)
    save(fig,out/'SFig_2_causal_topology_by_target')
    m.to_csv(out/'SFig_2_paired_transition_values.csv',index=False)
    smry.to_csv(out/'SFig_2_bootstrap_summary.csv',index=False)
    return smry


def sf3_transfer(summary_csv,detailed_csv,out):
    """48 group transfer heatmap plus correct seed-noise scale from 144 seed runs."""
    d=pd.read_csv(summary_csv)
    raw=pd.read_csv(detailed_csv)
    keys=['construction','direction','model']
    if len(d)!=48 or d.groupby(keys).size().max()!=1:
        raise ValueError('Transfer summary must contain exactly 48 unique groups')
    if len(raw)!=144 or raw.groupby(keys).size().nunique()!=1 or raw.groupby(keys).size().iloc[0]!=3:
        raise ValueError('Transfer detailed data must have 144 rows (3 seeds × 48 groups)')
    if set(raw.seed.unique())!={42,43,44}:
        raise ValueError('Transfer detailed results must include seeds 42, 43, 44')
    ag=raw.groupby(keys,as_index=False).agg(
         gap=('AP_difference','mean'),
         target_train_seed_sd=('in_domain_AP',lambda v:float(np.std(v,ddof=1))),
         transfer_seed_sd=('transfer_AP',lambda v:float(np.std(v,ddof=1))))
    combined=d.merge(ag,on=keys,validate='one_to_one')
    if not np.allclose(combined.AP_difference,combined.gap,rtol=0,atol=1.e-11):
        raise ValueError('Mismatch: summary transfer gaps disagree with detailed run values')
    combined['exceeds_twice_own_target_sd']=(
        combined.gap.abs()>2*combined.target_train_seed_sd)
    median_sd=float(combined.target_train_seed_sd.median())
    n_exceed=int(combined.exceeds_twice_own_target_sd.sum())
    if not np.isclose(median_sd,.008607246616589537,atol=1e-9) or n_exceed!=7:
        raise ValueError(f'Seed-noise audit mismatch: median SD={median_sd}, n={n_exceed}')
    combined.sort_values(keys).to_csv(out/'SFig_3_transfer_noise_by_group.csv',index=False)
    (out/'SFig_3_noise_summary.json').write_text(json.dumps({
        'noise_definition':'Median of 48 per-group target-trained AP seed SDs (ddof=1)',
        'median_target_trained_seed_sd':median_sd,
        'threshold_definition':'Each mean transfer gap > 2 times its OWN target-trained AP seed SD',
        'groups_exceeding_twice_own_sd':n_exceed,
        'total_groups':48},indent=2)+'\n')
    models=['GCNGRU','GATGRU','SMTGNN','GConvGRU','EvolveGCNO','DySAT','EvolveGCNH','VGRNN']
    dirs=['Ito_to_Lambert','Lambert_to_Ito']
    mats=[]
    for direction in dirs:
        pivot=d[d.direction==direction].pivot(index='model',columns='construction',
                                              values='AP_difference')
        pivot=pivot.reindex(index=models,columns=list(CONSTR))
        if pivot.isna().any().any():raise ValueError('Missing transfer heatmap cell')
        mats.append(pivot)
    vmax=max(float(abs(p.values).max()) for p in mats)
    fig,axs=plt.subplots(1,2,figsize=(178/25.4,94/25.4))
    fig.subplots_adjust(left=.205,right=.916,top=.925,bottom=.26,wspace=.15)
    norm=mcolors.TwoSlopeNorm(vcenter=0,vmin=-vmax,vmax=vmax)
    for ax,piv,direction in zip(axs,mats,dirs):
        im=ax.imshow(piv.values,aspect='auto',cmap='RdBu',norm=norm)
        ax.set_title(direction.replace('_to_',' → '),fontsize=8.1)
        ax.set_xticks(range(3),[s.title() for s in CONSTR],rotation=27,ha='right',fontsize=7)
        ax.set_yticks(range(8),[MAIN[m] for m in models] if direction==dirs[0] else [],fontsize=7)
        ax.tick_params(length=0)
        for i in range(8):
            for j in range(3):
                value=float(piv.iloc[i,j])
                ax.text(j,i,f'{value:+.3f}',ha='center',va='center',fontsize=6.3,
                        color='white' if abs(value)>vmax*.65 else '#23303B')
    cb=fig.colorbar(im,ax=axs.ravel().tolist(),fraction=.026,pad=.024)
    cb.set_label('Transfer AP − target-trained AP',fontsize=7.1)
    cb.ax.tick_params(labelsize=7)
    # Median SD is CONTEXT ONLY, NOT the threshold underlying the 7/48 statistic.
    fig.text(.205,.085, f'Seed noise: median target-trained AP SD = {median_sd:.4f}.',
             fontsize=7.05,ha='left',va='center',color='#394958')
    fig.text(.205,.042, f'{n_exceed}/48 mean gaps exceed 2 × their own target-trained seed SD.',
             fontsize=7.05,ha='left',va='center',color='#394958')
    save(fig,out/'SFig_3_Ito_Lambert_transfer_gaps')
    d.sort_values(keys).to_csv(out/'SFig_3_transfer_input.csv',index=False)
    return median_sd,n_exceed


def bh_all(p):
    p=np.asarray(p,dtype=float)
    if np.any(~np.isfinite(p)) or np.any((p<0)|(p>1)):
        raise ValueError('Invalid GO raw p-values')
    order=np.argsort(p,kind='stable')
    q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1)
    result=np.empty(len(p));result[order]=q
    return result


def verify_go_without_duplicating_s6(path,out):
    """Verification-only report: no GO figure, because Supplementary Table S6 reports the counts."""
    d=pd.read_csv(path)
    if len(d)!=9322:raise ValueError(f'Expected 9,322 GO tests, got {len(d)}')
    d['q_global']=bh_all(d.permutation_p)
    positive=d.effect_vs_background>0
    within=positive&(d.BH_q_within_dataset_model<.05)
    global_=positive&(d.q_global<.05)
    counts={'tests':len(d),'positive_within_group':int(within.sum()),
            'positive_all_test':int(global_.sum()),'positive_intersection':int((within&global_).sum())}
    if (counts['positive_within_group'],counts['positive_all_test'],
        counts['positive_intersection'])!=(105,102,82):
        raise ValueError(f'GO correction audit disagrees with the published supplement: {counts}')
    (out/'GO_FDR_QC_ONLY.json').write_text(json.dumps(counts,indent=2)+'\n')
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',action='append',default=[])
    p.add_argument('--input-dir',action='append',default=[])
    p.add_argument('--archive',action='append',default=[])
    p.add_argument('--transfer-summary',type=Path)
    p.add_argument('--transfer-detailed',type=Path)
    p.add_argument('--go-enrichment',type=Path,help='QC only; no duplicate GO figure')
    p.add_argument('--outdir',type=Path,default=Path('optional_supplementary_figures'))
    a=p.parse_args()
    style();a.outdir.mkdir(parents=True,exist_ok=True)
    roots=a.root+a.input_dir
    if not roots and not a.archive:roots=['.']
    runs,ts=ingest(roots,a.archive)
    ds,_=bootstraps(runs[runs.kind=='main'])
    sf1_dataset_heatmaps(ds,a.outdir)
    sf2_temporal_topology(ts,a.outdir)
    if bool(a.transfer_summary)!=bool(a.transfer_detailed):
        p.error('SF3 noise audit requires BOTH --transfer-summary and --transfer-detailed')
    if a.transfer_summary:
        sf3_transfer(a.transfer_summary,a.transfer_detailed,a.outdir)
    if a.go_enrichment:
        verify_go_without_duplicating_s6(a.go_enrichment,a.outdir)
    print('Wrote optional SF1 heatmaps, SF2 topology effects, and SF3 transfer/noise analysis.')

if __name__=='__main__':main()
