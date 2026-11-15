#!/usr/bin/env python3
"""Recreate the article's quantitative Figures 2-4 from run-level results.

Supports result directories (--root and/or repeated --input-dir) and archived
result files (--archive). No AP numbers are embedded in plots. Reports sampled
run counts and refuses to silently accept the superseded 5-target protocol.
"""
import argparse
import io
import json
import pathlib
import re
import sys
import zipfile
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROTO='cycle1_train_cycle2_validation_cycle3_test_v1'
MAIN={'GCNGRU':'GCN-GRU','GATGRU':'GAT-GRU','GConvGRU':'GConvGRU',
      'EvolveGCNH':'EvolveGCN-H','EvolveGCNO':'EvolveGCN-O',
      'DySAT':'DySAT (adapted)','VGRNN':'VGRNN (adapted)',
      'SMTGNN':'SM-TGNN (adapted)'}
BASE={'rule_seasonal':'Seasonal rule (hard)','rule_seasonal_soft':'Seasonal rule (soft)'}
CONSTR=('original','causal','hybrid')
COLORS={'original':'#B96B6B','causal':'#416E9D','hybrid':'#818D96'}
MAIN_PARTS={'results_composite_holdout','results_reference_holdout','results_paper_ports','results_smtgnn_matched'}
PARTS=tuple(sorted(MAIN_PARTS | {'results_cycle_holdout','results_matched_controls'}))


def all_jsons(roots, archives):
    visited=set()
    for zname in archives:
        with zipfile.ZipFile(zname) as z:
            for n in z.namelist():
                if n.endswith('/result.json') and any(n.startswith(p+'/') for p in PARTS) and '__MACOSX' not in n:
                    d=json.loads(z.read(n)); yield n,d
    for root in roots:
        root=pathlib.Path(root).expanduser()
        if not root.exists():
            raise FileNotFoundError(root)
        candidates=[]
        if root.name in PARTS: candidates=[root]
        else:
            candidates=[p for p in root.iterdir() if p.is_dir() and p.name in PARTS]
            if not candidates:
                candidates=[p for p in root.rglob('results_*') if p.is_dir() and p.name in PARTS]
        for sub in candidates:
            if sub.resolve() in visited: continue
            visited.add(sub.resolve())
            for f in sub.rglob('result.json'):
                d=json.loads(f.read_text())
                # Result identity is stable and independent of the absolute home-directory path.
                relative_id=(pathlib.PurePosixPath(sub.name) / f.relative_to(sub).as_posix()).as_posix()
                yield relative_id,d


def ingest(roots, archives):
    records=[]; transitions=[]; rejected=0; invalid=[]; seen=set()
    for filename,d in all_jsons(roots,archives):
        seg=pathlib.PurePosixPath(str(filename)).parts
        if not seg or not (set(seg)&set(PARTS)): continue
        if 'static_all' not in seg: continue
        cfg=d.get('config') or {}
        pid=(d.get('protocol') or {}).get('id',d.get('protocol_id',cfg.get('protocol_id')))
        if pid != PROTO:
            rejected+=1; continue
        regime=d.get('network_mode') or cfg.get('network_mode')
        name=d.get('model'); dataset=d.get('dataset'); seed=d.get('seed')
        if regime not in CONSTR or name not in set(MAIN)|set(BASE): continue
        if name in MAIN:
            if 'results_matched_controls' in seg:
                mask=d.get('input_ablation', '') or next((s for s in seg if s.startswith('ablation_')),'')
                mask=str(mask).replace('ablation_','').replace('no_edge_weight','no_weight')
                if mask in ('no_topology','no_weight','neither'):
                    kind='control'
                else:continue
            else:
                # Never classify legacy neural runs in rule-only directories as main.
                if not (MAIN_PARTS & set(seg)): continue
                kind='main'; mask='full'
            if seed not in (42,43,44): continue
        else:
            if 'results_cycle_holdout' not in seg: continue
            kind='baseline';mask='none';seed='baseline'
        steps=d.get('steps',[])
        if len(steps)!=12 or sorted(int(x['target_t']) for x in steps)!=list(range(24,36)):
            invalid.append(filename);continue
        key=(kind,regime,dataset,name,seed,mask)
        if key in seen:raise RuntimeError(f'duplicate run identity {key}; scope your search root to ONE experiment set')
        seen.add(key)
        label=MAIN.get(name,BASE.get(name))
        records.append(dict(kind=kind,regime=regime,dataset=dataset,model=label,raw_model=name,seed=seed,mask=mask,AP=float(d['summary']['mean_AP']),file=filename))
        for item in steps:
            transitions.append(dict(kind=kind,regime=regime,dataset=dataset,model=label,raw_model=name,
                seed=seed,mask=mask,target=int(item['target_t']),AP=float(item['AP']),
                prevalence=float(item['prevalence'])))
    runs=pd.DataFrame(records); ts=pd.DataFrame(transitions)
    if runs.empty: raise RuntimeError('No eligible cycle-held-out result.json files found. Check --root or --input-dir.')
    counts=runs.groupby('kind').size().to_dict()
    required={'main':864,'control':648,'baseline':72}
    for k,n in required.items():
        actual=counts.get(k,0)
        if actual!=n: raise RuntimeError(f'Incomplete {k}: {actual} result.json files found, expected {n}. Do not plot incomplete manuscript data.')
    print('Verified:',counts, 'total',len(runs),'rows; rejected other protocols',rejected)
    return runs,ts


def bootstraps(dframe, reps=10000, seed=2026):
    """Bootstrap 12 priors with replacement after averaging three seeds per prior."""
    ds=dframe.groupby(['regime','model','dataset'],as_index=False).AP.mean()
    result=[]
    for (reg,model),g in ds.groupby(['regime','model'],sort=True):
        g=g.sort_values('dataset');a=g.AP.to_numpy();n=len(a)
        if n!=12:raise RuntimeError(f'{reg} / {model}: expected 12 priors, got {n}')
        rng=np.random.default_rng(seed)
        idx=rng.integers(0,n,size=(reps,n))
        boot=a[idx].mean(1)
        result.append(dict(regime=reg,model=model,AP=float(a.mean()),low=float(np.quantile(boot,0.025)),high=float(np.quantile(boot,0.975)),n_priors=n))
    return ds,pd.DataFrame(result)


def save(fig,path):
    fig.savefig(str(path)+'.png',dpi=360,facecolor='white')
    fig.savefig(str(path)+'.svg',facecolor='white')
    fig.savefig(str(path)+'.pdf',facecolor='white')
    plt.close(fig)


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
      'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#59636F',
      'grid.alpha':0.17,'figure.facecolor':'white','savefig.facecolor':'white',
      'svg.fonttype':'none','pdf.fonttype':42})


def fig2(macro,out):
    # Native 178-mm (double-column) width; 84-mm height at 100% print size.
    # All text sizes below are points at final print size, not sizes before shrinking.
    rows=['Seasonal rule (soft)','Seasonal rule (hard)','GCN-GRU','GAT-GRU',
      'SM-TGNN (adapted)','GConvGRU','EvolveGCN-O','DySAT (adapted)','EvolveGCN-H','VGRNN (adapted)']
    fig,ax=plt.subplots(figsize=(178/25.4,84/25.4))
    fig.subplots_adjust(left=.245,right=.985,top=.97,bottom=.145)
    ys=np.arange(len(rows)); offsets={'original':-0.22,'causal':0,'hybrid':0.22}
    for reg in CONSTR:
        g=macro[macro.regime==reg].set_index('model')
        for i,model in enumerate(rows):
            if model not in g.index: continue
            r=g.loc[model]; y=i+offsets[reg]
            ax.errorbar(r.AP,y,xerr=[[max(0,r.AP-r.low)],[max(0,r.high-r.AP)]],
              fmt='D' if model.startswith('Seasonal rule') else 'o',markersize=3.8,
              capsize=1.8,elinewidth=1.15,color=COLORS[reg],alpha=.94)
    ax.set_yticks(ys,rows,fontsize=7.6);ax.invert_yaxis()
    ax.set_xlabel('Third-cycle macro-average precision (AP)',fontsize=8,labelpad=5)
    ax.tick_params(axis='x',labelsize=7.4)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.grid(axis='x')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0],[0],color=COLORS[k],marker='o',markersize=5,
      label=k.capitalize(),linestyle='none') for k in CONSTR],
      loc='lower right',frameon=False,ncol=3,fontsize=7.1,handletextpad=.35,columnspacing=.7)
    save(fig,out/'figure_2_eight_model_ap')


def ablation_stats(runs,rep=10000,seed=2026):
    base=runs[(runs.kind=='main')&(runs.raw_model.isin(['GCNGRU','GATGRU']))]
    sub=runs[(runs.kind=='control')&(runs['mask']=='no_topology')]
    cols=['regime','dataset','raw_model','seed']
    m=base.merge(sub,on=cols,how='inner',suffixes=('_full','_masked'),validate='one_to_one')
    if len(m)!=216:raise RuntimeError(f'Expected 216 topology-matched seed comparisons, got {len(m)}')
    m['delta']=m.AP_full-m.AP_masked
    ds=m.groupby(['regime','raw_model','dataset'],as_index=False).delta.mean()
    r=[]
    for (reg,model),g in ds.groupby(['regime','raw_model']):
        a=g.sort_values('dataset').delta.to_numpy(); rng=np.random.default_rng(seed)
        b=a[rng.integers(0,len(a),(rep,len(a)))].mean(1)
        r.append(dict(regime=reg,model=MAIN[model],delta=float(a.mean()),low=float(np.quantile(b,.025)),high=float(np.quantile(b,.975))))
    return m,ds,pd.DataFrame(r)


def fig3(ab,out):
    # This is a TRUE 86-mm SINGLE-COLUMN figure; never shrink a 178-mm plot to one column.
    # 40-mm height limits the footprint and leaves ~7 pt native labels readable.
    fig,ax=plt.subplots(figsize=(86/25.4,40/25.4))
    fig.subplots_adjust(left=.275,right=.97,top=.83,bottom=.30)
    yticks={'original':0,'hybrid':1,'causal':2}
    for model,shift,col,mark in [('GCN-GRU',-.15,'#416E9D','o'),('GAT-GRU',.15,'#B96B6B','s')]:
        for reg,y in yticks.items():
            r=ab[(ab.regime==reg)&(ab.model==model)].iloc[0]
            ax.errorbar(r.delta,y+shift,xerr=[[r.delta-r.low],[r.high-r.delta]],fmt=mark,
                color=col,markersize=3.7,capsize=2.2,elinewidth=1.05,
                label=model if reg=='original' else None)
    ax.axvline(0,ls='--',lw=.9,color='#687887')
    ax.set_yticks(list(yticks.values()),[x.title() for x in yticks],fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlabel(r'AP(full) $-$ AP(no topology)',fontsize=7.1,labelpad=3)
    ax.tick_params(axis='x',labelsize=7.0,pad=2)
    ax.tick_params(axis='y',length=0,pad=3)
    ax.grid(axis='x')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.31),
              ncol=2,fontsize=7.0,handletextpad=.25,columnspacing=.5)
    save(fig,out/'figure_3_topology_ablation')


def fig4(ts,out):
    keep=ts[(ts.regime=='causal')&(ts.kind.isin(['main','baseline'])) &
      (ts.model.isin(['GCN-GRU','GAT-GRU','Seasonal rule (soft)','Seasonal rule (hard)']))]
    t=keep.groupby(['model','dataset','target'],as_index=False).agg(AP=('AP','mean'),prevalence=('prevalence','mean'))
    m=t.groupby(['model','target'],as_index=False).AP.mean()
    p=t.groupby('target',as_index=False).prevalence.mean()
    # OUP double-column, 178 mm by 71 mm; no redundant plot title.
    fig,ax=plt.subplots(figsize=(178/25.4,71/25.4))
    fig.subplots_adjust(left=.083,right=.985,top=.965,bottom=.18)
    models=[('GCN-GRU','#416E9D','o'),('GAT-GRU','#B96B6B','s'),
            ('Seasonal rule (soft)','#247F77','^'),('Seasonal rule (hard)','#9A784B','d')]
    for model,color,marker in models:
        a=m[m.model==model];ax.plot(a.target,a.AP,color=color,lw=1.45,
            marker=marker,ms=3.4,label=model)
    ax.axvspan(31.5,32.5,color='#C2B7B5',alpha=.18,zorder=0)
    ax.set_xticks(np.arange(24,36));ax.set_xlabel('Third-cycle target snapshot (0-based)',fontsize=7.7,labelpad=4)
    # Prevalence is the no-skill AP reference: plot it on the SAME y-axis as AP.
    ax.plot(p.target,p.prevalence,ls='--',color='#5D6770',lw=1.15,alpha=.88,
            label='Positive prevalence (no-skill AP)')
    ax.set_ylabel('Average precision (AP)',fontsize=7.7,labelpad=3)
    ax.tick_params(axis='both',labelsize=7.3)
    ax.set_ylim(bottom=0,top=max(.7,np.ceil(max(m.AP.max(),p.prevalence.max())*10)/10))
    ax.grid(axis='y')
    h,l=ax.get_legend_handles_labels(); order=[0,1,4,2,3]  # column 1: GNNs + prevalence; column 2: both seasonal rules
    ax.legend([h[i] for i in order],[l[i] for i in order],frameon=False,loc='upper left',ncol=2,
              fontsize=7.0,handlelength=1.6,columnspacing=.65,labelspacing=.25)
    save(fig,out/'figure_4_causal_transition')
    return t,m,p


def main():
    par=argparse.ArgumentParser()
    par.add_argument('--root',action='append',default=[],help='Parent folder containing results_* directories; repeat if needed')
    par.add_argument('--input-dir',action='append',default=[],help='Explicit results_* directory; repeat if scattered')
    par.add_argument('--archive',action='append',default=[],help='Optional legacy res.zip, for offline reproduction')
    par.add_argument('--outdir',default='figures')
    a=par.parse_args()
    if not a.root and not a.input_dir and not a.archive:
        a.root=['.']
    out=pathlib.Path(a.outdir).expanduser();out.mkdir(parents=True,exist_ok=True)
    style();runs,ts=ingest(a.root+a.input_dir,a.archive)
    ds,macro=bootstraps(runs[runs.kind.isin(['main','baseline'])]);paired,ds_effect,ab=ablation_stats(runs)
    t,m,p=fig4(ts,out);fig2(macro,out);fig3(ab,out)
    for name,df in [('run_level',runs),('test_transition_level',ts),('dataset_AP',ds),('macro_AP_bootstrap',macro),
      ('topology_paired_seed',paired),('topology_dataset_delta',ds_effect),('topology_bootstrap',ab),
      ('causal_transition_dataset_AP',t),('causal_transition_macro_AP',m),('causal_positive_prevalence',p)]:
        df.to_csv(out/(name+'.csv'),index=False)
    print('Wrote 3 PNG+SVG+PDF manuscript result figures and 10 source-value CSVs to',out)
    print(macro.pivot(index='model',columns='regime',values='AP').round(4).to_string())

if __name__=='__main__':main()
