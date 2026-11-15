import csv
import numpy as np
import torch
import pytest
from pathlib import Path
from scripts.publication.plan_matched_controls import plan
from dppin.data import Dataset
from dppin.train import (graph_inputs, tensorize_candidates, probabilities,
                         train, validate_ablation)
from dppin.candidates import build
from dppin.protocol import PROTOCOL_ID
from dppin.models import LinkModel


def toy():
    rng = np.random.default_rng(9)
    n = 10
    keys=np.array([i*n+j for i in range(n) for j in range(i+1,n)],dtype=np.int64)
    # Guaranteed train positives and negatives for all train sources.
    weights={int(k):.75 for k in keys[:15]}
    edges=[weights.copy() for _ in range(36)]
    return Dataset('toy',np.arange(n),np.array([f'Y{i}' for i in range(n)]),
                   rng.random((36,n),dtype=np.float32)+1.0,edges,'toyhash',keys,
                   'causal',None,PROTOCOL_ID)


def test_exact_manifest_and_output_modes(tmp_path):
    p=tmp_path/'manifest.csv'
    assert plan(p)==648
    rows=list(csv.DictReader(p.open()))
    assert all(int(r['task_id']) == i for i,r in enumerate(rows))
    assert set(r['input_ablation'] for r in rows)=={'no_topology','no_edge_weight','neither'}
    assert len({(r['network'],r['dataset'],r['model'],r['seed'],r['input_ablation']) for r in rows})==648


def test_inputs_masked_consistently():
    d=toy();c=build(d,10,universe='static_all')
    g_full=graph_inputs(d,'cpu','full')
    g_top=graph_inputs(d,'cpu','no_topology')
    assert g_full[10].pairs.shape[0]>0
    assert g_top[10].pairs.shape==(0,2)
    assert len(g_top[10].src)==d.n  # self-loops only
    a,b,y=tensorize_candidates(c,'cpu','no_edge_weight')
    assert torch.all(b==0)
    a2,b2,y2=tensorize_candidates(c,'cpu','no_topology')
    assert torch.any(b2>0)
    assert torch.equal(y,y2)
    with pytest.raises(ValueError): validate_ablation('notreal')


def test_training_source_and_results_are_separate(tmp_path):
    d=toy();out=tmp_path/'no_weight'
    result=train(d,model_name='GCNGRU',seed=42,outdir=out,device='cpu',
                 epochs=2,patience=2,batches_per_epoch=1,hidden=8,window=3,
                 train_candidate_cap=40,input_ablation='no_edge_weight')
    assert result['input_ablation']=='no_edge_weight'
    assert result['protocol']['train_target_t']==[3,11]
    assert result['protocol']['test_target_t']==[24,35]
    assert len(result['steps'])==12
    assert (out/'best.pt').is_file() and (out/'result.json').is_file()
    second=train(d,model_name='GCNGRU',seed=42,outdir=out,device='cpu',
                 epochs=2,patience=2,batches_per_epoch=1,hidden=8,window=3,
                 train_candidate_cap=40,input_ablation='no_edge_weight')
    assert second['input_ablation']=='no_edge_weight'
    with pytest.raises(ValueError,match='Incompatible'):
        train(d,model_name='GCNGRU',seed=42,outdir=out,device='cpu',
                 epochs=2,patience=2,batches_per_epoch=1,hidden=8,window=3,
                 train_candidate_cap=40,input_ablation='no_topology')


def test_gat_masked_topology_trains(tmp_path):
    d=toy()
    r=train(d,model_name='GATGRU',seed=43,outdir=tmp_path/'gat',device='cpu',
            epochs=1,patience=1,batches_per_epoch=1,hidden=8,window=2,
            train_candidate_cap=40,input_ablation='no_topology')
    assert len(r['steps'])==12
    assert r['input_ablation']=='no_topology'
