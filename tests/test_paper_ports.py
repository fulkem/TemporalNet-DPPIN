"""Portable unit tests for new DySAT/VGRNN objective ports.

No assertion of numerical equality with TensorFlow 1.x or legacy PyG.
"""
import csv
import json
import numpy as np
import pytest
import torch
from dppin.models import Graph
from dppin.paper_ports import DySATPaperPort, VGRNNPaperPort, negative_non_edges
from dppin.data import load
from dppin.synthetic import generate
from dppin.protocol import TRAIN_SOURCES, VAL_SOURCES, TEST_SOURCES
from dppin.cli import manifest
from dppin.train_paper import run_one
from scripts.submit import create_command


def test_negative_sampling_never_returns_observed_edges():
    torch.manual_seed(22)
    g=Graph([[0,1],[0,2],[2,3],[5,6]],8,'cpu')
    neg=negative_non_edges(g,64,'cpu')
    assert neg.shape==(64,2)
    assert all(u<v and (u,v) not in {(0,1),(0,2),(2,3),(5,6)} for u,v in neg.tolist())


def test_dysat_context_objective_trains_without_future():
    torch.set_num_threads(1)
    torch.manual_seed(2)
    x=torch.randn(36,8,14)
    graphs=[Graph([[0,1],[0,2],[2,3],[5,6]],8,'cpu')]*2
    model=DySATPaperPort(14,8)
    loss=model.context_loss(graphs,x,[9,10])
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.encoder.parameters())
    model.eval()
    with torch.no_grad():
        a=model(graphs,x,[9,10],torch.tensor([[0,2],[1,3]]),torch.zeros(2))
        future=x.clone();future[11:]+=1000
        b=model(graphs,future,[9,10],torch.tensor([[0,2],[1,3]]),torch.zeros(2))
    assert torch.equal(a,b)


def test_vgrnn_elbo_prior_and_future_invariance():
    torch.set_num_threads(1)
    torch.manual_seed(3)
    x=torch.randn(36,8,14)
    g=Graph([[0,1],[0,2],[2,3],[5,6]],8,'cpu')
    model=VGRNNPaperPort(14,8,negatives_per_step=16)
    loss,parts=model.elbo_loss([g,g],x,[9,10])
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in parts.values())
    loss.backward()
    assert model.core.prior_mu.weight.grad is not None
    assert torch.isfinite(model.core.prior_mu.weight.grad).all()
    model.eval()
    with torch.no_grad():
        p=torch.tensor([[0,2],[1,3]])
        a=model([g,g],x,[9,10],p,torch.zeros(2))
        future=x.clone();future[11:]+=1000
        b=model([g,g],future,[9,10],p,torch.zeros(2))
    assert torch.equal(a,b)


def test_no_blind_author_claim_and_separate_result_root(tmp_path):
    m=tmp_path/'manifest.csv'
    assert manifest(m,['DPPIN-Ito'],['DySAT','VGRNN'],[42],('causal',))==2
    cmd,groups,total=create_command(m,backend='paper_port',device='cuda',gpu='ampere_a40',partition='ai')
    assert (groups,total)==(1,2)
    assert '--gres=gpu:ampere_a40:1' in cmd
    assert 'DPPIN_BACKEND=paper_port' in ' '.join(cmd)
    with pytest.raises(ValueError,match='Paper objective'):
        m=tmp_path/'bad.csv'
        manifest(m,['DPPIN-Ito'],['GCNGRU'],[42],('causal',))
        create_command(m,backend='paper_port',device='cpu')


@pytest.mark.parametrize('model_name',['DySAT','VGRNN'])
def test_training_end_to_end_cycle3_and_resume(tmp_path,model_name):
    torch.set_num_threads(1)
    d=load(generate(tmp_path/'sample.npz',n=11))
    target=tmp_path/model_name
    result=run_one(d,model_name,seed=9,outdir=target,device='cpu',hidden=8,window=2,
                   epochs=1,pretrain_epochs=1,batches_per_epoch=1,patience=2,
                   train_candidate_cap=65)
    assert result['model_backend']['backend']=='paper_port'
    assert result['model_backend']['parity_status'].startswith('NOT NUMERICALLY')
    assert result['protocol']['train_target_t']==[3,11]
    assert result['protocol']['validation_target_t']==[12,23]
    assert [s['target_t'] for s in result['steps']]==list(range(24,36))
    assert (target/'best.pt').exists() and (target/'result.json').exists()
    (target/'result.json').unlink()
    result2=run_one(d,model_name,seed=9,outdir=target,device='cpu',hidden=8,window=2,
                    epochs=1,pretrain_epochs=1,batches_per_epoch=1,patience=2,
                    train_candidate_cap=65)
    assert result2['summary']==result['summary']
