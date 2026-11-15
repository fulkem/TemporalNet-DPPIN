"""Train/test integration on toy snapshots for each reimplemented architecture."""
from pathlib import Path
import pytest
import torch
from dppin.data import load
from dppin.synthetic import generate
from dppin.models import MODEL_NAMES
from dppin.train import train


@pytest.mark.parametrize('name',MODEL_NAMES)
def test_toy_run_with_static_universe(tmp_path,name):
    torch.set_num_threads(1)
    d=load(generate(tmp_path/'tiny.npz',n=16))
    out=tmp_path/name
    result=train(d,model_name=name,seed=71,outdir=out,device='cpu',epochs=1,
                 patience=3,batches_per_epoch=1,window=2,hidden=8,
                 universe='static_all',train_candidate_cap=40)
    assert result['network_mode']=='synthetic'
    assert result['implementation'].startswith('literature_v3_')
    assert result['protocol']['candidate_rule']=='static_all'
    assert result['parameter_count']>0
    assert len(result['steps'])==12
    assert [r['target_t'] for r in result['steps']]==list(range(24,36))
    assert result['summary']['mean_AP']>=0
