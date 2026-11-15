"""Focused strict checks for full-benchmark analysis and model-edge replay."""
import sys
from pathlib import Path
import numpy as np
import torch
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT))
from scripts.publication.export_all_model_edges import rank,classify,evaluate_one,check_result,MODELS
from dppin.synthetic import generate
from dppin.data import load,features_for_protocol
from dppin.models import LinkModel
from dppin.protocol import PROTOCOL_ID,TEST_SOURCES
from dppin.train import graph_inputs
from dppin.candidates import build
from dppin.evaluation import average_precision

@pytest.fixture
def tiny(tmp_path):
    d=load(generate(tmp_path/'DPPIN-toy.npz',n=10))
    d.network_mode='causal'; d.protocol_id=PROTOCOL_ID
    return d

def test_ranking_ties_are_stable():
    assert rank([.2,.2,.9],[4,2,1]).tolist()==[3,2,1]

def test_edge_classes(tiny):
    c=build(tiny,32,universe='static_all')
    z=classify(c)
    assert len(z)==len(c.labels)
    assert np.all(np.isin(z,['persistent','disappearing','reappearing','first_appearance','absent']))

def test_known_seven_models():
    assert set(MODELS)=={'GCNGRU','GATGRU','GConvGRU','EvolveGCNH','EvolveGCNO','DySAT','VGRNN'}

def test_checkpoint_replay_AP_and_history(tiny):
    device='cpu'
    x=torch.tensor(features_for_protocol(tiny,'history_phase',history=12),dtype=torch.float32)
    graphs=graph_inputs(tiny,device)
    m=LinkModel('GCNGRU',hidden=12,in_dim=x.shape[-1],backend='independent').eval()
    c=build(tiny,31,universe='static_all')
    pairs=torch.tensor(c.pairs,dtype=torch.long)
    weights=torch.tensor(c.weights,dtype=torch.float32)
    idx=list(range(20,32))
    with torch.no_grad():
      scores=m([graphs[j] for j in idx],x,idx,pairs,weights)[0].sigmoid().numpy()
    ap=average_precision(c.labels,scores)
    config={'protocol_seed':12345,'window':12}
    report={'model':'GCNGRU','seed':42,'steps':[{'AP':0.} for _ in TEST_SOURCES]}
    report['steps'][8]['AP']=ap # source 31 is TEST_SOURCES index 8
    stats,selected=evaluate_one(tiny,m,x,graphs,config,report,'independent','cpu',31,True)
    assert np.isclose(stats['AP'],ap)
    assert len(selected)>0
    assert stats['disappearing_FP_at_K']<=stats['false_positives_at_K']
    assert all(0 <= int(r['rank']) for r in selected)
    report['steps'][8]['AP']=ap+.10
    with pytest.raises(ValueError,match='Checkpoint replay differs'):
      evaluate_one(tiny,m,x,graphs,config,report,'independent','cpu',31,False)

def test_bad_protocol_rejected(tiny):
    rec={'protocol':{'id':PROTOCOL_ID,'train_target_t':[3,11], 'validation_target_t':[12,23], 'test_target_t':[30,35]},
        'network_mode':'causal','source_sha256':tiny.source_hash,'model':'GCNGRU','seed':42}
    with pytest.raises(ValueError,match='Wrong train'):
        check_result(rec,tiny,'GCNGRU',42)
