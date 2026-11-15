"""Smoke tests only: PyG shim checks protocol/plumbing, NOT author numerical parity."""
import importlib.util, sys, types, hashlib, os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/publication/smtgnn_matched.py'

class MockGCN(nn.Module):
    def __init__(self, din,dout):super().__init__();self.lin=nn.Linear(din,dout)
    def reset_parameters(self):self.lin.reset_parameters()
    def forward(self,x,edges,weights=None):
        return self.lin(x)  # shape and gradient check only, deliberately not graph-equivalent

class MockLinear(nn.Linear):pass

@pytest.fixture
def mod(monkeypatch):
    author_zip = Path(os.getenv("SMTGNN_AUTHOR_ZIP", str(Path.home() / "tgl-ppi-4886.zip")))
    if not author_zip.is_file():
        pytest.skip("SM-TGNN author ZIP unavailable; author-specific checks require the external archive")
    pg=types.ModuleType('torch_geometric'); nnmod=types.ModuleType('torch_geometric.nn')
    nnmod.GCNConv=MockGCN;nnmod.Linear=MockLinear;pg.nn=nnmod
    monkeypatch.setitem(sys.modules,'torch_geometric',pg)
    monkeypatch.setitem(sys.modules,'torch_geometric.nn',nnmod)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    spec=importlib.util.spec_from_file_location('smtgnn_matched',SCRIPT)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def test_author_source_integrity(mod):
    b,prov=mod.source_code(os.getenv('SMTGNN_AUTHOR_ZIP',str(Path.home()/'tgl-ppi-4886.zip')))
    assert 'class TGNNMEM' in b.decode()
    assert prov['models_sha256']==hashlib.sha256(b).hexdigest()

def test_original_class_and_gradient(mod):
    Cls,prov=mod.load_author_model_class(os.getenv('SMTGNN_AUTHOR_ZIP',str(Path.home()/'tgl-ppi-4886.zip')))
    model=Cls(3,2,8,state_dim=4,max_states=12)
    x=torch.rand(6,3)
    ei=torch.tensor([[0,1,2],[1,2,3]])
    ew=torch.ones(3)
    pairs=torch.tensor([[0,1],[1,4],[2,3]])
    logits=mod.predict_logits(model,[x]*36,[(ei,ew,ei)]*36,3,pairs)
    assert logits.shape==(3,)
    logits.sum().backward()
    assert model.mlp1.weight.grad is not None

def test_future_inputs_unread(mod):
    Cls,_=mod.load_author_model_class(os.getenv('SMTGNN_AUTHOR_ZIP',str(Path.home()/'tgl-ppi-4886.zip')))
    m=Cls(3,2,8,state_dim=4,max_states=12)
    m.eval()
    x=torch.rand(36,6,3)
    ei=torch.tensor([[0,1,2],[1,2,3]]);ew=torch.ones(3)
    gp=[(ei,ew,ei) for _ in range(36)]; cand=torch.tensor([[0,1],[1,4],[2,3]])
    with torch.no_grad():
        baseline=mod.predict_logits(m,x,gp,24,cand)
        gf=gp.copy();gf[25]=(torch.empty(2,0,dtype=torch.long),torch.empty(0),torch.empty(2,0,dtype=torch.long))
        changed=mod.predict_logits(m,x,gf,24,cand)
    assert torch.allclose(baseline,changed,rtol=0,atol=0)
