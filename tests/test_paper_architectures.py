"""Mathematical mechanism tests for literature-inspired independent implementations.

Passing these does NOT establish numerical reproduction of the original papers.
"""
import math
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from dppin.models import (Graph,ChebyshevConv,MatrixGRUCell,TopKPooling,
                          EvolveLayer,GAT,LinkModel,MODEL_NAMES,chebyshev_shift)

@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


def graph(n=8):
    return Graph(np.asarray([[0,1],[1,2],[2,3],[4,5]]),n,'cpu')


def test_chebyshev_uses_symmetric_laplacian_without_self_loops():
    g=Graph([[0,1],[1,2]],3,'cpu')
    x=torch.tensor([[1.],[2.],[3.]])
    expect=torch.tensor([[-2/math.sqrt(2)],[-4/math.sqrt(2)],[-2/math.sqrt(2)]])
    assert torch.allclose(chebyshev_shift(x,g),expect,atol=1e-6)
    l=ChebyshevConv(1,2,K=3)
    assert l(x,g).shape==(3,2)


def test_evolvegcn_matrix_gate_shape_and_h_uses_node_topk():
    g=graph()
    x=torch.randn(8,5)
    H=EvolveLayer(5,4,'H')
    O=EvolveLayer(5,4,'O')
    assert H.pool(x).shape==(5,4)
    assert O.pool is None
    weights=torch.randn(5,4,requires_grad=True)
    output=MatrixGRUCell(5,4)(weights,weights)
    assert output.shape==(5,4)
    output.square().sum().backward()
    assert weights.grad is not None
    h_result=H([g],[x])[-1]
    o_result=O([g],[x])[-1]
    assert h_result.shape==o_result.shape==(8,4)
    # The source H pool is a function of node representations, not their mean.
    old=H.pool(x)
    altered=x.clone()
    rank=((x@H.pool.scorer).flatten()/H.pool.scorer.norm()).argsort(descending=True)
    altered[rank[0]] += 100*H.pool.scorer.flatten().detach()
    assert not torch.allclose(old,H.pool(altered))


def test_attention_multihead_and_graph_permutation():
    g=graph()
    x=torch.randn(8,6)
    model=GAT(6,8,heads=4)
    out=model(x,g)
    permutation=np.array([[1,0],[2,1],[3,2],[5,4]])
    other=Graph(permutation,8,'cpu')
    assert torch.allclose(out,model(x,other),atol=1e-6)


def test_dysat_causal_attention_mask_and_future_invariance_of_earlier_queries():
    m=LinkModel('DySAT',hidden=8,in_dim=6)
    x=torch.rand((36,8,6));g=graph()
    p=torch.tensor([[1,2]]);w=torch.zeros(1)
    m.eval()
    with torch.no_grad():
        m([g]*3,x,[30,31,32],p,w)
    mask=m.encoder.last_mask
    assert bool(mask[0,1]) and bool(mask[0,2]) and bool(mask[1,2])
    assert not bool(mask[2,1]) and not bool(mask[1,0])
    a=torch.rand((1,3,8))
    with torch.no_grad():
        v,_=m.encoder.attention(a,a,a,attn_mask=mask,need_weights=False)
        changed=a.clone();changed[:,2]+=200
        v2,_=m.encoder.attention(changed,changed,changed,attn_mask=mask,need_weights=False)
    assert torch.allclose(v[:,0],v2[:,0],atol=1e-6)


def test_vgrnn_has_nonzero_kl_and_reconstruction_and_deterministic_eval():
    m=LinkModel('VGRNN',hidden=8,in_dim=6)
    x=torch.rand((36,8,6));g=graph()
    p=torch.tensor([[1,2],[2,6]]);w=torch.zeros(2)
    m.train()
    logits,extra=m([g]*2,x,[24,25],p,w)
    assert extra.ndim==0 and extra.requires_grad
    assert m.encoder.last_reconstruction.item()>0
    assert m.encoder.last_kl.item()>=0
    (F.binary_cross_entropy_with_logits(logits,torch.tensor([1.,0.]))+extra).backward()
    assert m.encoder.prior_mu.weight.grad is not None
    assert m.encoder.enc_mu.linear.weight.grad is not None
    assert m.encoder.gz_h.linear.weight.grad is not None   # graph-GRU recurrence is trained
    m.eval()
    with torch.no_grad():
        y1,_=m([g]*2,x,[24,25],p,w)
        y2,_=m([g]*2,x,[24,25],p,w)
    assert torch.equal(y1,y2)


@pytest.mark.parametrize('name',MODEL_NAMES)
def test_each_architecture_predicts_symmetric_links(name):
    m=LinkModel(name,hidden=8,in_dim=6)
    m.eval()
    x=torch.randn(36,8,6);g=graph()
    p=torch.tensor([[0,1],[1,0],[0,2],[2,0]])
    with torch.no_grad():
        scores,_=m([g,g],x,[20,21],p,torch.tensor([.4,.4,0.,0.]))
    assert torch.allclose(scores[::2],scores[1::2],atol=1e-6)
