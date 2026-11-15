"""DPPIN-Causal prevents an observed graph at t seeing expression >t."""
import numpy as np
from dataclasses import replace
from dppin.rules import causal_scores, make_causal_edges, verify_generator
from dppin.data import Dataset
from dppin.baselines import run_baseline


def example(seed=3,n=9):
    rng=np.random.default_rng(seed)
    X=rng.uniform(0.1,100,(36,n)).astype(np.float32)
    keys=np.asarray([i*n+j for i in range(n) for j in range(i+1,n)],dtype=np.int64)
    networks=make_causal_edges(X,keys,n)
    return Dataset('causal-test',np.arange(n),np.asarray([str(i) for i in range(n)]),X,networks,'',keys,'causal')


def test_causal_graphs_unchanged_when_future_expression_is_changed():
    d=example()
    old=[dict(e) for e in d.edges]
    new=d.expression.copy();new[31:]+=1e5
    regenerated=make_causal_edges(new,d.static_keys,d.n)
    assert all(old[t]==regenerated[t] for t in range(31))
    assert old[32]!=regenerated[32]


def test_generator_causal_exact_and_future_oracle():
    d=example()
    report=verify_generator(d)
    assert report['presence_mismatches']==report['weight_mismatches']==0
    oracle=run_baseline(d,'oracle_expression',universe='static_all')
    assert oracle['summary']['mean_AP']>.99999


def test_backward_pearson_and_activity_causal():
    d=example()
    p=np.asarray([[0,1]])
    X=d.expression.copy()
    a=causal_scores(X,25,p)
    X[26:]=777
    b=causal_scores(X,25,p)
    assert np.array_equal(a,b)
    assert causal_scores(X,0,p)[0]==0


def test_prepare_causal_differs_from_original_and_marks_source(tmp_path):
    from dppin.data import process_one,load
    source=tmp_path/'raw'/'DPPIN-Ito';source.mkdir(parents=True)
    rng=np.random.default_rng(11)
    expression=rng.uniform(1,100,(36,3))
    (source/'Node_Features.txt').write_text(''.join(
       f'{i},GENE{i},'+','.join(str(x) for x in expression[:,i])+'\n' for i in range(3)))
    (source/'Static_PPIN.txt').write_text('GENE0,GENE1,1\nGENE0,GENE2,1\n')
    (source/'Dynamic_PPIN.txt').write_text('0,1,0,0.3\n')
    legacy=load(process_one(tmp_path/'raw',tmp_path/'legacy','DPPIN-Ito',network='original'))
    causal=load(process_one(tmp_path/'raw',tmp_path/'causal','DPPIN-Ito',network='causal'))
    assert legacy.network_mode=='original' and causal.network_mode=='causal'
    assert legacy.source_hash!=causal.source_hash
    assert causal.edges[0]=={} and legacy.edges[0]
    assert causal.edges[1]=={}
    assert verify_generator(causal)['presence_mismatches']==0
