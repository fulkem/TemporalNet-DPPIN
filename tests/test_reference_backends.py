"""Validation of integration contracts; requires no external author source."""
import pytest
import torch
from dppin.models import LinkModel
from dppin.reference_backends import author_provenance, SUPPORTED, reference_dir, _ZeroActiveTopK
from dppin.protocol import TRAIN_SOURCES,VAL_SOURCES,TEST_SOURCES


def test_cycle_contract_not_changed():
    assert list(TRAIN_SOURCES)==list(range(2,11))
    assert list(VAL_SOURCES)==list(range(11,23))
    assert list(TEST_SOURCES)==list(range(23,35))


def test_unsupported_author_models_fail_without_fallback():
    assert SUPPORTED=={'EvolveGCNH','EvolveGCNO','GConvGRU'}
    for name in ('DySAT','VGRNN','GCNGRU','GATGRU'):
        with pytest.raises(NotImplementedError,match='No verified author backend'):
            LinkModel(name,hidden=8,in_dim=14,backend='author')


def test_missing_reference_files_fail_explicitly(monkeypatch,tmp_path):
    monkeypatch.setenv('TEMPORALNET_REFERENCE_ROOT',str(tmp_path))
    with pytest.raises(FileNotFoundError,match='Missing IBM EvolveGCN'):
        author_provenance('EvolveGCNH')


def test_empty_snapshot_ibm_topk_explicit_zero_context():
    class Dummy(torch.nn.Module):
        k=3
        def forward(self,x,mask):
            return x.T
    m=_ZeroActiveTopK(Dummy())
    x=torch.randn(5,4)
    empty=torch.full((5,1),-torch.inf)
    assert torch.equal(m(x,empty),torch.zeros(4,3))
    valid=torch.zeros(5,1)
    assert torch.equal(m(x,valid),x.T)


def test_default_independent_models_still_exist():
    for name in ('GConvGRU','EvolveGCNH','EvolveGCNO','DySAT','VGRNN'):
        m=LinkModel(name,hidden=8,in_dim=14)
        assert m.backend=='independent'


def test_author_evolve_adapter_stacks_two_author_layers(monkeypatch):
    from dppin import reference_backends as rb
    from dppin.models import Graph
    class FakeGRCU(torch.nn.Module):
        def __init__(self,args):
            super().__init__()
            self.linear=torch.nn.Linear(args.in_feats,args.out_feats)
            self.evolve_weights=torch.nn.Module()
            self.evolve_weights.choose_topk=torch.nn.Module()
            self.evolve_weights.choose_topk.k=args.out_feats
        def forward(self,adj,seq,mask=None):
            assert len(adj)==len(seq)
            assert mask is None or len(mask)==len(seq)
            return [torch.relu(self.linear(h)) for h in seq]
    monkeypatch.setattr(rb,'load_ibm_grcu',lambda kind:FakeGRCU)
    model=rb.AuthorEvolveGCN(5,4,'O')
    g=Graph([[0,1],[1,2]],4,'cpu')
    x=torch.randn(36,4,5)
    z,extra=model([g,g],x,[2,3])
    assert z.shape==(4,4) and extra.item()==0
    z.sum().backward()
    assert model.layer1.linear.weight.grad is not None


def test_author_manifest_does_not_silently_fallback(tmp_path):
    import csv
    from scripts.submit import create_command
    f=tmp_path/'manifest.csv'
    with f.open('w',newline='') as o:
        w=csv.DictWriter(o,fieldnames=['task_id','dataset','model','seed','network'])
        w.writeheader()
        w.writerow(dict(task_id=0,dataset='DPPIN-Uetz',model='EvolveGCNH',seed=42,network='causal'))
        w.writerow(dict(task_id=1,dataset='DPPIN-Uetz',model='GConvGRU',seed=42,network='causal'))
    cmd,groups,total=create_command(f,backend='author',device='cpu')
    assert groups==1 and total==2
    assert 'DPPIN_BACKEND=author' in ' '.join(cmd)
    with f.open('a',newline='') as o:
        csv.writer(o).writerow([2,'DPPIN-Uetz','DySAT',42,'causal'])
    with pytest.raises(ValueError,match='not implemented'):
        create_command(f,backend='author',device='cpu')


def test_gconvgru_loads_installed_source_without_temporal_package_init(monkeypatch, tmp_path):
    """Simulate broken package __init__: only its original leaf source is loaded."""
    from dppin import reference_backends as rb
    from importlib import metadata
    import sys
    source = tmp_path / 'torch_geometric_temporal' / 'nn' / 'recurrent' / 'gconv_gru.py'
    source.parent.mkdir(parents=True)
    source.write_text('''import torch
class GConvGRU(torch.nn.Module):
    def __init__(self, in_channels, out_channels, K=2, normalization='sym'):
        super().__init__()
        self.linear = torch.nn.Linear(in_channels, out_channels)
    def forward(self, X, edge_index, edge_weight=None, H=None):
        return self.linear(X)
''')
    class FakeDist:
        def locate_file(self, path):
            assert str(path).endswith('nn/recurrent/gconv_gru.py')
            return source
    real_dist=metadata.distribution
    real_version=metadata.version
    monkeypatch.setattr(metadata,'distribution',lambda name: FakeDist()
                        if name=='torch-geometric-temporal' else real_dist(name))
    monkeypatch.setattr(metadata,'version',lambda name:'0.56.2' if name=='torch-geometric-temporal'
                        else '2.7.0' if name=='torch-geometric' else real_version(name))
    # Submodule import need not attempt the installed temporal package itself.
    import types
    pyg=types.ModuleType('torch_geometric')
    pyg_nn=types.ModuleType('torch_geometric.nn')
    pyg_nn.ChebConv=object
    monkeypatch.setitem(sys.modules,'torch_geometric',pyg)
    monkeypatch.setitem(sys.modules,'torch_geometric.nn',pyg_nn)
    provenance=rb.author_provenance('GConvGRU')
    assert len(provenance['gconvgru_source_sha256'])==64
    cls=rb.load_installed_gconvgru()
    assert cls.__name__ == 'GConvGRU'
    cell=cls(5,4)
    x=torch.randn(6,5)
    assert cell(x,torch.empty((2,0),dtype=torch.long)).shape==(6,4)
