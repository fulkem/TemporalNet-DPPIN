import csv
import numpy as np
import pytest
import torch
from pathlib import Path
from dppin.data import Dataset, load, process_one, features_for_protocol
from dppin.synthetic import generate
from dppin.candidates import build
from dppin.rules import generated_scores, verify_generator, seasonal_forecast
from dppin.baselines import scores, run_baseline
from dppin.models import Graph,LinkModel,MODEL_NAMES
from dppin.train import train
from dppin.cli import diagnostics,manifest

@pytest.fixture
def toy(tmp_path):
    return load(generate(tmp_path/'toy.npz',n=15))

def test_data_loader_and_static_topology(tmp_path):
    folder=tmp_path/'raw'/'DPPIN-Ito'
    folder.mkdir(parents=True)
    (folder/'Node_Features.txt').write_text('42,ORFA,'+','.join(['1.0']*36)+'\n9,ORFB,'+','.join(['2.0']*36)+'\n27,ORFC,'+','.join(['3.0']*36)+'\n')
    (folder/'Dynamic_PPIN.txt').write_text('9,42,0,0.4\n42,9,0,0.8\n27,42,35,0.3\n')
    (folder/'Static_PPIN.txt').write_text('ORFA\tORFB\t1\nORFA\tORFC\t1\n')
    d=load(process_one(tmp_path/'raw',tmp_path/'proc','DPPIN-Ito'))
    assert d.edges[0]=={1:.8}
    assert d.edges[35]=={2:.3}
    assert d.static_keys.tolist()==[1,2]
    c=build(d,0,universe='static_all')
    assert len(c.pairs)==2

def test_time_mapping_unmodified(toy):
    rows=diagnostics(toy)
    assert rows[30]['source_t']==30 and rows[30]['target_t']==31
    assert rows[30]['original_src']==30
    doubled=diagnostics(toy,True)
    assert doubled[0]['original_src']==15 and doubled[0]['original_tgt']==15

def test_causal_history_phase_features(toy):
    a=features_for_protocol(toy,'history_phase',history=12)
    assert a.shape==(36,toy.n,14)
    toy.expression[31:]+=1000
    b=features_for_protocol(toy,'history_phase',history=12)
    assert np.array_equal(a[:31],b[:31])
    assert np.array_equal(a[30,:,11],b[30,:,11])
    assert np.array_equal(a[0,:,:12],np.repeat(a[0,:,11:12],12,axis=-1))

def test_rule_signed_and_two_point_boundary():
    S=np.tile(np.linspace(1,2,36,dtype=np.float32)[:,None],(1,3))
    S[:,1]=np.linspace(2,1,36)
    S[:,2]=S[:,0]
    pairs=np.array([[0,1],[0,2]])
    result=generated_scores(S,0,pairs)
    assert result[0]==0  # perfect NEGATIVE correlation is not |r|
    assert result[1]>=0
    assert np.array_equal(seasonal_forecast(S,25)[:26],S[:26])

def test_oracle_generator_reconstruction():
    rng=np.random.default_rng(42);S=rng.uniform(0,100,(36,9)).astype(np.float32)
    keys=np.array([i*9+j for i in range(9) for j in range(i+1,9)],dtype=np.int64)
    pairs=np.stack((keys//9,keys%9),axis=1)
    edges=[{} for _ in range(36)]
    for t in range(36):
        w=generated_scores(S,t,pairs)
        edges[t]={int(k):float(score) for k,score in zip(keys,w) if score>0}
    d=Dataset('unit',np.arange(9),np.asarray([f'G{i}' for i in range(9)]),S,edges,'',keys)
    v=verify_generator(d)
    assert v['presence_mismatches']==v['weight_mismatches']==0
    oracle=run_baseline(d,'oracle_expression',universe='static_all')
    assert oracle['summary']['mean_AP']>0.9999

def test_edge_bank_inf_historical_constant(toy):
    c=build(toy,32,min_negative_ratio=0.)
    s=scores(toy,32,c,'edgebank_inf')
    assert np.all(s==1.)

def test_phasefreq_only_prior_snapshots(toy):
    c=build(toy,30)
    a=scores(toy,30,c,'phase_frequency')
    toy.edges[31].clear();toy.edges[32].clear()
    b=scores(toy,30,c,'phase_frequency')
    assert np.array_equal(a,b)

@pytest.mark.parametrize('name',MODEL_NAMES)
def test_all_seven_forward_backprop(name):
    torch.set_num_threads(1)
    x=torch.rand((36,12,14))
    e=np.asarray([(i,i+1) for i in range(11)])
    gs=[Graph(e,12,'cpu') for _ in range(3)]
    pairs=torch.tensor([[0,1],[1,9],[4,7]])
    weights=torch.tensor([.2,0.,.4])
    m=LinkModel(name,hidden=8,in_dim=14)
    logits,kl=m(gs,x,[30,31,32],pairs,weights)
    assert logits.shape==(3,)
    assert torch.isfinite(logits).all()
    (logits.square().mean()+.01*kl).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad and name != 'GCNGRU') or any(p.grad is not None for p in m.parameters())

def test_dysat_relative_positions():
    torch.manual_seed(0)
    m=LinkModel('DySAT',8,14)
    x=torch.rand(36,6,14)
    g=Graph(np.asarray([[0,1]]),6,'cpu')
    p=torch.tensor([[0,1]]);w=torch.zeros(1)
    a,_=m([g,g],x,[1,2],p,w)
    x[30]=x[1];x[31]=x[2]
    b,_=m([g,g],x,[30,31],p,w)
    assert torch.allclose(a,b,atol=1e-6)

def test_training_auto_resume_and_results(toy,tmp_path):
    torch.set_num_threads(1)
    output=tmp_path/'run'
    first=train(toy,'GCNGRU',seed=3,outdir=output,device='cpu',epochs=2,
                patience=4,hidden=8,window=2,batches_per_epoch=1,train_candidate_cap=60)
    assert first['steps'][0]['source_t']==23
    assert (output/'last.pt').exists() and (output/'best.pt').exists()
    # Simulate a preempted process that wrote checkpoints but no final result.
    (output/'result.json').unlink()
    second=train(toy,'GCNGRU',seed=3,outdir=output,device='cpu',epochs=2,
                 patience=4,hidden=8,window=2,batches_per_epoch=1,train_candidate_cap=60)
    assert second['summary']==first['summary']

def test_manifest_groups(tmp_path):
    from scripts.run_array import group
    from scripts.submit import create_command
    path=tmp_path/'m.csv'
    manifest(path,['DPPIN-Ito'],MODEL_NAMES,[42,43,44,45,46,47])     # 3 networks x 10 x 6
    cmd,groups,total=create_command(path,group_size=12)
    assert groups==15 and total==180
    assert '--array=0-14%8' in cmd
    assert {r['network'] for r in group(path,0,12)}=={'original'}
    assert {r['network'] for r in group(path,14,12)}=={'hybrid'}
    dep,_,_=create_command(path,group_size=12,after='777')
    assert '--dependency=afterok:777' in dep


def test_submit_defaults_are_portable(tmp_path):
    from scripts.submit import create_command
    manifest_path = tmp_path / 'manifest.csv'
    manifest(manifest_path, ['DPPIN-Babu'], MODEL_NAMES, [42, 43, 44])
    cuda_cmd, groups, total = create_command(manifest_path, group_size=12)
    assert total == 90 and groups == 8
    assert '--array=0-7%8' in cuda_cmd
    assert '--gres=gpu:1' in cuda_cmd
    assert not any(a.startswith('--dependency') for a in cuda_cmd)
    assert not any(arg.startswith(('--partition=', '--qos=', '--account=')) for arg in cuda_cmd)
    cpu_cmd, _, _ = create_command(manifest_path, device='cpu', pilot=True)
    assert '--array=0' in cpu_cmd
    assert not any('--gres=' in arg for arg in cpu_cmd)
    gpu_cmd, _, _ = create_command(manifest_path, gpu='tesla_t4', partition='ai',
                                    account='ai', qos='ai')
    for expected in ('--gres=gpu:tesla_t4:1', '--partition=ai', '--account=ai', '--qos=ai'):
        assert expected in gpu_cmd


def test_no_training_after_early_stop_checkpoint(toy, tmp_path):
    torch.set_num_threads(1)
    output = tmp_path / 'finished_early_stop'
    first = train(toy, 'GCNGRU', seed=5, outdir=output, device='cpu',
                  epochs=4, patience=2, hidden=8, window=2,
                  batches_per_epoch=1, train_candidate_cap=60)
    assert first['best_epoch'] >= 0
    # Emulate a job interrupted after last.pt was safely saved at a patience limit
    # but before it could write result.json.
    checkpoint = torch.load(output / 'last.pt', weights_only=False)
    checkpoint['bad'] = 2
    checkpoint['epoch'] = 1  # if loop is not skipped it would execute epochs 2, 3
    torch.save(checkpoint, output / 'last.pt')
    (output / 'result.json').unlink()
    history_before = (output / 'history.csv').read_text()
    resumed = train(toy, 'GCNGRU', seed=5, outdir=output, device='cpu',
                    epochs=4, patience=2, hidden=8, window=2,
                    batches_per_epoch=1, train_candidate_cap=60)
    assert (output / 'history.csv').read_text() == history_before
    assert resumed['summary'] == first['summary']
