"""Faithful numerical reimplementation of DongqiFu/DPPIN main.py construction.

Original model: per-12-point cycle activity thresholds; signed r >= .5;
2-point PCC at each cycle boundary, 3-point centered PCC otherwise.
This is an oracle when given actual future expression, not a forecasting result.
"""
from __future__ import annotations
import numpy as np

def activity(S):
    S = np.asarray(S, dtype=np.float32)
    if S.ndim != 2 or S.shape[0] != 36:
        raise ValueError('Expected [36, N] expression')
    a = np.zeros(S.shape, dtype=np.float64)
    for c in range(3):
        blk = S[12*c:12*c+12]
        mean = blk.mean(0, dtype=np.float64)
        sd = blk.std(0, dtype=np.float64)
        spread = sd*(1-1/(1+sd**2))
        out = a[12*c:12*c+12]
        for k,p in ((1,.68),(2,.95),(3,.99)):
            out[blk >= mean+k*spread] = p
    return a

def signed_pearson(S, s, u, v):
    phase = s%12
    times = [s,s+1] if phase == 0 else ([s-1,s] if phase==11 else [s-1,s,s+1])
    a = S[times][:,u].astype(np.float64)
    b = S[times][:,v].astype(np.float64)
    a = a-a.mean(axis=0)
    b = b-b.mean(axis=0)
    den = np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (a*b).sum(axis=0)/den
    return np.nan_to_num(r, nan=0., posinf=0., neginf=0.)

def generated_scores(S, s, pairs, soft=False):
    S = np.asarray(S, dtype=np.float32)
    p = np.asarray(pairs, dtype=np.int64)
    u,v=p[:,0],p[:,1]
    a = activity(S)[s]
    r = signed_pearson(S,s,u,v)
    r = np.maximum(r,0.) if soft else np.where(r>=.5,r,0.)
    return a[u]*a[v]*r

def seasonal_forecast(S,t):
    """Forecast times > t by copying the same phase of the previous cycle.

    For early times <12, the safe fallback is the current observation.
    Observed expression after t is NOT accessed (the caller retains the original
    array for tests, but every future entry is overwritten before the generator).
    """
    result=np.asarray(S, dtype=np.float32).copy()
    for s in range(t+1,len(result)):
        result[s]=result[s-12] if s>=12 else result[t]
    return result

def verify_generator(d):
    """Check every static pair x snapshot against the stored graphs, including weights.

    original: stored targets vs the re-implemented Fu & He rule (a real check against the
    published Dynamic_PPIN.txt). causal: self-consistency with the causal rule.
    hybrid: targets vs the original rule AND inputs vs the causal rule.
    """
    if d.static_keys is None: raise ValueError('Static network required')
    n=d.n
    keys=d.static_keys.astype(np.int64)
    pairs=np.stack((keys//n,keys%n),axis=1)
    checks=[(d.edges, causal_scores if d.network_mode=='causal' else generated_scores)]
    if d.network_mode=='hybrid':
        checks.append((d.inputs, causal_scores))
    mismatched_presence=mismatched_weight=0
    total=0
    for maps,rule in checks:
        for t in range(d.steps):
            got=rule(d.expression,t,pairs)
            expected=np.array([maps[t].get(int(k),0.) for k in keys])
            mismatched_presence+=int(np.count_nonzero((got>0)!=(expected>0)))
            mismatched_weight+=int(np.count_nonzero((got>0)&(expected>0)&(np.abs(got-expected)>1e-4)))
            total+=len(keys)
    return {'dataset':d.name,'network_mode':d.network_mode,'checked_static_pair_snapshots':total,
            'presence_mismatches':mismatched_presence,'weight_mismatches':mismatched_weight}


# NEW benchmark (not Fu & He's original graph construction). The entire
# time-t graph is measurable at t from a rolling activity estimate and backward
# 3-observation signed correlation. This prevents the original centered-window
# generator from exposing x_(t+1) through observed G_t.
CAUSAL_RULE_VERSION = 'rolling12_backward3_signed_r_expanding_prefix3_cycle_holdout_v1'
# The first two timestamps have insufficient observations for a 3-point PCC.
# At times 2..10 use a causal expanding prefix, NOT an empty 12-point burn-in.
# These early graphs can be denser because threshold variance is estimated from
# fewer observations. Report early graph densities and treat it as a limitation.
CAUSAL_BURN_IN = 2

def causal_activity(S, t):
    """Protein activity with an online window ending at t (never whole-cycle future)."""
    if t < 0 or t >= len(S):
        raise IndexError(t)
    S=np.asarray(S,dtype=np.float64)
    block=S[max(0,t-11):t+1]
    mu=block.mean(axis=0)
    sd=block.std(axis=0)
    spread=sd*(1-1/(1+sd**2))
    a=np.zeros(S.shape[1],dtype=np.float64)
    for k,p in ((1,.68),(2,.95),(3,.99)):
        a[S[t]>=mu+k*spread]=p
    return a


def causal_scores(S,t,pairs,soft=False):
    """Graph-at-t uses expression <=t only. PCC uses at most t-2,t-1,t.

    For t<2 there are not enough points for correlation and graphs are empty.
    For 2<=t<=10 activity uses the prefix [0,t], so the first cycle is usable
    for supervised training without reading future expression. Later thresholds
    use 12 trailing points, including across cycle boundaries. This remains a
    constructed *expression-derived* network, not directly measured PPIs.
    """
    p=np.asarray(pairs,dtype=np.int64).reshape(-1,2)
    S=np.asarray(S,dtype=np.float64)
    if t<CAUSAL_BURN_IN:return np.zeros(len(p),dtype=np.float64)
    u,v=p[:,0],p[:,1]
    a=causal_activity(S,t)
    X=S[t-2:t+1,u];Y=S[t-2:t+1,v]
    X=X-X.mean(axis=0);Y=Y-Y.mean(axis=0)
    den=np.sqrt((X*X).sum(axis=0)*(Y*Y).sum(axis=0))
    with np.errstate(divide='ignore',invalid='ignore'):
        r=np.nan_to_num((X*Y).sum(axis=0)/den,nan=0.,posinf=0.,neginf=0.)
    r=np.maximum(r,0.) if soft else np.where(r>=.5,r,0.)
    return a[u]*a[v]*r


def make_causal_edges(S,static_keys,n):
    keys=np.asarray(static_keys,dtype=np.int64)
    pairs=np.stack((keys//n,keys%n),axis=1)
    graphs=[]
    for t in range(len(S)):
        values=causal_scores(S,t,pairs)
        graphs.append({int(k):float(v) for k,v in zip(keys,values) if v>0})
    return graphs
