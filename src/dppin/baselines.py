"""History/phase/generation-rule baselines evaluated on identical candidates."""
from __future__ import annotations
import numpy as np
from .candidates import build
from .protocol import VAL_SOURCES, TEST_SOURCES, PROTOCOL_ID
from .evaluation import aggregate_steps, average_precision, select_threshold, summarize_step
from .rules import generated_scores, seasonal_forecast, causal_scores

BASELINES = ('persistence','edge_weight','edgebank_inf','frequency','recency',
             'seasonal12','phase_frequency','rule_seasonal','rule_seasonal_soft','oracle_expression')

def scores(d,t,candidates,method):
    n=d.n
    keys=candidates.pairs[:,0].astype(np.int64)*n+candidates.pairs[:,1]
    hist=d.inputs          # history the forecaster may read (hybrid: causal graphs)
    now=hist[t]
    if method=='persistence': return candidates.is_current.astype(float)
    if method=='edge_weight': return candidates.weights.astype(float)
    if method=='edgebank_inf':
        seen=set().union(*(set(s) for s in hist[:t+1]))
        return np.fromiter((float(k in seen) for k in keys),dtype=float)
    if method.startswith('rule_seasonal') or method=='oracle_expression':
        S=d.expression if method=='oracle_expression' else seasonal_forecast(d.expression,t)
        soft=method=='rule_seasonal_soft'
        rule=causal_scores if d.network_mode == 'causal' else generated_scores  # target rule
        result=rule(S,t+1,candidates.pairs,soft=soft)
        if soft: result=result+1e-6*candidates.weights # documented current-weight tie break
        return result
    if method=='seasonal12':
        prev=t+1-12
        if prev<0: return np.zeros(len(keys))
        old=hist[prev]
        return np.fromiter((float(k in old) for k in keys),dtype=float)
    count={};last={}
    for time in range(t+1):
        for key in hist[time]:
            count[key]=count.get(key,0)+1
            last[key]=time
    if method=='frequency':
        return np.fromiter((count.get(k,0)/(t+1) for k in keys),dtype=float)
    if method=='recency':
        return np.fromiter(((.98**(t-last[k]) + 1e-4*count[k]/(t+1)) if k in last else 0. for k in keys),dtype=float)
    if method=='phase_frequency':
        phase=(t+1)%12
        # At fixed phase, there are at most 2 already observed cycles at test.
        past=range(phase,t+1,12)
        return np.fromiter((sum(k in hist[p] for p in past)+.001*count.get(k,0)/(t+1) for k in keys),dtype=float)
    raise ValueError(method)

def run_baseline(d, method, protocol_seed=12345, universe='static_all'):
    if method not in BASELINES: raise ValueError(method)
    candidates={t:build(d,t,protocol_seed=protocol_seed,universe=universe)
                for t in (*VAL_SOURCES, *TEST_SOURCES)}
    raw={t:scores(d,t,candidates[t],method) for t in candidates}
    # Ranking scores are not required to be probabilities for threshold metrics.
    # Use a validation-only grid over observed val scores to select the cutoff.
    vals=[raw[t] for t in VAL_SOURCES]
    flat=np.concatenate(vals)
    finite=flat[np.isfinite(flat)]
    if len(finite)==0: raise RuntimeError('Baseline returned only nonfinite scores')
    low,high=float(finite.min()),float(finite.max())
    if high==low:
        threshold=high-.001
    else:
        norm=lambda s:(s-low)/(high-low)
        threshold=select_threshold([candidates[t].labels for t in VAL_SOURCES], [norm(raw[t]) for t in VAL_SOURCES])
    normalized={t:((raw[t]-low)/(high-low) if high>low else np.ones_like(raw[t])) for t in candidates}
    rows=[summarize_step(t,candidates[t],normalized[t],threshold) for t in TEST_SOURCES]
    # recorded so a reference baseline can be chosen on validation, never on test
    val_ap=[average_precision(candidates[t].labels,raw[t]) for t in VAL_SOURCES]
    return {'dataset':d.name,'model':method,'seed':None,'universe':universe,'network_mode':d.network_mode,
            'validation_AP':float(np.nanmean(val_ap)),'non_forecast':method=='oracle_expression',
            'threshold':threshold,'steps':rows,'summary':aggregate_steps(rows),'protocol_seed':protocol_seed,
            'protocol':{'id':PROTOCOL_ID, 'train_target_t':[3,11], 'validation_target_t':[12,23],
                        'test_target_t':[24,35], 'test_mode':'rolling_one_step_ahead'}, 'protocol_id':PROTOCOL_ID}
