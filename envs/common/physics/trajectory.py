"""Bounded forward-model selection against observed object trajectories."""
import copy
import numpy as np


def trajectory_loss(time, predicted, observed_time, observed, held_out=False):
    """Temporal holdout measures interpolation, not an independent real trial."""
    time=np.asarray(time); observed_time=np.asarray(observed_time)
    predicted=np.asarray(predicted); observed=np.asarray(observed)
    if time[-1]+1e-6<observed_time[-1]:
        return float('inf')
    if predicted.ndim==1: predicted=predicted[:,None]
    if observed.ndim==1: observed=observed[:,None]
    estimate=np.column_stack([np.interp(observed_time,time,predicted[:,j]) for j in range(predicted.shape[1])])
    mask=np.arange(len(observed_time))%5==0
    if not held_out: mask=~mask
    return float(np.sqrt(np.mean((estimate[mask]-observed[mask])**2)))


def candidates(cfg):
    """Vary only one identifiable effective resistance; keep mass/inertia priors.

    Single-view, mostly one-direction motion cannot identify every friction,
    mass and compliance coefficient separately. Expose this bounded family.
    """
    from .profiles import resolved_model
    p=resolved_model(cfg)['parameters']; task=cfg['task_name']
    if task=='peg_insertion': path=['resistance_n']; nominal=p['resistance_n'];bounds=[5.,70.]
    elif task=='close_laptop':
        path=['effective_odd_resistance_nm','nominal'];nominal=p[path[0]][path[1]];bounds=[.42,1.6]
    else:
        path=['door','closing_peak_n'];nominal=p[path[0]][path[1]];bounds=[3.,20.]
    values=sorted(set(float(np.clip(nominal*factor,*bounds)) for factor in (1.,.5,1.5)))
    if task=='peg_insertion':
        peak=cfg.get('replay',{}).get('force_calibration',{}).get('peak_n')
        if peak is not None:
            values=sorted(set(values+[float(np.clip(peak,*bounds))]))
    values.remove(float(np.clip(nominal,*bounds)));values.insert(0,float(np.clip(nominal,*bounds)))
    result=[]
    for value in values:
        c=copy.deepcopy(cfg);node=c['physics']['parameters']
        for part in path[:-1]: node=node.setdefault(part,{})
        node[path[-1]]=value
        result.append((value,c))
    return path,bounds,result
