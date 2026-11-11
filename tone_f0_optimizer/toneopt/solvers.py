"""Discrete global search, projected continuous Adam, MILP lattice repair and local polish."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, differential_evolution, milp
from .data import DataModel
from .model import ENDPOINT_A, ToneObjective, constraints_satisfied


@dataclass
class Grid:
    step: float
    anchor: np.ndarray       # (12,)
    lower: np.ndarray        # integer (12,)
    upper: np.ndarray        # integer (12,)
    gap: float

    def decode(self, k) -> np.ndarray:
        return (self.anchor + self.step*np.asarray(k,dtype=float)).reshape(4,3)

    def round(self, theta) -> np.ndarray:
        k=np.rint((np.asarray(theta).reshape(12)-self.anchor)/self.step).astype(int)
        return np.clip(k,self.lower,self.upper)

    def feasible(self, k) -> bool:
        a=np.asarray(k)
        return bool(np.all(a>=self.lower) and np.all(a<=self.upper) and
                    np.all(np.abs(a-np.rint(a))<1e-8) and
                    constraints_satisfied(self.decode(a),self.gap))


def build_grid(model:DataModel, grid_cfg:dict, con_cfg:dict) -> Grid:
    step=float(grid_cfg['step'])
    range_sd=float(con_cfg['sd_range'])
    gap=float(con_cfg['minimum_endpoint_gap_st'])
    if not step>0 or range_sd<0 or gap<=0:
        raise ValueError('Grid step and minimum endpoint gap must be positive; sd_range >=0')
    means=model.means.reshape(12)
    sd=model.stds.reshape(12)
    if grid_cfg.get('anchor','zero')=='zero':
        anchor=np.zeros(12)
    elif grid_cfg.get('anchor')=='mean':
        anchor=means.copy()
    else:
        raise ValueError('grid.anchor must be zero or mean')
    lo=np.ceil((means-range_sd*sd-anchor)/step-1e-10).astype(int)
    hi=np.floor((means+range_sd*sd-anchor)/step+1e-10).astype(int)
    if np.any(lo>hi):
        offenders=[(i//3,i%3) for i in np.flatnonzero(lo>hi)]
        raise ValueError(f'No grid point inside coefficient SD bounds: {offenders}. Increase sd_range or reduce grid.step.')
    result=Grid(step,anchor,lo,hi,gap)
    # Check all three endpoint constraints jointly before starting any nonlinear search.
    repair_to_feasible(means,result,model.stds)
    return result


def repair_to_feasible(target_theta, grid:Grid, stds=None) -> np.ndarray:
    """MILP: nearest feasible discrete point in diagonal-SD-scaled L1 distance.

    Guarantees exact grid bounds and three linear endpoint inequalities if feasible.
    """
    target=np.asarray(target_theta,dtype=float).reshape(12)
    weights=1/np.maximum(np.asarray(stds).reshape(12),1e-6) if stds is not None else np.ones(12)
    n=12
    # Variables: integer k (12), nonnegative deviation u (12).
    # u >= anchor + step*k - target  => -step*k + u >= anchor-target
    # u >= target - (anchor + step*k) => step*k + u >= target-anchor
    A=np.zeros((3+2*n,2*n),dtype=float)
    A[:3,:n]=ENDPOINT_A*grid.step
    rhs=np.full(3+2*n,-np.inf)
    rhs[:3]=grid.gap-ENDPOINT_A@grid.anchor
    for j in range(n):
        A[3+j,j]=-grid.step
        A[3+j,n+j]=1
        rhs[3+j]=grid.anchor[j]-target[j]
        A[3+n+j,j]=grid.step
        A[3+n+j,n+j]=1
        rhs[3+n+j]=target[j]-grid.anchor[j]
    costs=np.r_[np.zeros(n),weights]
    low=np.r_[grid.lower,np.zeros(n)]
    upp=np.r_[grid.upper,np.full(n,np.inf)]
    integrality=np.r_[np.ones(n,dtype=int),np.zeros(n,dtype=int)]
    res=milp(c=costs,integrality=integrality,bounds=Bounds(low,upp),
             constraints=LinearConstraint(A,rhs,np.inf),
             options={'time_limit':20.0,'mip_rel_gap':0.001})
    if res.x is None:
        raise ValueError('No feasible parameter grid point satisfies the endpoint constraints. Increase sd_range or decrease minimum_endpoint_gap_st.')
    k=np.rint(res.x[:n]).astype(int)
    if not grid.feasible(k):
        raise RuntimeError(f'MILP returned invalid point: status={res.message}; {k}')
    return k


def local_polish(k,grid:Grid,objective:ToneObjective, cfg:dict):
    """Feasibility-preserving greedy 1-coordinate (optionally 2-coordinate) search."""
    cur=np.asarray(k,dtype=int).copy()
    best=objective.value(grid.decode(cur))
    if not cfg.get('enabled',True):
        return cur,0
    count=0
    for _ in range(int(cfg.get('max_passes',75))):
        nxt=cur.copy()
        nxt_score=best
        for j in range(12):
            for change in (-1,1):
                cand=cur.copy();cand[j]+=change
                if not grid.feasible(cand):continue
                score=objective.value(grid.decode(cand))
                if score>nxt_score+1e-10:
                    nxt,nxt_score=cand,score
        if np.array_equal(nxt,cur) and cfg.get('pair_moves',False):
            for j in range(12):
                for l in range(j+1,12):
                    for d1 in (-1,1):
                        for d2 in (-1,1):
                            cand=cur.copy();cand[j]+=d1;cand[l]+=d2
                            if not grid.feasible(cand):continue
                            score=objective.value(grid.decode(cand))
                            if score>nxt_score+1e-10:
                                nxt,nxt_score=cand,score
        if np.array_equal(nxt,cur):
            break
        cur,best=nxt,nxt_score
        count+=1
    return cur,count


def run_global(model:DataModel, grid:Grid, obj:ToneObjective, cfg:dict, polish_cfg:dict, seed:int):
    """Stochastic global-search differential evolution on integer lattice, NOT a global optimality proof."""
    feasible0=repair_to_feasible(model.means,grid,model.stds)
    best_k,best_v=local_polish(feasible0,grid,obj,polish_cfg)
    best_value=obj.value(grid.decode(best_k))
    history=[{'iteration':0,'restart':-1,'score':best_value,'kind':'start'}]
    constraints=(LinearConstraint(ENDPOINT_A*grid.step,
                                  grid.gap-ENDPOINT_A@grid.anchor,np.inf),)
    bounds=list(zip(grid.lower.astype(float),grid.upper.astype(float)))
    for restart in range(int(cfg.get('restarts',1))):
        def loss(k):
            return -obj.value(grid.decode(np.rint(k)))
        iteration=[0]
        def callback(intermediate_result):
            iteration[0]+=1
            if iteration[0] % 10 == 0:
                history.append({'iteration':iteration[0],'restart':restart,
                                'score':-float(intermediate_result.fun),'kind':'DE'})
        de=differential_evolution(
            loss,bounds=bounds,integrality=np.ones(12,dtype=bool),
            constraints=constraints,x0=best_k if restart==0 else feasible0,
            popsize=int(cfg['population_multiplier']),
            maxiter=int(cfg['max_iterations']),tol=float(cfg['tolerance']),
            mutation=(float(cfg['mutation_min']),float(cfg['mutation_max'])),
            recombination=float(cfg['recombination']),
            seed=seed+restart,polish=False,updating='immediate',
            callback=callback,workers=1)
        k=grid.round(grid.decode(np.rint(de.x)))
        if not grid.feasible(k):
            k=repair_to_feasible(grid.decode(k),grid,model.stds)
        k,passes=local_polish(k,grid,obj,polish_cfg)
        value=obj.value(grid.decode(k))
        history.append({'iteration':iteration[0],'restart':restart,'score':value,'kind':f'final_polish_{passes}'})
        if value>best_value:
            best_k,best_value=k,value
    return best_k,history


def run_adam(model:DataModel,grid:Grid,obj:ToneObjective,cfg:dict,polish_cfg:dict,seed:int):
    """Projected Adam in continuous space, followed by exact feasible lattice repair and discrete polishing."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    feasible0=repair_to_feasible(model.means,grid,model.stds)
    best_k,passed=local_polish(feasible0,grid,obj,polish_cfg)
    best_score=obj.value(grid.decode(best_k))
    history=[{'iteration':0,'restart':-1,'score':best_score,'kind':'start'}]
    low=torch.tensor(grid.decode(grid.lower).reshape(12),dtype=torch.float64)
    high=torch.tensor(grid.decode(grid.upper).reshape(12),dtype=torch.float64)
    mat=torch.as_tensor(ENDPOINT_A,dtype=torch.float64)
    gap=grid.gap
    for restart in range(int(cfg.get('restarts',1))):
        if restart==0:
            initial=grid.decode(feasible0).reshape(12)
        else:
            initial=grid.decode(feasible0).reshape(12)+rng.normal(0,float(cfg['initial_random_jitter_sd'])*model.stds.reshape(12))
            initial=np.clip(initial,low.numpy(),high.numpy())
        param=torch.nn.Parameter(torch.tensor(initial,dtype=torch.float64))
        opt=torch.optim.Adam([param],lr=float(cfg['learning_rate']))
        n_steps=int(cfg['steps'])
        for it in range(n_steps):
            opt.zero_grad()
            score=obj.torch_score(param)
            shortfall=torch.relu(gap-mat@param)
            loss=-score+float(cfg['constraint_penalty'])*torch.sum(shortfall**2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([param],float(cfg['gradient_clip']))
            opt.step()
            with torch.no_grad():
                param.clamp_(min=low,max=high)
            if (it+1)%max(n_steps//12,1)==0:
                history.append({'iteration':it+1,'restart':restart,'score':float(score.detach()),'kind':'continuous'})
        theta=param.detach().numpy().reshape(4,3)
        k=repair_to_feasible(theta,grid,model.stds)
        k,passes=local_polish(k,grid,obj,polish_cfg)
        value=obj.value(grid.decode(k))
        history.append({'iteration':n_steps,'restart':restart,'score':value,'kind':f'final_discrete_{passes}'})
        if value>best_score:
            best_k,best_score=k,value
    return best_k,history
