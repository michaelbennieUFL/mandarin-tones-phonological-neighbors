import copy
from pathlib import Path
import numpy as np
import pytest
from tone_f0_optimizer.toneopt.data import load_stats
from tone_f0_optimizer.toneopt.model import ToneObjective, PAIRS, pairwise_rms, curves, constraints_satisfied, ENDPOINT_A
from tone_f0_optimizer.toneopt.solvers import build_grid,repair_to_feasible,local_polish

ROOT=Path(__file__).resolve().parents[1]

def config():
    import yaml
    return yaml.safe_load((ROOT/'config.yaml').read_text())

@pytest.fixture
def model():
    return load_stats(ROOT/'data/tone_gaussian_parameters.tsv','3-dipping')

def test_closed_form_vs_dense_numeric(model):
    fitted=pairwise_rms(model.means)
    t=np.linspace(0,1,10001)
    y=curves(model.means,t)
    numeric=np.array([np.sqrt(np.trapezoid((y[i]-y[j])**2,t)) for i,j in PAIRS])
    assert np.allclose(fitted,numeric,atol=1e-6)

def test_hinge_is_zero_when_all_curves_coincide(model):
    cfg=config()['objective']
    obj=ToneObjective(model,cfg)
    identical=np.tile([3.,1.,-2.],(4,1))
    assert obj.scores(identical)['hinge']==0
    assert obj.scores(identical)['worst_rms']==0


def test_coefficient_rewards_favor_larger_values(model):
    cfg = config()['objective']
    cfg.update(separation_weight=0, hinge_weight=0, b_weight=2, c_weight=3)
    cfg['naturalness']['enabled'] = False
    obj = ToneObjective(model, cfg)
    theta = model.means.copy()
    theta[:, 1] += model.stds[:, 1]
    theta[:, 2] += model.stds[:, 2]
    assert obj.value(theta) == pytest.approx(5)

def test_torch_numpy_objectives_match(model):
    torch=pytest.importorskip('torch')
    cfg=config()['objective']
    cfg['naturalness']['enabled']=True
    obj=ToneObjective(model,cfg)
    arr=model.means.copy();arr[2,2]+=0.4
    expected=obj.value(arr)
    got=obj.torch_score(torch.tensor(arr,dtype=torch.float64)).item()
    assert np.isclose(expected,got,atol=1e-9), (expected,got)

def test_repair_grid_and_endpoints(model):
    cfg=config()
    grid=build_grid(model,cfg['grid'],cfg['constraints'])
    k=repair_to_feasible(model.means,grid,model.stds)
    theta=grid.decode(k)
    assert grid.feasible(k)
    assert constraints_satisfied(theta,grid.gap)
    endpoints = theta.sum(axis=1)
    assert endpoints[0] - endpoints[3] >= grid.gap - 1e-8
    assert endpoints[0] - endpoints[2] >= grid.gap - 1e-8
    assert theta[2, 0] - endpoints[2] >= grid.gap - 1e-8
    assert abs(theta[0, 2]) < 0.9 * abs(theta[2, 2])
    assert np.allclose(theta.reshape(-1)/grid.step,np.rint(theta.reshape(-1)/grid.step))
    assert np.all(theta>=model.means-cfg['constraints']['sd_range']*model.stds-1e-7)
    assert np.all(theta<=model.means+cfg['constraints']['sd_range']*model.stds+1e-7)


def test_discrete_polish_never_worsens(model):
    cfg=config();grid=build_grid(model,cfg['grid'],cfg['constraints'])
    k=repair_to_feasible(model.means,grid,model.stds)
    obj=ToneObjective(model,cfg['objective'])
    result,_=local_polish(k,grid,obj,cfg['solvers']['discrete_polish'])
    assert grid.feasible(result)
    assert obj.value(grid.decode(result))>=obj.value(grid.decode(k))-1e-10


def test_empty_feasible_box_raises(model):
    cfg=config()
    cfg['constraints']['sd_range']=0.0
    with pytest.raises(ValueError):
        build_grid(model,cfg['grid'],cfg['constraints'])


def test_configurable_mean_and_sd_overrides():
    baseline=load_stats(ROOT/'data/tone_gaussian_parameters.tsv','3-dipping')
    altered=load_stats(ROOT/'data/tone_gaussian_parameters.tsv','3-dipping',
                       mean_overrides={'2':{'a':-1.5}},sd_overrides={'4':{'c':6.0}})
    assert altered.means[1,0]==-1.5
    assert altered.stds[3,2]==pytest.approx(6.0)
    assert altered.means[0,0]==baseline.means[0,0]
    assert np.allclose(altered.covariances,altered.covariances.transpose(0,2,1))


def test_both_solvers_return_feasible_grid_in_smoke_mode(model):
    from tone_f0_optimizer.toneopt.solvers import run_global,run_adam
    cfg=config();grid=build_grid(model,cfg['grid'],cfg['constraints'])
    obj=ToneObjective(model,cfg['objective'])
    pol={'enabled':True,'max_passes':4,'pair_moves':False}
    global_opts=dict(cfg['solvers']['global'],restarts=1,max_iterations=1,population_multiplier=5,workers=2)
    pytest.importorskip('torch')
    adam_opts=dict(cfg['solvers']['adam'],restarts=1,steps=10)
    for method,fun,options in [('global',run_global,global_opts),('adam',run_adam,adam_opts)]:
        k,h=fun(model,grid,obj,options,pol,5)
        assert grid.feasible(k),method
        assert h
        assert np.isfinite(obj.value(grid.decode(k)))


def test_parallel_global_matches_serial(model):
    from tone_f0_optimizer.toneopt.solvers import run_global
    cfg = config()
    grid = build_grid(model, cfg['grid'], cfg['constraints'])
    obj = ToneObjective(model, cfg['objective'])
    options = dict(cfg['solvers']['global'], restarts=1, max_iterations=2,
                   population_multiplier=5)
    polish = {'enabled': False}
    serial, _ = run_global(model, grid, obj, dict(options, workers=1), polish, 5)
    parallel, history = run_global(model, grid, obj, dict(options, workers=2), polish, 5)
    assert grid.feasible(parallel)
    assert history
    assert np.isfinite(obj.value(grid.decode(parallel)))
    np.testing.assert_array_equal(parallel, serial)
