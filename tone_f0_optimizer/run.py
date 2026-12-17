#!/usr/bin/env python3
"""Run global DE, projected-Adam optimization, or both, from a single YAML file.

Usage:
    python run.py --config config.yaml --method both
    python run.py --config config.yaml --method global
    python run.py --config config.yaml --method adam
"""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import yaml
from .toneopt.data import load_stats
from .toneopt.model import ToneObjective, constraints_satisfied
from .toneopt.solvers import build_grid, run_global, run_adam
from .toneopt.export import write_method,write_comparison


def main(default_method: str = "both"):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    default_config = Path(__file__).with_name('config.yaml')
    p.add_argument('--config',type=Path,default=default_config)
    p.add_argument('--method',choices=['global','adam','both'],default=default_method)
    args=p.parse_args()
    config_path=args.config.resolve()
    cfg=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    root=config_path.parent
    degree=cfg['data'].get('polynomial_degree', 2)
    if degree not in (2, 3):
        raise ValueError('data.polynomial_degree must be 2 or 3')
    stats_key='cubic_gaussian_stats_tsv' if degree == 3 else 'gaussian_stats_tsv'
    stats_path=(root/cfg['data'][stats_key]).resolve()
    out=(root/cfg['outputs']['directory']).resolve()
    out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(config_path,out/'config_used.yaml')
    model=load_stats(stats_path,cfg['data']['tone3_category'],
                     mean_overrides={str(k):v for k,v in cfg['data'].get('mean_overrides',{}).items()},
                     sd_overrides={str(k):v for k,v in cfg['data'].get('sd_overrides',{}).items()})
    if model.means.shape[1] != degree + 1:
        raise ValueError('Gaussian statistics do not match polynomial degree')
    grid=build_grid(model,cfg['grid'],cfg['constraints'])
    obj=ToneObjective(model,cfg['objective'])
    seed=int(cfg['seed'])
    methods=['global','adam'] if args.method=='both' else [args.method]
    summaries={};solutions={}
    baseline=obj.scores(model.means)
    summaries['reference']={key:baseline[key] for key in
                            ('score','separation','worst_rms','mean_rms','hinge','naturalness','b_reward','c_reward','mean_time_above')}
    print('Empirical reference objective:',round(baseline['score'],5))
    for method in methods:
        if not cfg['solvers'][method].get('enabled',True):
            print(f'Skipping disabled optimizer: {method}');continue
        print(f'Running {method} optimizer...',flush=True)
        polish_cfg=cfg['solvers']['discrete_polish']
        if method=='global':
            k,history=run_global(model,grid,obj,cfg['solvers']['global'],polish_cfg,seed)
        else:
            k,history=run_adam(model,grid,obj,cfg['solvers']['adam'],polish_cfg,seed)
        theta=grid.decode(k)
        if not grid.feasible(k):
            raise AssertionError('Invalid optimized solution')
        lo=model.means-float(cfg['constraints']['sd_range'])*model.stds
        hi=model.means+float(cfg['constraints']['sd_range'])*model.stds
        if not(np.all(theta>=lo-1e-7) and np.all(theta<=hi+1e-7)):
            raise AssertionError('Optimized coefficients violate SD bounds')
        metrics=write_method(out/method,method,grid,k,model,obj,cfg,history)
        summaries[method]=metrics;solutions[method]=theta
        print(f"  score={metrics['score']:.5f}  separation={metrics['separation']:.5f}"
              f"  hinge={metrics['hinge']:.5f}  time>threshold={metrics['mean_time_above']:.3f}",flush=True)
    if solutions:
        write_comparison(out,model,summaries,solutions,obj.threshold,int(cfg['outputs']['plot_dpi']))
    (out/'run_summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    print('Saved outputs to:',out)


if __name__=='__main__':main()
