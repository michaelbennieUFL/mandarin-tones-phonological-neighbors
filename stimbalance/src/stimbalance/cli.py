"""Command line: stimbalance run|pools|check CONFIG.yaml [options]."""
from __future__ import annotations

import argparse
import sys

from .config import ConfigError, load_config
from .filters import FilterLog, nonce_pool, real_pool
from .lexicon import build_items
from .report import write_outputs
from .search import Problem, estimate, run_search


def _overrides(a) -> dict:
    o: dict = {}
    if a.n is not None:
        o.setdefault("set", {})["n"] = a.n
    if a.out:
        o.setdefault("output", {})["dir"] = a.out
    if getattr(a, "top_k", None):
        o.setdefault("search", {})["top_k"] = a.top_k
    if getattr(a, "method", None):
        o.setdefault("search", {})["method"] = a.method
    if getattr(a, "seed", None) is not None:
        o.setdefault("search", {})["seed"] = a.seed
    return o


def prepare(cfg: dict, log=print):
    items, info = build_items(cfg)
    flog = FilterLog()
    real = real_pool(items, cfg, flog)
    nonce = nonce_pool(items, cfg, flog)
    log(f"  real pool: {len(real)}   nonce pool: {len(nonce)}")
    return real, nonce, flog, info


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="stimbalance", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, h in (("run", "search for balanced sets and write all outputs"),
                    ("pools", "write the filtered real and nonce pools only"),
                    ("check", "validate the config and report pool sizes and search size")):
        s = sub.add_parser(name, help=h)
        s.add_argument("config")
        s.add_argument("--n", type=int, help="override set.n")
        s.add_argument("--out", help="override output.dir")
        if name == "run":
            s.add_argument("--top-k", type=int)
            s.add_argument("--method", choices=["auto", "exhaustive", "anneal"])
            s.add_argument("--seed", type=int)
    a = p.parse_args(argv)
    try:
        cfg = load_config(a.config, _overrides(a))
    except (ConfigError, FileNotFoundError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    print(f"stimbalance {a.cmd}: {a.config}")
    real, nonce, flog, info = prepare(cfg)
    P = Problem(real, nonce, cfg)
    if a.cmd == "check":
        est = estimate(P)
        print(f"  after removing unmatchable items: {est['real_pool']} real, {est['nonce_pool']} nonce")
        print(f"  {cfg['set']['n']}-combinations: {est['real_combinations']:,} real, {est['nonce_combinations']:,} nonce")
        print(flog.frame()[["group", "step", "before", "after"]].to_string(index=False))
        return 0
    if a.cmd == "pools":
        results, stats = [], {"method": "none", "evaluated": 0, "feasible": 0, "complete": True, **estimate(P)}
    else:
        results, stats = run_search(P, cfg)
    paths = write_outputs(cfg, P, results, stats, real, nonce, flog.frame(), info)
    print(f"  {len(results)} sets written to {paths['sets']}")
    print(f"  summary: {paths['summary']}")
    return 0 if (results or a.cmd == "pools") else 1


if __name__ == "__main__":
    raise SystemExit(main())
