"""Find sets of n real and n nonce items that satisfy the set constraints and
are balanced on the chosen metrics.

Matching modes (set.matching.mode)
  none      no matching of initials or finals between the groups
  multiset  the multiset of initial keys is the same in both groups, and so is
            the multiset of final keys (combinations may differ: bi+ke vs ki+be)
  paired    every real item has a nonce partner with the same (initial, final)
            key, i.e. the multisets of joint keys are equal

Two search methods
  exhaustive  every admissible combination; the result is complete
  anneal      simulated annealing with restarts; fast for large n, but
              heuristic: good sets can be missed
"""
from __future__ import annotations

import heapq
import itertools
import math
import random
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .config import MATCH_FINAL, MATCH_INITIAL


class Problem:
    def __init__(self, real: pd.DataFrame, nonce: pd.DataFrame, cfg: dict):
        self.cfg = cfg
        self.n = cfg["set"]["n"]
        m = cfg["set"]["matching"]
        self.mode = m.get("mode", "multiset")
        self.ik = MATCH_INITIAL[m.get("initial", "segment")]
        self.fk = MATCH_FINAL[m.get("final", "segment")]
        self.balance = cfg["balance"]
        self.cv_w = float(cfg["objective"].get("real_tone_cv_weight") or 0)
        self.max_repeats = {k: v for k, v in (cfg["set"]["max_repeats"] or {}).items() if v is not None}
        self.counts = cfg["set"]["counts"] or []

        # prune items that can never be matched
        real, nonce = real.reset_index(drop=True), nonce.reset_index(drop=True)
        if self.mode != "none":
            rk, nk = self._keys(real), self._keys(nonce)
            if self.mode == "paired":
                common = set(rk) & set(nk)
                real, nonce = real[[k in common for k in rk]], nonce[[k in common for k in nk]]
            else:
                ci = {k[0] for k in rk} & {k[0] for k in nk}
                cf = {k[1] for k in rk} & {k[1] for k in nk}
                real = real[[a in ci and b in cf for a, b in rk]]
                nonce = nonce[[a in ci and b in cf for a, b in nk]]
        self.R, self.N = real.reset_index(drop=True), nonce.reset_index(drop=True)
        self.groups = {"real": self.R, "nonce": self.N}
        self.key = {"real": self._keys(self.R), "nonce": self._keys(self.N)}
        feats = set(self.max_repeats) | {c["feature"] for c in self.counts}
        self.feat = {g: {f: df[f].tolist() for f in feats} for g, df in self.groups.items()}
        self.metric = {g: {b["metric"]: df[b["metric"]].astype(float).tolist() for b in self.balance}
                       for g, df in self.groups.items()}
        self.cv = self.R["tone_cv"].astype(float).tolist()
        self.min_tone = self.R["min_tone"].astype(float).tolist()
        self.sort_by = cfg["objective"].get("sort_by") or (
            [f"{b['metric']}_diff" for b in self.balance] + ["real_tone_cv"])

    # keys ---------------------------------------------------------------
    def _keys(self, df: pd.DataFrame) -> list[tuple]:
        ik = df[self.ik].tolist() if self.ik else [None] * len(df)
        fk = df[self.fk].tolist() if self.fk else [None] * len(df)
        return list(zip(ik, fk))

    def set_key(self, group: str, idx) -> tuple:
        ks = [self.key[group][i] for i in idx]
        if self.mode == "none":
            return ()
        if self.mode == "paired":
            return tuple(sorted(ks, key=repr))
        return (tuple(sorted((k[0] for k in ks), key=repr)), tuple(sorted((k[1] for k in ks), key=repr)))

    def mismatch(self, ridx, nidx) -> int:
        if self.mode == "none":
            return 0
        kr = [self.key["real"][i] for i in ridx]
        kn = [self.key["nonce"][i] for i in nidx]
        if self.mode == "paired":
            a, b = Counter(kr), Counter(kn)
            return sum(((a - b) + (b - a)).values())
        out = 0
        for j in (0, 1):
            a, b = Counter(k[j] for k in kr), Counter(k[j] for k in kn)
            out += sum(((a - b) + (b - a)).values())
        return out

    # constraints ----------------------------------------------------------
    def group_violation(self, group: str, idx) -> int:
        v = 0
        for f, lim in self.max_repeats.items():
            v += sum(max(0, c - lim) for c in Counter(self.feat[group][f][i] for i in idx).values())
        for c in self.counts:
            if c.get("group", "each") not in (group, "each"):
                continue
            k = sum(self.feat[group][c["feature"]][i] == c["value"] for i in idx)
            if c.get("min") is not None:
                v += max(0, c["min"] - k)
            if c.get("max") is not None:
                v += max(0, k - c["max"])
        return v

    def total_violation(self, ridx, nidx) -> int:
        v = 0
        for c in self.counts:
            if c.get("group") != "total":
                continue
            k = sum(self.feat["real"][c["feature"]][i] == c["value"] for i in ridx)
            k += sum(self.feat["nonce"][c["feature"]][i] == c["value"] for i in nidx)
            if c.get("min") is not None:
                v += max(0, c["min"] - k)
            if c.get("max") is not None:
                v += max(0, k - c["max"])
        return v

    # objective ----------------------------------------------------------
    def evaluate(self, ridx, nidx) -> dict:
        ridx, nidx = list(ridx), list(nidx)
        out = {}
        score = 0.0
        excess = 0.0
        for b in self.balance:
            m = b["metric"]
            mr, mn = self.metric["real"][m], self.metric["nonce"][m]
            a = sum(mr[i] for i in ridx) / len(ridx)
            c = sum(mn[i] for i in nidx) / len(nidx)
            d = abs(a - c)
            out[f"{m}_real"], out[f"{m}_nonce"], out[f"{m}_diff"] = a, c, d
            score += float(b.get("weight", 1.0) or 0) * d
            if b.get("max_diff") is not None and d > b["max_diff"]:
                excess += d - b["max_diff"]
        cv = [self.cv[i] for i in ridx if not math.isnan(self.cv[i])]
        out["real_tone_cv"] = sum(cv) / len(cv) if cv else float("nan")
        out["real_min_tone"] = min(self.min_tone[i] for i in ridx) if ridx else float("nan")
        score += self.cv_w * (out["real_tone_cv"] if not math.isnan(out["real_tone_cv"]) else 0)
        out["score"] = score
        out["_excess"] = excess
        return out

    def rank_key(self, ev: dict) -> tuple:
        key = []
        for s in self.sort_by:
            desc = s.startswith("-")
            v = ev[s.lstrip("-")]
            key.append(-v if desc else v)
        return tuple(key)

    def feasible(self, ridx, nidx, ev=None) -> bool:
        if self.mismatch(ridx, nidx) or self.group_violation("real", ridx) or self.group_violation("nonce", nidx):
            return False
        if self.total_violation(ridx, nidx):
            return False
        ev = ev or self.evaluate(ridx, nidx)
        return ev["_excess"] == 0


class TopK:
    def __init__(self, k: int):
        self.k, self.heap, self.seen, self.c = k, [], set(), 0

    def push(self, rank: tuple, item: tuple):
        sig = (tuple(sorted(item[0])), tuple(sorted(item[1])))
        if sig in self.seen:
            return
        neg = tuple(-x for x in rank)
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, (neg, self.c, sig, item))
            self.seen.add(sig)
        elif neg > self.heap[0][0]:
            old = heapq.heapreplace(self.heap, (neg, self.c, sig, item))
            self.seen.discard(old[2]); self.seen.add(sig)
        self.c += 1

    def result(self) -> list:
        return [it for _, _, _, it in sorted(self.heap, key=lambda x: tuple(-v for v in x[0]))]


def estimate(P: Problem) -> dict:
    cr, cn = math.comb(len(P.R), P.n), math.comb(len(P.N), P.n)
    return {"real_pool": len(P.R), "nonce_pool": len(P.N), "real_combinations": cr, "nonce_combinations": cn}


def exhaustive(P: Problem, top_k: int, max_seconds: float, log=print) -> tuple[list, dict]:
    """Index every admissible n-combination of the smaller pool by its match
    key, then walk the other pool depth-first, pruning any partial set whose
    partial key cannot be completed from the index side."""
    n = P.n
    est = estimate(P)
    small = "real" if est["real_combinations"] <= est["nonce_combinations"] else "nonce"
    big = "nonce" if small == "real" else "real"
    S, B = len(P.groups[small]), len(P.groups[big])
    t0 = time.time()
    index = defaultdict(list)
    for c in itertools.combinations(range(S), n):
        if P.group_violation(small, c) == 0:
            index[P.set_key(small, c)].append(c)
    # partial keys that can still be completed: keys of every k-subset of the indexed sets
    partial = [set() for _ in range(n + 1)]
    if P.mode == "paired":
        for key in index:
            for k in range(1, n):
                partial[k].update(itertools.combinations(key, k))
    elif P.mode == "multiset":
        # initials and finals are matched separately, so a partial set only
        # needs its initials inside I and its finals inside F of one full key
        for I, F in index:
            for k in range(1, n):
                subF = set(itertools.combinations(F, k))
                for sI in set(itertools.combinations(I, k)):
                    partial[k].update((sI, sF) for sF in subF)
    log(f"  indexed {sum(map(len, index.values()))} {small} sets ({len(index)} keys) in {time.time()-t0:.1f}s")

    top = TopK(top_k)
    stats = {"evaluated": 0, "feasible": 0, "complete": True}
    order = list(range(B))

    def visit(chosen: list, start: int):
        if time.time() - t0 > max_seconds:
            stats["complete"] = False
            return
        k = len(chosen)
        if k == n:
            if P.group_violation(big, chosen):
                return
            for match in index.get(P.set_key(big, chosen), ()):
                ridx, nidx = (match, chosen) if small == "real" else (chosen, match)
                stats["evaluated"] += 1
                if P.total_violation(ridx, nidx):
                    continue
                ev = P.evaluate(ridx, nidx)
                if ev["_excess"]:
                    continue
                stats["feasible"] += 1
                top.push(P.rank_key(ev), (tuple(ridx), tuple(nidx), ev))
            return
        for j in range(start, B - (n - k) + 1):
            nxt = chosen + [order[j]]
            if P.mode != "none" and len(nxt) < n and P.set_key(big, nxt) not in partial[len(nxt)]:
                continue
            if P.max_repeats and _repeat_violation(P, big, nxt):
                continue
            visit(nxt, j + 1)
            if not stats["complete"]:
                return

    visit([], 0)
    stats["seconds"] = round(time.time() - t0, 1)
    return top.result(), stats


def _repeat_violation(P: Problem, group: str, idx) -> bool:
    for f, lim in P.max_repeats.items():
        if max(Counter(P.feat[group][f][i] for i in idx).values()) > lim:
            return True
    return False


def anneal(P: Problem, top_k: int, restarts: int, iterations: int, seed: int, max_seconds: float,
           log=print) -> tuple[list, dict]:
    n = P.n
    rng = random.Random(seed)
    nR, nN = len(P.R), len(P.N)
    if nR < n or nN < n:
        return [], {"evaluated": 0, "feasible": 0, "complete": False, "seconds": 0}
    by_key = {g: defaultdict(list) for g in ("real", "nonce")}
    for g in by_key:
        for i, k in enumerate(P.key[g]):
            by_key[g][k].append(i)
    BIG = 1000.0
    scale = max(1e-9, sum(float(b.get("weight", 1) or 0) for b in P.balance) + P.cv_w)

    def cost(r, x):
        ev = P.evaluate(r, x)
        viol = (P.mismatch(r, x) + P.group_violation("real", r) + P.group_violation("nonce", x)
                + P.total_violation(r, x))
        return ev["score"] + BIG * viol + BIG * ev["_excess"], viol == 0 and ev["_excess"] == 0, ev

    top = TopK(top_k)
    stats = {"evaluated": 0, "feasible": 0, "complete": False}
    t0 = time.time()
    for rs in range(restarts):
        if time.time() - t0 > max_seconds:
            break
        r = rng.sample(range(nR), n)
        if P.mode == "paired":  # start from matched pairs where possible
            x = []
            for i in r:
                cands = [j for j in by_key["nonce"].get(P.key["real"][i], []) if j not in x]
                x.append(rng.choice(cands) if cands else rng.choice([j for j in range(nN) if j not in x]))
        else:
            x = rng.sample(range(nN), n)
        c, ok, ev = cost(r, x)
        T0 = max(1.0, c * 0.05) if c < BIG else BIG
        for it in range(iterations):
            T = T0 * (0.001 / T0) ** (it / max(1, iterations - 1)) if T0 > 0.001 else 0.001
            if P.mode != "none" and rng.random() < 0.5:
                mv = _structured_move(P, rng, r, x, by_key)
                if mv is not None:
                    tr, tx = mv
                    c2, ok2, ev2 = cost(tr, tx)
                    stats["evaluated"] += 1
                    if c2 <= c or rng.random() < math.exp(-(c2 - c) / (T * scale)):
                        r, x, c, ok, ev = tr, tx, c2, ok2, ev2
                        if ok:
                            stats["feasible"] += 1
                            top.push(P.rank_key(ev), (tuple(r), tuple(x), ev))
                    continue
            g = "real" if rng.random() < 0.5 else "nonce"
            cur, other = (r, x) if g == "real" else (x, r)
            size = nR if g == "real" else nN
            pos = rng.randrange(n)
            u = rng.random()
            if u < 0.4 and P.mode != "none":   # same key as the item it replaces
                cands = by_key[g][P.key[g][cur[pos]]]
            elif u < 0.7 and P.mode != "none":  # a key the other group needs
                og = "nonce" if g == "real" else "real"
                need = Counter(P.key[og][i] for i in other) - Counter(P.key[g][i] for i in cur)
                cands = [i for k in need for i in by_key[g].get(k, [])] if P.mode == "paired" else \
                    [i for i in range(size) if P.key[g][i][0] in {k[0] for k in need}
                     or P.key[g][i][1] in {k[1] for k in need}]
                cands = cands or range(size)
            else:
                cands = range(size)
            if isinstance(cands, range) or not len(cands):
                new = rng.randrange(size)
            else:
                new = rng.choice(cands)
            if new in cur:
                continue
            trial = list(cur); trial[pos] = new
            tr, tx = (trial, x) if g == "real" else (r, trial)
            c2, ok2, ev2 = cost(tr, tx)
            stats["evaluated"] += 1
            if c2 <= c or rng.random() < math.exp(-(c2 - c) / (T * scale)):
                r, x, c, ok, ev = tr, tx, c2, ok2, ev2
                if ok:
                    stats["feasible"] += 1
                    top.push(P.rank_key(ev), (tuple(r), tuple(x), ev))
    stats["seconds"] = round(time.time() - t0, 1)
    return top.result(), stats


def _structured_move(P: Problem, rng: random.Random, r: list, x: list, by_key: dict):
    """Moves that keep a matched set matched.

    pair:  swap out a real and a nonce with the same joint key for another
           real/nonce pair that shares a joint key.
    shift (multiset only): change the initial (or final) of one real and of
           one nonce from value a to value b, keeping their other half.
    """
    kr, kx = P.key["real"], P.key["nonce"]
    if P.mode == "paired" or rng.random() < 0.5:
        same = [(p, q) for p in range(len(r)) for q in range(len(x)) if kr[r[p]] == kx[x[q]]]
        if not same:
            return None
        p, q = rng.choice(same)
        keys = [k for k in by_key["real"] if k in by_key["nonce"]]
        k = rng.choice(keys)
        cr = [i for i in by_key["real"][k] if i not in r]
        cx = [j for j in by_key["nonce"][k] if j not in x]
        if not cr or not cx:
            return None
        r2, x2 = list(r), list(x)
        r2[p], x2[q] = rng.choice(cr), rng.choice(cx)
        return r2, x2
    j = rng.randrange(2)
    p = rng.randrange(len(r))
    a = kr[r[p]][j]
    qs = [q for q in range(len(x)) if kx[x[q]][j] == a]
    if not qs:
        return None
    q = rng.choice(qs)
    values = list({k[j] for k in by_key["real"]} & {k[j] for k in by_key["nonce"]} - {a})
    if not values:
        return None
    b = rng.choice(values)
    want_r = (b, kr[r[p]][1]) if j == 0 else (kr[r[p]][0], b)
    want_x = (b, kx[x[q]][1]) if j == 0 else (kx[x[q]][0], b)
    cr = [i for i in by_key["real"].get(want_r, []) if i not in r]
    cx = [i for i in by_key["nonce"].get(want_x, []) if i not in x]
    if not cr or not cx:
        return None
    r2, x2 = list(r), list(x)
    r2[p], x2[q] = rng.choice(cr), rng.choice(cx)
    return r2, x2


def run_search(P: Problem, cfg: dict, log=print) -> tuple[list, dict]:
    s = cfg["search"]
    est = estimate(P)
    method = s["method"]
    if method == "auto":
        small = min(est["real_combinations"], est["nonce_combinations"])
        if P.mode == "none":
            small = est["real_combinations"] * est["nonce_combinations"]
        method = "exhaustive" if small <= s["max_index_combinations"] else "anneal"
    log(f"  pools after pruning: {est['real_pool']} real, {est['nonce_pool']} nonce; method = {method}")
    if method == "exhaustive":
        res, stats = exhaustive(P, s["top_k"], s["max_seconds"], log)
        if not stats["complete"]:
            log("  WARNING: time limit reached; results are the best found so far, not the full set")
    else:
        res, stats = anneal(P, s["top_k"], s["restarts"], s["iterations"], s["seed"], s["max_seconds"], log)
    stats["method"] = method
    stats.update(est)
    return res, stats
