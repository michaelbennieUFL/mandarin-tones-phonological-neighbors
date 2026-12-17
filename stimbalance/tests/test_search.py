"""Search on a small synthetic lexicon, checked against brute force."""
import itertools
from collections import Counter

import pandas as pd
import pytest
import yaml

from stimbalance.cli import prepare
from stimbalance.config import ConfigError, load_config
from stimbalance.search import Problem, anneal, exhaustive

REALS = [("p", "a"), ("p", "i"), ("t", "a"), ("t", "u"), ("k", "a"), ("k", "u"), ("m", "a"),
         ("s", "a n"), ("p", "a n"), ("t", "a n"), ("k", "o u"), ("x", "a")]
NONCES = [("p", "u"), ("t", "i"), ("k", "i"), ("m", "u"), ("s", "a"), ("p", "o u"), ("t", "o u"),
          ("x", "u"), ("s", "u"), ("k", "a n")]


def _lexicon(tmp_path):
    rows = []
    for i, (o, r) in enumerate(REALS):
        rows.append(dict(canonical_ipa=" ".join(((o,) if o != "∅" else ()) + tuple(r.split())), onset=o, rime=r,
                         corpus_pinyin="", sources="corpus", corpus_status="attested",
                         SyllableFrequency=10 + i, Tone1Frequency=1 + i, Tone2Frequency=2, Tone3Frequency=3 + i % 3,
                         Tone4Frequency=4))
    for o, r in NONCES:
        rows.append(dict(canonical_ipa=" ".join((o,) + tuple(r.split())), onset=o, rime=r, corpus_pinyin="",
                         sources="made_up", corpus_status="not_attested_in_corpus", SyllableFrequency=0,
                         Tone1Frequency=0, Tone2Frequency=0, Tone3Frequency=0, Tone4Frequency=0))
    p = tmp_path / "lex.tsv"
    pd.DataFrame(rows).to_csv(p, sep="\t", index=False)
    return p


def _cfg(tmp_path, **set_over):
    lex = _lexicon(tmp_path)
    s = {"n": 3, "matching": {"mode": "multiset", "initial": "segment", "final": "segment"}}
    s.update(set_over)
    c = {"data": {"lexicon": str(lex), "recompute_neighbors": True}, "set": s,
         "search": {"top_k": 1000, "max_seconds": 60}, "output": {"dir": str(tmp_path / "out")}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(c))
    return load_config(p)


def _brute(P):
    best = []
    for r in itertools.combinations(range(len(P.R)), P.n):
        for x in itertools.combinations(range(len(P.N)), P.n):
            if P.feasible(r, x):
                best.append((P.rank_key(P.evaluate(r, x)), r, x))
    return sorted(best)


@pytest.mark.parametrize("mode", ["multiset", "paired", "none"])
def test_exhaustive_equals_brute_force(tmp_path, mode):
    cfg = _cfg(tmp_path, matching={"mode": mode, "initial": "segment" if mode != "none" else "none",
                                   "final": "type" if mode == "paired" else "segment" if mode == "multiset" else "none"},
               counts=[{"feature": "monophthong", "value": True, "min": 1, "group": "each"}],
               max_repeats={"initial": 2})
    real, nonce, _, _ = prepare(cfg, log=lambda *a: None)
    P = Problem(real, nonce, cfg)
    brute = _brute(P)
    got, stats = exhaustive(P, 100_000, 60, log=lambda *a: None)
    assert stats["complete"]
    assert len(got) == len(brute) > 0
    assert [tuple(round(v, 9) for v in k) for k, _, _ in brute] == \
        [tuple(round(v, 9) for v in P.rank_key(e)) for _, _, e in got]


def test_multiset_allows_recombination(tmp_path):
    # pa + ti (real) can match pi + ta? Only if both exist; check multiset logic directly
    cfg = _cfg(tmp_path)
    real, nonce, _, _ = prepare(cfg, log=lambda *a: None)
    P = Problem(real, nonce, cfg)
    for r, x, _ in exhaustive(P, 10_000, 60, log=lambda *a: None)[0]:
        kr, kx = [P.key["real"][i] for i in r], [P.key["nonce"][j] for j in x]
        assert Counter(k[0] for k in kr) == Counter(k[0] for k in kx)
        assert Counter(k[1] for k in kr) == Counter(k[1] for k in kx)


def test_anneal_finds_the_optimum_on_small_problem(tmp_path):
    cfg = _cfg(tmp_path)
    real, nonce, _, _ = prepare(cfg, log=lambda *a: None)
    P = Problem(real, nonce, cfg)
    ex, _ = exhaustive(P, 10, 60, log=lambda *a: None)
    an, _ = anneal(P, 10, restarts=40, iterations=1500, seed=3, max_seconds=60, log=lambda *a: None)
    assert an, "anneal found no feasible set"
    assert P.rank_key(an[0][2]) == P.rank_key(ex[0][2])


def test_voiceless_filter(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["both"]["voicing"] = "voiceless"
    real, nonce, log, _ = prepare(cfg, log=lambda *a: None)
    assert "m" not in set(real.initial) | set(nonce.initial)


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("data: {lexicon: x.tsv}\nset: {n: 4, colour: red}\n")
    with pytest.raises(ConfigError):
        load_config(p)
