"""Load a YAML config, fill in defaults and reject unknown keys."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ITEM_FILTER_KEYS = {
    "include_initials", "exclude_initials",
    "include_initial_classes", "exclude_initial_classes",
    "include_places", "exclude_places",
    "voicing",
    "include_rimes", "exclude_rimes",
    "include_final_types", "exclude_final_types",
    "exclude_apical", "exclude_labels", "include_labels",
    "min_neighbor_count", "max_neighbor_count", "min_nd_z", "max_nd_z",
}
REAL_ONLY_KEYS = {"min_tone_frequency", "min_syllable_frequency", "max_tone_cv"}
NONCE_ONLY_KEYS = {
    "sources_any", "column_equals", "column_contains",
    "exclude_swaps", "exclude_taiwan_variants",
}

DEFAULTS = {
    "data": {
        "lexicon": None,            # metrics TSV (required)
        "extra_nonces": None,       # optional TSV of more nonce candidates
        "tone_frequency_xls": None,  # optional Tseng 3_Syllablefrequencytone.xls
        "syllable_frequency_xls": None,  # optional Tseng 4_Syllablefrequency.xls
        "recompute_neighbors": False,
    },
    "lexicon": {
        "known_words": [],          # pinyin of real words missing from the corpus
        "nasal_pairs": None,        # null = phonology.DEFAULT_NASAL_PAIRS
        "sibilant_pairs": None,     # null = phonology.DEFAULT_SIBILANT_PAIRS
        "swap_basis": "ipa",        # ipa (segments) | pinyin (spelling, e.g. juang->juan)
    },
    "real": {
        "require_all_tones": True,  # all four tone frequencies > 0
        "min_tone_frequency": 1,
    },
    "nonce": {
        "source": "lexicon",        # lexicon | extra | both
        "require_zero_tones": True,  # all four tone frequencies == 0
    },
    "both": {},
    "set": {
        "n": 4,
        "matching": {"mode": "multiset", "initial": "segment", "final": "segment"},
        "max_repeats": {},          # e.g. {initial: 2, rime: 1}
        "counts": [],               # e.g. [{feature: monophthong, value: true, min: 1, group: each}]
    },
    "balance": [
        {"metric": "neighbor_count", "weight": 1.0, "max_diff": None},
        {"metric": "nd_z", "weight": 1.0, "max_diff": None},
    ],
    "objective": {
        "real_tone_cv_weight": 0.0,
        "sort_by": None,            # null = balance diffs in order, then real_tone_cv
    },
    "search": {
        "method": "auto",           # auto | exhaustive | anneal
        "max_index_combinations": 5_000_000,
        "max_seconds": 600,
        "top_k": 100,
        "seed": 1,
        "restarts": 200,
        "iterations": 4000,
    },
    "output": {
        "dir": "out",
        "prefix": "",
        "item_sets": 100,           # how many top sets get per-item rows in set_items.tsv
    },
}

SECTION_KEYS = {
    "data": set(DEFAULTS["data"]),
    "lexicon": set(DEFAULTS["lexicon"]),
    "real": set(DEFAULTS["real"]) | ITEM_FILTER_KEYS | REAL_ONLY_KEYS,
    "nonce": set(DEFAULTS["nonce"]) | ITEM_FILTER_KEYS | NONCE_ONLY_KEYS,
    "both": ITEM_FILTER_KEYS,
    "set": set(DEFAULTS["set"]),
    "objective": set(DEFAULTS["objective"]),
    "search": set(DEFAULTS["search"]),
    "output": set(DEFAULTS["output"]),
}
FEATURES = {
    "initial", "initial_class", "place", "voicing", "rime", "final_type",
    "medial", "coda", "monophthong", "apical",
}
MATCH_INITIAL = {"segment": "initial", "class": "initial_class", "place": "place",
                 "voicing": "voicing", "none": None}
MATCH_FINAL = {"segment": "rime", "type": "final_type", "medial": "medial", "none": None}
BALANCE_METRICS = {"neighbor_count", "nd", "nd_z", "phonotactic_probability",
                   "phonotactic_probability_z", "onset_token_frequency"}


class ConfigError(ValueError):
    pass


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def validate(cfg: dict) -> None:
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ConfigError(f"unknown top-level keys: {sorted(unknown)}")
    for sec, allowed in SECTION_KEYS.items():
        bad = set(cfg.get(sec) or {}) - allowed
        if bad:
            raise ConfigError(f"unknown keys in '{sec}': {sorted(bad)}; allowed: {sorted(allowed)}")
    if not cfg["data"]["lexicon"]:
        raise ConfigError("data.lexicon is required")
    if cfg["nonce"]["source"] not in ("lexicon", "extra", "both"):
        raise ConfigError("nonce.source must be lexicon, extra or both")
    if cfg["nonce"]["source"] != "lexicon" and not cfg["data"]["extra_nonces"]:
        raise ConfigError("nonce.source uses 'extra' but data.extra_nonces is not set")
    s = cfg["set"]
    if not isinstance(s["n"], int) or s["n"] < 1:
        raise ConfigError("set.n must be a positive integer")
    m = s["matching"]
    if m.get("mode") not in ("none", "multiset", "paired"):
        raise ConfigError("set.matching.mode must be none, multiset or paired")
    if m.get("initial", "segment") not in MATCH_INITIAL:
        raise ConfigError(f"set.matching.initial must be one of {sorted(MATCH_INITIAL)}")
    if m.get("final", "segment") not in MATCH_FINAL:
        raise ConfigError(f"set.matching.final must be one of {sorted(MATCH_FINAL)}")
    for f in s["max_repeats"]:
        if f not in FEATURES:
            raise ConfigError(f"set.max_repeats: unknown feature '{f}'; use one of {sorted(FEATURES)}")
    for c in s["counts"]:
        if c.get("feature") not in FEATURES:
            raise ConfigError(f"set.counts: unknown feature in {c}; use one of {sorted(FEATURES)}")
        if "value" not in c or ("min" not in c and "max" not in c):
            raise ConfigError(f"set.counts entry needs feature, value and min and/or max: {c}")
        if c.get("group", "each") not in ("real", "nonce", "each", "total"):
            raise ConfigError(f"set.counts group must be real, nonce, each or total: {c}")
    for b in cfg["balance"]:
        if b.get("metric") not in BALANCE_METRICS:
            raise ConfigError(f"balance metric '{b.get('metric')}' not in {sorted(BALANCE_METRICS)}")
    if cfg["search"]["method"] not in ("auto", "exhaustive", "anneal"):
        raise ConfigError("search.method must be auto, exhaustive or anneal")
    for sec in ("real", "nonce", "both"):
        v = (cfg.get(sec) or {}).get("voicing")
        if v not in (None, "any", "voiced", "voiceless"):
            raise ConfigError(f"{sec}.voicing must be any, voiced or voiceless")
    if cfg["lexicon"]["swap_basis"] not in ("ipa", "pinyin"):
        raise ConfigError("lexicon.swap_basis must be ipa or pinyin")
    sw = (cfg["nonce"] or {}).get("exclude_swaps") or []
    if set(sw) - {"nasal", "retroflex"}:
        raise ConfigError("nonce.exclude_swaps accepts nasal and/or retroflex")


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    for sec in ("real", "nonce", "both"):
        user.setdefault(sec, {})
        if user[sec] is None:
            user[sec] = {}
    cfg = _merge(DEFAULTS, user)
    if "balance" in user:  # a list replaces the default list
        cfg["balance"] = user["balance"]
    if overrides:
        cfg = _merge(cfg, overrides)
    validate(cfg)
    base = path.parent
    for k in ("lexicon", "extra_nonces", "tone_frequency_xls", "syllable_frequency_xls"):
        p = cfg["data"][k]
        if p and not Path(p).is_absolute():
            cfg["data"][k] = str((base / p).resolve())
    cfg["_config_path"] = str(path.resolve())
    return cfg
