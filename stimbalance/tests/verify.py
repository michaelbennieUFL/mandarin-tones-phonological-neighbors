"""Independent checker: re-derives every constraint from an output sets.tsv
and the pools, without using the search code."""
from collections import Counter

import pandas as pd

from stimbalance import phonology as ph


def check_sets(sets: pd.DataFrame, real_pool: pd.DataFrame, nonce_pool: pd.DataFrame, cfg: dict) -> list[str]:
    n = cfg["set"]["n"]
    m = cfg["set"]["matching"]
    ik = {"segment": "initial", "class": "initial_class", "place": "place", "voicing": "voicing", "none": None}[m["initial"]]
    fk = {"segment": "rime", "type": "final_type", "medial": "medial", "none": None}[m["final"]]
    R = real_pool.set_index("label")
    N = nonce_pool.set_index("label")
    errors = []
    for row in sets.itertuples(index=False):
        d = row._asdict()
        reals = [d[f"real{k+1}"] for k in range(n)]
        nonces = [d[f"nonce{k+1}"] for k in range(n)]
        rr, nn = R.loc[reals], N.loc[nonces]
        if len(set(reals)) != n or len(set(nonces)) != n:
            errors.append(f"rank {d['rank']}: duplicate items")
        if (rr[["freq_t1", "freq_t2", "freq_t3", "freq_t4"]] == 0).any(axis=None):
            errors.append(f"rank {d['rank']}: a real word lacks a tone")
        if (nn[["freq_t1", "freq_t2", "freq_t3", "freq_t4"]].fillna(0) != 0).any(axis=None):
            errors.append(f"rank {d['rank']}: a nonce has a tone frequency")
        keys_r = list(zip(rr[ik] if ik else [None] * n, rr[fk] if fk else [None] * n))
        keys_n = list(zip(nn[ik] if ik else [None] * n, nn[fk] if fk else [None] * n))
        if m["mode"] == "paired" and Counter(keys_r) != Counter(keys_n):
            errors.append(f"rank {d['rank']}: pairs do not match")
        if m["mode"] == "multiset":
            for j in (0, 1):
                if Counter(k[j] for k in keys_r) != Counter(k[j] for k in keys_n):
                    errors.append(f"rank {d['rank']}: multiset {j} differs")
        for f, lim in (cfg["set"].get("max_repeats") or {}).items():
            for grp in (rr, nn):
                if lim is not None and max(Counter(grp[f]).values()) > lim:
                    errors.append(f"rank {d['rank']}: {f} repeated more than {lim}")
        for c in cfg["set"].get("counts") or []:
            groups = {"real": [rr], "nonce": [nn], "each": [rr, nn], "total": [pd.concat([rr, nn])]}[c.get("group", "each")]
            for grp in groups:
                k = int((grp[c["feature"]] == c["value"]).sum())
                if c.get("min") is not None and k < c["min"]:
                    errors.append(f"rank {d['rank']}: {c} min violated ({k})")
                if c.get("max") is not None and k > c["max"]:
                    errors.append(f"rank {d['rank']}: {c} max violated ({k})")
        for b in cfg["balance"]:
            met = b["metric"]
            diff = abs(rr[met].mean() - nn[met].mean())
            if abs(diff - d[f"{met}_diff"]) > 1e-3:
                errors.append(f"rank {d['rank']}: {met}_diff reported {d[f'{met}_diff']} but is {diff:.4f}")
            if b.get("max_diff") is not None and diff > b["max_diff"] + 1e-9:
                errors.append(f"rank {d['rank']}: {met}_diff {diff:.3f} above max_diff")
    return errors
