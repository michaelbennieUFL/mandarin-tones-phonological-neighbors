"""Build the real and nonce pools and apply the item-level filters."""
from __future__ import annotations

import pandas as pd

from .lexicon import TONES


class FilterLog:
    def __init__(self):
        self.rows: list[dict] = []

    def apply(self, df: pd.DataFrame, group: str, name: str, keep: pd.Series) -> pd.DataFrame:
        keep = keep.reindex(df.index).fillna(False).astype(bool)
        removed = df.loc[~keep, "label"].tolist()
        self.rows.append({"group": group, "step": name, "before": len(df), "after": int(keep.sum()),
                          "removed": len(removed), "removed_items": " ".join(sorted(removed))})
        return df[keep]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["group", "step", "before", "after", "removed", "removed_items"])


def _as_list(v) -> list:
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


def _matches(series_ipa: pd.Series, series_py: pd.Series, values) -> pd.Series:
    vals = {str(v) for v in _as_list(values)}
    return series_ipa.astype(str).isin(vals) | series_py.astype(str).isin(vals)


def apply_item_filters(df: pd.DataFrame, spec: dict, group: str, log: FilterLog) -> pd.DataFrame:
    """Filters shared by both groups (see README for every key)."""
    s = spec or {}
    if s.get("include_initials") is not None:
        df = log.apply(df, group, f"include_initials {s['include_initials']}",
                       _matches(df.initial, df.initial_pinyin, s["include_initials"]))
    if s.get("exclude_initials"):
        df = log.apply(df, group, f"exclude_initials {s['exclude_initials']}",
                       ~_matches(df.initial, df.initial_pinyin, s["exclude_initials"]))
    if s.get("include_initial_classes") is not None:
        df = log.apply(df, group, f"include_initial_classes {s['include_initial_classes']}",
                       df.initial_class.isin(_as_list(s["include_initial_classes"])))
    if s.get("exclude_initial_classes"):
        df = log.apply(df, group, f"exclude_initial_classes {s['exclude_initial_classes']}",
                       ~df.initial_class.isin(_as_list(s["exclude_initial_classes"])))
    if s.get("include_places") is not None:
        df = log.apply(df, group, f"include_places {s['include_places']}",
                       df.place.isin(_as_list(s["include_places"])))
    if s.get("exclude_places"):
        df = log.apply(df, group, f"exclude_places {s['exclude_places']}",
                       ~df.place.isin(_as_list(s["exclude_places"])))
    if s.get("voicing") in ("voiced", "voiceless"):
        df = log.apply(df, group, f"voicing {s['voicing']}", df.voicing.eq(s["voicing"]))
    if s.get("include_rimes") is not None:
        df = log.apply(df, group, f"include_rimes {s['include_rimes']}",
                       _matches(df.rime, df.rime_pinyin, s["include_rimes"]))
    if s.get("exclude_rimes"):
        df = log.apply(df, group, f"exclude_rimes {s['exclude_rimes']}",
                       ~_matches(df.rime, df.rime_pinyin, s["exclude_rimes"]))
    if s.get("include_final_types") is not None:
        df = log.apply(df, group, f"include_final_types {s['include_final_types']}",
                       df.final_type.isin(_as_list(s["include_final_types"])))
    if s.get("exclude_final_types"):
        df = log.apply(df, group, f"exclude_final_types {s['exclude_final_types']}",
                       ~df.final_type.isin(_as_list(s["exclude_final_types"])))
    if s.get("exclude_apical"):
        df = log.apply(df, group, "exclude_apical", ~df.apical)
    if s.get("include_labels") is not None:
        df = log.apply(df, group, "include_labels", df.label.isin(_as_list(s["include_labels"])))
    if s.get("exclude_labels"):
        df = log.apply(df, group, f"exclude_labels {s['exclude_labels']}",
                       ~df.label.isin(_as_list(s["exclude_labels"])))
    for key, col, op in (("min_neighbor_count", "neighbor_count", "ge"), ("max_neighbor_count", "neighbor_count", "le"),
                         ("min_nd_z", "nd_z", "ge"), ("max_nd_z", "nd_z", "le")):
        if s.get(key) is not None:
            v = s[key]
            df = log.apply(df, group, f"{key} {v}", df[col] >= v if op == "ge" else df[col] <= v)
    return df


def real_pool(items: pd.DataFrame, cfg: dict, log: FilterLog) -> pd.DataFrame:
    r = cfg["real"]
    df = log.apply(items, "real", "attested in lexicon", items.attested & items.origin.eq("lexicon"))
    if r.get("require_all_tones", True):
        mt = r.get("min_tone_frequency", 1) or 1
        df = log.apply(df, "real", f"all four tones >= {mt}", (df[TONES] >= mt).all(axis=1))
    elif r.get("min_tone_frequency"):
        df = log.apply(df, "real", f"some tone >= {r['min_tone_frequency']}",
                       (df[TONES] >= r["min_tone_frequency"]).any(axis=1))
    if r.get("min_syllable_frequency") is not None:
        df = log.apply(df, "real", f"syllable frequency >= {r['min_syllable_frequency']}",
                       df.syllable_freq >= r["min_syllable_frequency"])
    if r.get("max_tone_cv") is not None:
        df = log.apply(df, "real", f"tone CV <= {r['max_tone_cv']}", df.tone_cv <= r["max_tone_cv"])
    df = apply_item_filters(df, cfg["both"], "real", log)
    df = apply_item_filters(df, r, "real", log)
    return df.reset_index(drop=True)


def nonce_pool(items: pd.DataFrame, cfg: dict, log: FilterLog) -> pd.DataFrame:
    n = cfg["nonce"]
    src = n.get("source", "lexicon")
    origin_ok = items.origin.isin({"lexicon": ["lexicon"], "extra": ["extra"], "both": ["lexicon", "extra"]}[src])
    df = log.apply(items, "nonce", f"source = {src}", origin_ok & ~items.attested)
    if n.get("require_zero_tones", True):
        df = log.apply(df, "nonce", "all four tone frequencies = 0", (df[TONES].fillna(0) == 0).all(axis=1))
    known = set(cfg["lexicon"]["known_words"] or [])
    if known:
        df = log.apply(df, "nonce", "not in lexicon.known_words", ~df.label.isin(known))
    # one row per syllable (lexicon row wins over an extra candidate)
    dup = df.duplicated(subset=["onset", "rime"], keep="first")
    df = log.apply(df, "nonce", "drop duplicate syllables", ~dup)
    if n.get("sources_any"):
        pat = _as_list(n["sources_any"])
        df = log.apply(df, "nonce", f"sources contains any of {pat}",
                       df.sources.fillna("").astype(str).apply(lambda s: any(p in s for p in pat)))
    for col, val in (n.get("column_equals") or {}).items():
        if col not in df:
            raise KeyError(f"nonce.column_equals: no column '{col}' in the nonce candidates")
        df = log.apply(df, "nonce", f"{col} equals {val}", df[col].astype(str).isin([str(v) for v in _as_list(val)]))
    for col, val in (n.get("column_contains") or {}).items():
        if col not in df:
            raise KeyError(f"nonce.column_contains: no column '{col}' in the nonce candidates")
        df = log.apply(df, "nonce", f"{col} contains {val}",
                       df[col].fillna("").astype(str).apply(lambda s: any(str(v) in s for v in _as_list(val))))
    sw = _as_list(n.get("exclude_swaps"))
    if "nasal" in sw:
        df = log.apply(df, "nonce", "n/ng swap is not a real word", df.swap_nasal.eq(""))
    if "retroflex" in sw:
        df = log.apply(df, "nonce", "dental/retroflex swap is not a real word", df.swap_retroflex.eq(""))
    if n.get("exclude_taiwan_variants"):
        df = log.apply(df, "nonce", "Taiwan accent variant is not a real word", df.taiwan_variant.eq(""))
    df = apply_item_filters(df, cfg["both"], "nonce", log)
    df = apply_item_filters(df, n, "nonce", log)
    return df.reset_index(drop=True)
