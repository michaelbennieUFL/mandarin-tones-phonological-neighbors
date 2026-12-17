"""Read the metrics file (and optional extra nonce candidates) into one table
of items with phonological features, neighbourhood statistics and
confusability flags."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import phonology as ph

TONES = ["freq_t1", "freq_t2", "freq_t3", "freq_t4"]

# metrics-file column -> internal column
LEXICON_COLUMNS = {
    "canonical_ipa": "ipa",
    "onset": "onset",
    "rime": "rime",
    "corpus_pinyin": "corpus_pinyin",
    "sources": "sources",
    "corpus_status": "status",
    "SyllableFrequency": "syllable_freq",
    "neighbor_count": "neighbor_count",
    "NeighborhoodDensity": "nd",
    "NeighborhoodDensity_z": "nd_z",
    "PhonotacticProbability": "phonotactic_probability",
    "PhonotacticProbability_z": "phonotactic_probability_z",
    "onset_token_frequency": "onset_token_frequency",
    "Tone1Frequency": "freq_t1",
    "Tone2Frequency": "freq_t2",
    "Tone3Frequency": "freq_t3",
    "Tone4Frequency": "freq_t4",
}
REQUIRED = ["canonical_ipa", "onset", "rime", "corpus_status",
            "Tone1Frequency", "Tone2Frequency", "Tone3Frequency", "Tone4Frequency"]


class DataError(ValueError):
    pass


def _read_tseng(cfg: dict, lex: pd.DataFrame) -> pd.DataFrame:
    """Overwrite tone / syllable frequencies from Tseng's .xls files (by pinyin)."""
    tx, sx = cfg["data"]["tone_frequency_xls"], cfg["data"]["syllable_frequency_xls"]
    if tx:
        tone = pd.read_excel(tx)
        if not {"Syllable_Tone", "Frequency"} <= set(tone.columns):
            raise DataError(f"{tx}: expected columns Syllable_Tone and Frequency")
        tf = dict(zip(tone.Syllable_Tone.astype(str), tone.Frequency))
        for i, col in enumerate(TONES, start=1):
            lex[col] = [tf.get(f"{p}{i}", 0) if p else v
                        for p, v in zip(lex.corpus_pinyin, lex[col])]
    if sx:
        syl = pd.read_excel(sx)
        if not {"Syllable", "Frequency"} <= set(syl.columns):
            raise DataError(f"{sx}: expected columns Syllable and Frequency")
        sf = dict(zip(syl.Syllable.astype(str), syl.Frequency))
        lex["syllable_freq"] = [sf.get(p, 0) if p else v
                                for p, v in zip(lex.corpus_pinyin, lex["syllable_freq"])]
    return lex


def load_lexicon(cfg: dict) -> pd.DataFrame:
    path = cfg["data"]["lexicon"]
    raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise DataError(f"{path}: missing columns {missing}")
    lex = raw.rename(columns=LEXICON_COLUMNS)
    keep = [c for c in LEXICON_COLUMNS.values() if c in lex.columns]
    extra_cols = [c for c in raw.columns if c not in LEXICON_COLUMNS]
    lex = pd.concat([lex[keep], raw[extra_cols]], axis=1)
    for c in ("corpus_pinyin", "sources"):
        if c not in lex:
            lex[c] = ""
    num = TONES + ["syllable_freq", "neighbor_count", "nd", "nd_z", "phonotactic_probability",
                   "phonotactic_probability_z", "onset_token_frequency"]
    for c in num:
        if c in lex:
            lex[c] = pd.to_numeric(lex[c].replace("", np.nan))
    if "syllable_freq" not in lex:
        lex["syllable_freq"] = lex[TONES].sum(axis=1)
    lex = _read_tseng(cfg, lex)
    lex["origin"] = "lexicon"
    lex["attested"] = lex["status"].eq("attested")
    return lex


def load_extra(cfg: dict) -> pd.DataFrame:
    """Extra nonce candidates: needs canonical_ipa, or onset + rime, in the
    lexicon's transcription.  Every other column is kept as a tag usable in
    nonce.column_equals / column_contains."""
    path = cfg["data"]["extra_nonces"]
    ex = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if not ({"onset", "rime"} <= set(ex.columns)):
        raise DataError(f"{path}: needs onset and rime columns (lexicon transcription)")
    ex = ex.copy()
    ex["onset"] = ex["onset"].replace("", ph.ZERO)
    ex["ipa"] = [" ".join(ph.segments(o, r)) for o, r in zip(ex.onset, ex.rime)]
    for c in TONES:
        ex[c] = 0
    ex["syllable_freq"] = 0
    ex["status"] = "extra_candidate"
    ex["attested"] = False
    ex["origin"] = "extra"
    ex["corpus_pinyin"] = ""
    ex["sources"] = ex.get("sources", "")
    return ex


def add_features(df: pd.DataFrame, cfg: dict, inventory: dict, attested_keys: set,
                 known_labels: set, nd_mean: float, nd_sd: float) -> pd.DataFrame:
    df = df.copy()
    feats = pd.DataFrame([ph.item_features(o, r) for o, r in zip(df.onset, df.rime)], index=df.index)
    df = pd.concat([df.drop(columns=[c for c in feats.columns if c in df.columns]), feats], axis=1)
    df["label"] = [ph.to_pinyin(o, r) for o, r in zip(df.onset, df.rime)]
    df["segs"] = [ph.segments(o, r) for o, r in zip(df.onset, df.rime)]

    recompute = bool(cfg["data"]["recompute_neighbors"])
    have = df["neighbor_count"].notna() & df["nd"].notna() & ~pd.Series(recompute, index=df.index)
    cnt, nd, ndz, nlist = [], [], [], []
    for i, seg in enumerate(df.segs):
        if have.iat[i]:
            cnt.append(df["neighbor_count"].iat[i]); nd.append(df["nd"].iat[i])
            z = df["nd_z"].iat[i]
            ndz.append(z if not pd.isna(z) else (nd[-1] - nd_mean) / nd_sd)
            nlist.append(df["neighbors"].iat[i] if "neighbors" in df else "")
            continue
        nb = ph.neighbors(seg, inventory)
        cnt.append(len(nb)); nd.append(sum(f for _, f in nb))
        ndz.append((nd[-1] - nd_mean) / nd_sd)
        nlist.append(";".join(sorted(ph.seg_to_pinyin(s) for s, _ in nb)))
    df["neighbor_count"] = cnt
    df["nd"] = nd
    df["nd_z"] = ndz
    df["neighbors"] = nlist

    t = df[TONES].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        df["tone_cv"] = t.std(axis=1, ddof=1) / t.mean(axis=1)
    df["min_tone"] = t.min(axis=1)

    nasal = cfg["lexicon"]["nasal_pairs"]
    sib = cfg["lexicon"]["sibilant_pairs"]
    sw_n, sw_r, tw = [], [], []
    basis = cfg["lexicon"].get("swap_basis", "ipa")
    attested_labels = {ph.to_pinyin(o, r) for o, r in attested_keys} | known_labels
    for o, r, lab0 in zip(df.onset, df.rime, df.label):
        hits = {"nasal": [], "retroflex": []}
        if basis == "pinyin":
            for kind, lab in ph.pinyin_swap_partners(lab0):
                if lab in attested_labels:
                    hits[kind].append(lab)
        else:
            for kind, o2, r2 in ph.swap_partners(o, r, nasal, sib):
                lab = ph.to_pinyin(o2, r2)
                if (o2, r2) in attested_keys or lab in known_labels:
                    hits[kind].append(lab)
        sw_n.append(";".join(hits["nasal"]))
        sw_r.append(";".join(hits["retroflex"]))
        tv = [f"{k}:{ph.to_pinyin(o2, r2)}" for k, o2, r2 in ph.taiwan_variants(o, r)
              if (o2, r2) in attested_keys or ph.to_pinyin(o2, r2) in known_labels]
        tw.append(";".join(tv))
    df["swap_nasal"] = sw_n
    df["swap_retroflex"] = sw_r
    df["taiwan_variant"] = tw
    return df


def build_items(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Return all candidate items plus info about the inventory."""
    lex = load_lexicon(cfg)
    att = lex[lex.attested & (lex.syllable_freq.fillna(0) > 0)]
    inventory = {ph.segments(o, r): float(f) for o, r, f in zip(att.onset, att.rime, att.syllable_freq)}
    attested_keys = set(zip(lex[lex.attested].onset, lex[lex.attested].rime))
    known = {str(w).strip() for w in cfg["lexicon"]["known_words"] or []}
    nd_vals = lex["nd"].dropna() if "nd" in lex else pd.Series(dtype=float)
    if len(nd_vals) > 1:
        nd_mean, nd_sd = float(nd_vals.mean()), float(nd_vals.std(ddof=1))
    else:  # compute ND for the whole lexicon first
        nd_mean, nd_sd = 0.0, 1.0
    frames = [lex]
    if cfg["data"]["extra_nonces"]:
        ex = load_extra(cfg)
        ex = ex[~ex.set_index(["onset", "rime"]).index.isin(list(attested_keys))]
        frames.append(ex)
    items = pd.concat(frames, ignore_index=True, sort=False)
    for c in ("neighbor_count", "nd", "nd_z"):
        if c not in items:
            items[c] = np.nan
    items = add_features(items, cfg, inventory, attested_keys, known, nd_mean, nd_sd)
    info = {"inventory_size": len(inventory), "nd_mean": nd_mean, "nd_sd": nd_sd,
            "lexicon_rows": len(lex), "known_words": sorted(known)}
    return items, info
