"""Mandarin segment classes, pinyin spelling, neighbours and confusability checks.

All functions work on the transcription used by the metrics file: an onset
symbol (``∅`` for a zero onset) plus a rime written as space-separated
segments, e.g. onset ``tʰ`` + rime ``j a u`` (= tiao).
"""
from __future__ import annotations

from typing import Iterable

GLIDES = {"j", "w", "ɥ"}
CODAS = {"n", "ŋ"}
APICAL = "ɹ̩"
ZERO = "∅"

# Initials -------------------------------------------------------------------
INITIAL_CLASS = {
    "p": "unaspirated_stop", "t": "unaspirated_stop", "k": "unaspirated_stop",
    "pʰ": "aspirated_stop", "tʰ": "aspirated_stop", "kʰ": "aspirated_stop",
    "f": "fricative", "s": "fricative", "ʂ": "fricative", "ɕ": "fricative", "x": "fricative",
    "ts": "unaspirated_affricate", "tʂ": "unaspirated_affricate", "tɕ": "unaspirated_affricate",
    "tsʰ": "aspirated_affricate", "tʂʰ": "aspirated_affricate", "tɕʰ": "aspirated_affricate",
    "m": "nasal", "n": "nasal",
    "l": "liquid", "ɻ": "liquid",
    ZERO: "zero",
}
INITIAL_PLACE = {
    "p": "labial", "pʰ": "labial", "m": "labial", "f": "labial",
    "t": "alveolar", "tʰ": "alveolar", "n": "alveolar", "l": "alveolar",
    "ts": "dental", "tsʰ": "dental", "s": "dental",
    "tʂ": "retroflex", "tʂʰ": "retroflex", "ʂ": "retroflex", "ɻ": "retroflex",
    "tɕ": "palatal", "tɕʰ": "palatal", "ɕ": "palatal",
    "k": "velar", "kʰ": "velar", "x": "velar",
    ZERO: "none",
}
# Sonorant and zero initials count as voiced; all obstruent initials of
# Mandarin are voiceless.
VOICED_INITIALS = {"m", "n", "l", "ɻ", ZERO}

ONSET_PINYIN = {
    "p": "b", "pʰ": "p", "m": "m", "f": "f", "t": "d", "tʰ": "t", "n": "n", "l": "l",
    "k": "g", "kʰ": "k", "x": "h", "tɕ": "j", "tɕʰ": "q", "ɕ": "x",
    "tʂ": "zh", "tʂʰ": "ch", "ʂ": "sh", "ɻ": "r", "ts": "z", "tsʰ": "c", "s": "s", ZERO: "",
}

# Rime spellings after a consonant
RIME_PINYIN = {
    "a": "a", "a i": "ai", "a n": "an", "a u": "ao", "a ŋ": "ang", "e i": "ei", "e": "ê",
    "i": "i", "i n": "in", "j a": "ia", "j a u": "iao", "j a ŋ": "iang", "j e": "ie",
    "j e n": "ian", "j o u": "iu", "j ə ŋ": "ing", "j o": "io", "o": "o", "o u": "ou",
    "u": "u", "u ŋ": "ong", "w a": "ua", "w a i": "uai", "w a n": "uan", "w a ŋ": "uang",
    "w e i": "ui", "w o": "uo", "w ə n": "un", "w ə ŋ": "ueng", "y": "ü", "y n": "ün",
    "ə n": "en", "ə ŋ": "eng", "ɚ": "er", "ɤ": "e", "ɥ a": "üa", "ɥ a ŋ": "üang",
    "ɥ e": "üe", "ɥ e n": "üan", "ɥ u ŋ": "iong", APICAL: "i",
}
# Rime spellings with a zero onset
ZERO_RIME_PINYIN = {
    "i": "yi", "i n": "yin", "j a": "ya", "j a u": "yao", "j a ŋ": "yang", "j e": "ye",
    "j e n": "yan", "j o u": "you", "j ə ŋ": "ying", "j o": "yo", "u": "wu", "w a": "wa",
    "w a i": "wai", "w a n": "wan", "w a ŋ": "wang", "w e i": "wei", "w o": "wo",
    "w ə n": "wen", "w ə ŋ": "weng", "y": "yu", "y n": "yun", "ɥ a": "yua",
    "ɥ a ŋ": "yuang", "ɥ e": "yue", "ɥ e n": "yuan", "ɥ u ŋ": "yong",
}

# n/ng pairs that differ only in the nasal coda (pinyin an/ang, en/eng,
# in/ing, ian/iang, uan/uang, un/ueng-ong is NOT included: ong is a different
# vowel).  Each pair is symmetric.
DEFAULT_NASAL_PAIRS = [
    ("a n", "a ŋ"), ("ə n", "ə ŋ"), ("i n", "j ə ŋ"), ("j e n", "j a ŋ"),
    ("w a n", "w a ŋ"), ("w ə n", "w ə ŋ"),
]
# dental <-> retroflex sibilant initials (Taiwan Mandarin deretroflexion)
DEFAULT_SIBILANT_PAIRS = [("ts", "tʂ"), ("tsʰ", "tʂʰ"), ("s", "ʂ")]


def segments(onset: str, rime: str) -> tuple[str, ...]:
    segs = tuple(rime.split())
    return segs if onset == ZERO else (onset,) + segs


def seg_to_pinyin(seg: tuple[str, ...]) -> str:
    """Pinyin for a segment tuple such as ('tʰ', 'j', 'a', 'u')."""
    if len(seg) > 1 and seg[0] in INITIAL_CLASS and seg[0] != ZERO:
        return to_pinyin(seg[0], " ".join(seg[1:]))
    return to_pinyin(ZERO, " ".join(seg))


def split_rime(rime: str) -> tuple[str | None, tuple[str, ...], str | None]:
    """Return (medial glide, nucleus segments, nasal coda)."""
    segs = rime.split()
    medial = segs[0] if segs[0] in GLIDES and len(segs) > 1 else None
    rest = segs[1:] if medial else segs
    coda = rest[-1] if len(rest) > 1 and rest[-1] in CODAS else None
    nucleus = tuple(rest[:-1] if coda else rest)
    return medial, nucleus, coda


def final_type(rime: str) -> str:
    """V, VV, VN, GV, GVV or GVN (G = medial glide, VV = diphthong)."""
    medial, nucleus, coda = split_rime(rime)
    core = "VN" if coda else ("VV" if len(nucleus) > 1 else "V")
    return ("G" if medial else "") + core


def is_monophthong(rime: str) -> bool:
    return final_type(rime) == "V"


def to_pinyin(onset: str, rime: str) -> str:
    """Toneless pinyin; falls back to [IPA] for combinations with no spelling."""
    if onset == ZERO:
        sp = ZERO_RIME_PINYIN.get(rime, RIME_PINYIN.get(rime))
        return sp if sp else f"[{rime.replace(' ', '')}]"
    o = ONSET_PINYIN.get(onset)
    r = RIME_PINYIN.get(rime)
    if o is None or r is None:
        return f"[{onset}{rime.replace(' ', '')}]"
    if onset in ("tɕ", "tɕʰ", "ɕ"):
        r = r.replace("ü", "u")
    return o + r


def item_features(onset: str, rime: str) -> dict:
    medial, nucleus, coda = split_rime(rime)
    return {
        "initial": onset,
        "initial_pinyin": ONSET_PINYIN.get(onset, onset),
        "initial_class": INITIAL_CLASS.get(onset, "unknown"),
        "place": INITIAL_PLACE.get(onset, "unknown"),
        "voicing": "voiced" if onset in VOICED_INITIALS else "voiceless",
        "rime": rime,
        "rime_pinyin": RIME_PINYIN.get(rime, rime.replace(" ", "")),
        "final_type": final_type(rime),
        "medial": medial or "none",
        "coda": coda or ("offglide" if len(nucleus) > 1 else "none"),
        "monophthong": final_type(rime) == "V",
        "apical": rime == APICAL,
    }


# Neighbours -----------------------------------------------------------------
def is_neighbor(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """One segment substituted, added or deleted."""
    if a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if abs(len(a) - len(b)) == 1:
        long_, short = (a, b) if len(a) > len(b) else (b, a)
        return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))
    return False


def neighbors(seg: tuple[str, ...], inventory: dict[tuple[str, ...], float]) -> list[tuple[tuple[str, ...], float]]:
    return [(s, f) for s, f in inventory.items() if is_neighbor(seg, s)]


# Confusability with real words -------------------------------------------------
def _pair_map(pairs: Iterable[Iterable[str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for a, b in pairs:
        out.setdefault(a, []).append(b)
        out.setdefault(b, []).append(a)
    return out


def swap_partners(onset: str, rime: str, nasal_pairs=None, sibilant_pairs=None) -> list[tuple[str, str, str]]:
    """(kind, onset, rime) of every n/ng or dental/retroflex variant."""
    nas = _pair_map(nasal_pairs if nasal_pairs is not None else DEFAULT_NASAL_PAIRS)
    sib = _pair_map(sibilant_pairs if sibilant_pairs is not None else DEFAULT_SIBILANT_PAIRS)
    out = [("nasal", onset, r2) for r2 in nas.get(rime, [])]
    out += [("retroflex", o2, rime) for o2 in sib.get(onset, [])]
    return out


def taiwan_variants(onset: str, rime: str) -> list[tuple[str, str, str]]:
    """Variants produced by common Taiwan Mandarin accent features.

    f -> h(u) (fei -> hui, fa -> hua); ü -> i (yu -> yi, lü -> li);
    uo -> o after a consonant (guo -> go).
    """
    segs = rime.split()
    out = []
    if onset == "f":
        alt = segs if segs[0] in ("w", "u") else ["w"] + segs
        out.append(("f>hu", "x", " ".join(alt)))
    if segs[0] in ("y", "ɥ"):
        alt = (["i"] if segs[0] == "y" else ["j"]) + segs[1:]
        out.append(("ü>i", onset, " ".join(alt)))
    if segs[:2] == ["w", "o"] and onset != ZERO:
        out.append(("uo>o", onset, " ".join(["o"] + segs[2:])))
    return out


def pinyin_swap_partners(label: str) -> list[tuple[str, str]]:
    """Spelling-level variants: add/drop the final g of -n/-ng, and swap
    z/c/s with zh/ch/sh.  (juang -> juan counts here, unlike the IPA version,
    because the spellings differ only in the g.)"""
    out = []
    if label.endswith("ng"):
        out.append(("nasal", label[:-1]))
    elif label.endswith("n"):
        out.append(("nasal", label + "g"))
    for a, b in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if label.startswith(a):
            out.append(("retroflex", b + label[2:]))
            break
    else:
        for b, a in (("z", "zh"), ("c", "ch"), ("s", "sh")):
            if label.startswith(b):
                out.append(("retroflex", a + label[1:]))
                break
    return out
