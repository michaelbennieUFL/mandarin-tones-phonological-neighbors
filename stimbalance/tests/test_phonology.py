import pandas as pd

from stimbalance import phonology as ph

from .conftest import LEXICON, needs_data


def test_final_types():
    assert ph.final_type("a") == "V"
    assert ph.final_type("ɹ̩") == "V"
    assert ph.final_type("a i") == "VV"
    assert ph.final_type("i n") == "VN"
    assert ph.final_type("j a u") == "GVV"
    assert ph.final_type("w a ŋ") == "GVN"
    assert ph.final_type("ɥ e") == "GV"


def test_pinyin_spelling():
    assert ph.to_pinyin("tʰ", "j a u") == "tiao"
    assert ph.to_pinyin("tɕ", "y") == "ju"
    assert ph.to_pinyin("l", "y") == "lü"
    assert ph.to_pinyin("t", "y") == "dü"
    assert ph.to_pinyin("∅", "j o u") == "you"
    assert ph.to_pinyin("∅", "u") == "wu"
    assert ph.to_pinyin("f", "e i") == "fei"
    assert ph.to_pinyin("ts", "ɹ̩") == "zi"


def test_voicing_and_classes():
    f = ph.item_features("m", "a")
    assert f["voicing"] == "voiced" and f["initial_class"] == "nasal" and f["monophthong"]
    f = ph.item_features("kʰ", "w a n")
    assert f["voicing"] == "voiceless" and f["initial_class"] == "aspirated_stop" and f["place"] == "velar"


def test_neighbors_one_edit():
    inv = {("p", "a"): 10, ("p", "a", "n"): 5, ("m", "a"): 2, ("a",): 1, ("t", "u"): 3}
    got = {s for s, _ in ph.neighbors(("p", "a"), inv)}
    assert got == {("p", "a", "n"), ("m", "a"), ("a",)}


def test_swaps():
    kinds = {(k, o, r) for k, o, r in ph.swap_partners("p", "j a ŋ")}
    assert ("nasal", "p", "j e n") in kinds          # biang ~ bian
    kinds = {(k, o, r) for k, o, r in ph.swap_partners("ts", "w a i")}
    assert ("retroflex", "tʂ", "w a i") in kinds     # zuai ~ zhuai
    assert ("nasal", "juan") in ph.pinyin_swap_partners("juang")
    # IPA basis: juang [tɕwaŋ] only pairs with [tɕwan], not with juan [tɕɥen]
    assert [(o, r) for k, o, r in ph.swap_partners("tɕ", "w a ŋ") if k == "nasal"] == [("tɕ", "w a n")]


def test_taiwan_variants():
    v = {(k, o, r) for k, o, r in ph.taiwan_variants("f", "e i")}
    assert ("f>hu", "x", "w e i") in v                # fei -> hui
    v = {(k, o, r) for k, o, r in ph.taiwan_variants("n", "y")}
    assert ("ü>i", "n", "i") in v                     # nü -> ni
    v = {(k, o, r) for k, o, r in ph.taiwan_variants("k", "w o")}
    assert ("uo>o", "k", "o") in v                    # guo -> go


@needs_data
def test_pinyin_matches_corpus_except_u_umlaut():
    m = pd.read_csv(LEXICON, sep="\t", dtype=str, keep_default_na=False)
    a = m[m.corpus_status == "attested"]
    bad = [(p, ph.to_pinyin(o, r)) for p, o, r in zip(a.corpus_pinyin, a.onset, a.rime)
           if p != ph.to_pinyin(o, r)]
    assert set(bad) <= {("lue", "lüe"), ("lyu", "lü"), ("nue", "nüe"), ("nyu", "nü")}


@needs_data
def test_neighbor_counts_match_metrics_file():
    m = pd.read_csv(LEXICON, sep="\t")
    att = m[(m.corpus_status == "attested") & (m.SyllableFrequency > 0)]
    inv = {ph.segments(o, r): f for o, r, f in zip(att.onset, att.rime, att.SyllableFrequency)}
    for row in m.itertuples():
        nb = ph.neighbors(ph.segments(row.onset, row.rime), inv)
        assert len(nb) == row.neighbor_count, row.canonical_ipa
        assert sum(f for _, f in nb) == row.NeighborhoodDensity, row.canonical_ipa
