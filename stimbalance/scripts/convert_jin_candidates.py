"""Convert attested_rime_candidates_extra_filters.tsv (Jin, Wang & Lu 2023
style accidental-gap candidates) to the transcription of the metrics file, so
it can be used as data.extra_nonces.

usage: python scripts/convert_jin_candidates.py IN.tsv OUT.tsv
"""
import sys

import pandas as pd

ONSET = {"ʐ": "ɻ"}
RIME = {
    "a": "a", "ai": "a i", "ei": "e i", "i": "i", "in": "i n", "ja": "j a", "je": "j e",
    "jen": "j e n", "jou": "j o u", "jɑu": "j a u", "jɑŋ": "j a ŋ", "jəŋ": "j ə ŋ",
    "ou": "o u", "uŋ": "u ŋ", "wa": "w a", "wai": "w a i", "wei": "w e i", "wɑŋ": "w a ŋ",
    "wəŋ": "w ə ŋ", "y": "y", "yn": "y n", "ɑu": "a u", "ə": "ɤ", "ən": "ə n",
    "ɥe": "ɥ e", "ɥen": "ɥ e n", "wan": "w a n", "wən": "w ə n", "ɑŋ": "a ŋ", "an": "a n",
    "əŋ": "ə ŋ", "u": "u", "wo": "w o", "o": "o",
}


def main(src: str, dst: str) -> None:
    d = pd.read_csv(src, sep="\t", dtype=str, keep_default_na=False)
    unknown = sorted(set(d.rime) - set(RIME))
    if unknown:
        sys.exit(f"no mapping for rimes {unknown}: add them to RIME")
    out = d.rename(columns={"onset": "jin_onset", "rime": "jin_rime", "ipa": "jin_ipa"})
    out.insert(0, "onset", d.onset.map(lambda o: ONSET.get(o, o)).replace("", "∅"))
    out.insert(1, "rime", d.rime.map(RIME))
    out.insert(2, "label", d.extended_pinyin)
    out.to_csv(dst, sep="\t", index=False)
    print(f"wrote {len(out)} candidates to {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
