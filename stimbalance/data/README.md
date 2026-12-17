# Data

| file | what it is |
|---|---|
| `mandarin_jin_style_metrics_with_tone_frequencies.tsv` | the lexicon: every attested syllable plus nonce candidates (Sharma 2020, IPA_40), with Tseng spoken-corpus syllable and tone frequencies, neighbour counts and neighbourhood density |
| `attested_rime_candidates_extra_filters.tsv` | Jin, Wang & Lu (2023)-style accidental-gap candidates, original transcription |
| `jin_candidates_converted.tsv` | the same, converted to the lexicon's transcription by `scripts/convert_jin_candidates.py` (use as `data.extra_nonces`) |

The Tseng `.xls` frequency files are optional (`data.tone_frequency_xls`,
`data.syllable_frequency_xls`); the lexicon already carries the same counts.
Reading `.xls` needs `pip install xlrd`.

## Lexicon columns

Required: `canonical_ipa`, `onset`, `rime`, `corpus_status`, `Tone1Frequency` … `Tone4Frequency`.
Used when present: `corpus_pinyin`, `sources`, `SyllableFrequency`, `neighbor_count`,
`NeighborhoodDensity`, `NeighborhoodDensity_z`, `PhonotacticProbability(_z)`, `onset_token_frequency`.

Transcription: `onset` is one IPA symbol (`∅` for none); `rime` is space-separated
segments, e.g. `tʰ` + `j a u` = tiao, `∅` + `w ə ŋ` = weng.

## Extra nonce files

Need `onset` and `rime` in the same transcription. Every other column is kept and
can be filtered with `nonce.column_equals` / `nonce.column_contains`
(e.g. `dowls_labels: syllablegap`). Neighbour counts and ND z are computed against
the lexicon's attested syllables, with the lexicon's ND mean and SD.
