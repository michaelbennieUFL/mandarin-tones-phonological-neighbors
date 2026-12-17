# Taiwanese Mandarin phonological lexicon

Search single-character MOE dictionary entries by pronunciation and Chinese Wordnet sense, generate four-tone sets, and index MOE dictionary-entry recordings. The project runs offline once its Python packages and datasets are available.

## Setup

Install [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer, then run `uv sync`. From the repository root, place these trusted source files at the paths in `config/default.yaml` (or edit that file):

- `data/dictionaries/dict_concised_2014_20260929.xlsx`: MOE text database.
- `data/dictionaries/cwn-graph-v.2022.04.22.pyobj`: Chinese Wordnet graph image.
- For audio only, `data/dictionaries/dict_concised_www_2014_20260929.xlsx` and the extracted `dict_concised_www_2014_20260929/www_wav/` directory.

The www archive has five numbered parts; concatenate them in numeric order into a ZIP and extract it. Download the datasets from their official distributors and check their terms. The root MOE/CwnGraph source datasets, their derived data, and generated outputs are excluded from Git. The three curated TSV inputs under `stimbalance/data/` are an intentional exception and are tracked for that package; review their original sources' terms before redistribution. The Cwn image is a Python pickle: **only load an image from a trusted source**. The loader reads its graph directly to avoid the CwnGraph package's automatic online manifest retrieval.

```sh
uv run twlex datasets setup
uv run twlex search --initial-preset voiceless_fricatives --final-preset nasal_coda --tones 1,2,3,4
uv run twlex minimal-sets --initials q,j,x --pos verb --require-four-tones
uv run twlex audio manifest --input output/minimal_sets/results.json
uv run twlex audio extract --input output/minimal_sets/results.json
uv run twlex tui
```

Configuration controls paths, presets, filters, output formats, and POS granularity. Empty filter lists are unrestricted; selections within a dimension are combined with OR, and dimensions with AND. Search and set results are written to `output/` in CSV, JSON and Excel by default. Use `--help` on commands for options. Run `uv run pytest` for tests.

## F0 tone contour optimization

The quadratic F0 optimization tools are included in this project and installed with its dependencies. Run the global-search optimizer from the repository root with `uv run tone-f0-global` (or `uv run tone-f0`, which also defaults to global search). This runs SciPy differential evolution over the discrete coefficient grid, followed by feasible discrete polishing. Run `uv run tone-f0 --method both` to compare global search and projected Adam, or `uv run tone-f0-adam` for Adam alone. Pass `--config tone_f0_optimizer/config_naturalness.yaml` to select a preset. Outputs are written to the directory configured by that YAML file, under `tone_f0_optimizer/` by default. Global search is a stochastic heuristic and does not prove a mathematical global optimum; increase `solvers.global.max_iterations` and `restarts` in the config for a broader search.

MOE readings and Cwn senses are linked by character, not verified sense-by-reading. Review every such association and independent-word status before using results. Unsupported or unusual Zhuyin is flagged. The phonological representation is a practical analysis, not a substitute for phonetic validation. The `www` recordings are dictionary-entry narration; exact entry ID and headword matches do not establish that the recorded pronunciation matches a particular sense. Audio manifests retain these review flags, and copies leave originals untouched.

MOE materials and Chinese Wordnet data have their own licensing and redistribution conditions; consult the original distributors. CwnGraph software is GPL-3.0. Do not publish third-party datasets or recordings without checking their terms.

## Balanced stimulus lists (`stimbalance`)

The separate `stimbalance/` package builds balanced lists of `n` attested and `n` nonce Mandarin syllables for tone experiments. Its YAML-driven workflow filters real and nonce pools, applies set-level and real–nonce matching constraints, and ranks sets by differences in phonological-neighbour metrics. It uses the curated syllable metrics and optional extra nonce candidates in `stimbalance/data/`; it is a companion analysis, not a command or dependency installed by the root project's `uv sync`, and it does not automatically consume `twlex` exports.

Install and run it independently (Python 3.9 or newer):

```sh
cd stimbalance
python -m pip install -e '.[test]'
stimbalance check configs/example.yaml
stimbalance run configs/example.yaml
# Optional: write filtered candidate pools without searching for sets
stimbalance pools configs/example.yaml
```

The shipped configs demonstrate different filtering, matching, and search strategies. `check` reports pool sizes and estimated search size, `pools` writes the filtered pools, and `run` searches and writes ranked sets, item details, pool tables, a filter log, and a summary. Output files go under the configured `output.dir` (default `out/example`); input paths in YAML are resolved relative to the YAML file, while output paths are relative to the current working directory. Detailed setup, config options, data columns, output descriptions, tests, and caveats are in [`stimbalance/README.md`](stimbalance/README.md) and [`stimbalance/data/README.md`](stimbalance/data/README.md). The bundled TSVs are committed inputs, but their third-party provenance does not by itself establish permission to redistribute them.

## Phonological filters and presets

`search` accepts comma-separated values in `--initials`, `--finals`, `--initial-preset`, `--final-preset`, and `--tones`. Configure the same selections under `filters` in `config/default.yaml`. CLI values replace their corresponding configuration lists. Different lists in the same dimension are combined with OR; initial, final, tone, and POS dimensions combine with AND. Empty lists impose no restriction. Presets can be edited or added in the YAML file.

**Initial values:** `b, p, m, f, d, t, n, l, g, k, h, j, q, x, zh, ch, sh, r, z, c, s`, and the empty string `''` for zero initial. Set zero initial through YAML (`initials: ['']`) or the `zero_initial` preset. Pinyin `y` and `w` are represented as zero initial with a medial or vowel.

| Initial preset | Values |
| --- | --- |
| `sonorants` | m, n, l |
| `voiceless_fricatives` | f, s, sh, x, h |
| `affricates` | z, c, zh, ch, j, q |
| `stops` | b, p, d, t, g, k |
| `aspirated_stops` / `unaspirated_stops` | p, t, k / b, d, g |
| `aspirated_affricates` / `unaspirated_affricates` | c, ch, q / z, zh, j |
| `bilabial_initials` / `labiodental_initials` | b, p, m / f |
| `velar_initials` | g, k, h |
| `nasal_initials` | m, n |
| `retroflex_initials` | zh, ch, sh, r |
| `alveolar_initials` | z, c, s |
| `alveolopalatal_initials` | j, q, x |
| `zero_initial` | empty initial |

**Final values:** `--finals` matches the normalized `phonological_final`, not the spelling in Pinyin. Values observed in the supplied dataset are `a, ai, an, ang, ao, apical, e, ei, en, eng, er, i, ia, iai, ian, iang, iao, ien, ieng, io, iou, iê, o, ou, u, ua, uai, uan, uang, uei, uen, ueng, uo, ü, üan, üen, üeng, üê`. For example, conventional Pinyin `iu` is represented as `iou`, and `un` can appear as `uen` or `üen`. The list reflects the current parser and source data; review unusual values and analyses.

| Final preset | Current criterion |
| --- | --- |
| `nasal_coda` | coda n or ng |
| `alveolar_nasal_coda` / `velar_nasal_coda` | coda n / ng |
| `non_nasal` | empty coda |
| `monophthong` | nucleus a, o, e, i, u, ü |
| `diphthong` | nucleus ai, ei, ao, ou |
| `high_vowels` | nucleus i, u, ü |
| `apical` / `rhotic` | nucleus apical / er |
| `i_medial` / `u_medial` / `ü_medial` | medial i / u / ü |
| `no_medial` | empty medial |
| `open_a_nucleus` | nucleus a |
| `e_nucleus` | nucleus e or ê |

These presets match parser fields literally. A standalone `i`, `u`, or `ü` is a nucleus with no medial, so it matches `no_medial`, not its corresponding medial preset. Multiple fields in a custom final preset are combined with AND; values within a field are combined with OR. Category boundaries are analysis choices, not verified phonetic classifications.

**Tones:** `1` (unmarked Zhuyin), `2` (ˊ), `3` (ˇ), `4` (ˋ), and `5` (neutral tone, ˙). The default is `[1, 2, 3, 4]`; use `--tones 1,2,3,4,5` or edit `filters.tones` to include neutral tone. Four-tone sets use tones 1–4 only.

```sh
uv run twlex search --initial-preset aspirated_stops --final-preset nasal_coda --tones 2,3
uv run twlex search --initials q,x --finals i,ian,ü --tones 1,4
uv run twlex search --initial-preset zero_initial --final-preset i_medial
```

## Interactive prompts and output

Run `uv run twlex tui` to use the interactive workflow. It asks for custom initials and finals, initial and final presets, tones, and POS; enter comma-separated values or leave a field empty for no restriction. The tone prompt defaults to 1–4. It then reports the number of matching pronunciation/sense records and complete four-tone sets.

- **Export results** writes the candidates and complete sets in the configured formats, plus a simplified TSV. Answering no leaves the previous exports in place.
- **Check audio availability** checks the `www` index and files for the selected candidates and reports the number found. It does not copy recordings. If requested, it writes an audio manifest.
- For recording copies, use `twlex audio extract`; `twlex audio manifest` only creates the index. Both keep original recordings intact.

`output/minimal_sets/simplified.tsv` has one row per initial, normalized final, and POS tuple. Columns `t1`, `t2`, `t3`, and `t4` list distinct matching characters separated by commas; an empty cell means that tone has no candidates. Detailed exports preserve individual senses, readings, and review flags. The TSV is a summary and is not an input to the audio commands.

Each export replaces its own previous CSV, JSON, and Excel files, including formats since disabled in the configuration; the simplified TSV is replaced on each set export. Audio manifest and extraction runs also remove recordings copied by the previous recorded audio extraction. Other files in the output directory are left alone. Save results elsewhere before rerunning if you need to retain them.

Initial and final filters also accept Zhuyin, in YAML, CLI options, and TUI prompts. For example, `initials: [ㄑ, x]` and `finals: [ㄧㄢ, ü]` are normalized to `q, x` and `ian, ü` before filtering. Initial preset lists can likewise contain Zhuyin initials. Final inputs must be unmarked finals without an initial or tone mark; `apical` represents the implicit apical final after ㄓ, ㄔ, ㄕ, ㄖ, ㄗ, ㄘ, or ㄙ. Final preset criteria use the normalized component fields documented above. Tone-set exports include `initial_zhuyin` and `final_zhuyin` alongside normalized fields; an empty initial or apical final is shown as an empty Zhuyin field.

To generate complete four-tone sets for every exact fine-grained CwnGraph POS tag, while applying the YAML initial, final, and tone filters, run:

```sh
uv run python scripts/fine_pos_sets.py
```

The script ignores the YAML POS selection and writes `output/minimal_sets/fine_pos_simplified.tsv`, sorted by broad POS, exact fine POS, initial, and final. Use `--config PATH` or `--output PATH` to override the defaults. Compound POS tags remain exact, distinct values; the broad POS follows the first character of the tag. All four tones must be enabled and present for a set to appear. Character-to-sense and independent-word status still require review.

The same script also writes `fine_pos_simplified_strict.tsv` (or a `_strict.tsv` sibling of a custom output). It matches each MOE reading to the CwnGraph lemma's Zhuyin and excludes a character-reading if the matching CwnGraph senses span more than one broad POS. The check considers all CwnGraph senses before applying search filters, and complete sets are recomputed after exclusions. Readings with no matching parseable CwnGraph reading are excluded. Broad POS uses the project's existing first-letter mapping, and source dictionary matches and independent-word status still require review; this is not proof that a reading has only one real-world POS.

## First utterance lengths in word recordings

Run `uv run python scripts/word_audio_lengths.py` to scan every WAV under `data/dictionaries/word_wav/word_wav` and write `output/audio/word_audio_lengths.tsv`. The index and dictionary workbooks supply character and Zhuyin (including tone marks; an unmarked syllable is tone 1). Files with multiple possible readings list them separated by ` | ` and flag ambiguous metadata; a spreadsheet association alone does not verify the recorded reading.

The script estimates the duration of the first audible utterance within the first five seconds, excluding initial silence. Its onset requires three consecutive 10 ms windows above 30% of the 95th-percentile RMS (or the absolute floor), which reduces sensitivity to isolated clicks. It uses 10 ms RMS windows and treats 150 ms below the larger of 2.5% of the peak RMS and an absolute floor as a boundary. This is an acoustic heuristic, not a phonetic segmentation or a measure of the consonant release burst. Quiet speech, noise, and pauses within speech can change the result; inspect waveforms and the `audio_status` and `metadata_status` columns before using the measurements. `no_following_silence` means an end boundary was not confirmed within the first five seconds. Results sort by Zhuyin string, then numeric length. Use `--help` for paths and threshold options.
