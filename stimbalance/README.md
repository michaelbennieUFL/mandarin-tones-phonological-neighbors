# stimbalance

Builds balanced lists of **n real and n nonce Mandarin syllables** for tone
experiments. Every requirement lives in a YAML file: who counts as a real word
or a nonce, item filters (all voiceless initials, no liquids, no *ong*…),
set-level rules (at least one monophthong, an initial used at most twice…),
how the two groups must match (same initials and finals, or real–nonce pairs),
and what to balance (neighbour count, neighbourhood density).

```
pip install -e .            # Python ≥ 3.9; pandas, numpy, pyyaml
stimbalance run configs/example.yaml
stimbalance run configs/example.yaml --n 6 --out out/n6
```

Outputs land in `output.dir`:

| file | contents |
|---|---|
| `sets.tsv` | one row per set, best first: real1…n, nonce1…n (alphabetical), pairs (paired mode), initials, finals, mean of each balance metric per group and the difference, mean tone CV of the reals, lowest real tone count, score |
| `set_items.tsv` | one row per item of the top `output.item_sets` sets, with every feature, neighbour statistics, raw and relative tone frequencies |
| `real_pool.tsv`, `nonce_pool.tsv` | every item that survived the filters, with flags (`swap_nasal`, `swap_retroflex`, `taiwan_variant`) |
| `filter_log.tsv` | each filter step: items before, after, and which were removed |
| `summary.md` | pool sizes, search method, whether the search was complete, the best set |
| `config_used.yaml` | the full config after defaults were filled in |

Other commands: `stimbalance check CONFIG` (pool sizes and search size, no
search) and `stimbalance pools CONFIG` (write pools and filter log only).

## How a run works

1. **Load** the lexicon (`data.lexicon`) and, optionally, extra nonce
   candidates (`data.extra_nonces`). Every item gets features: initial,
   initial class, place, voicing, rime, final type, medial, coda, monophthong,
   apical, toneless pinyin, neighbour count, neighbourhood density (ND), ND z,
   the four tone counts and their coefficient of variation (CV).
2. **Real pool**: attested, every tone count ≥ `real.min_tone_frequency`, then
   the filters in `both` and `real`.
3. **Nonce pool**: not attested, all tone counts 0, not in
   `lexicon.known_words`, then the confusability screens and the filters in
   `both` and `nonce`.
4. **Search** for sets of n reals + n nonces that meet every `set` rule and
   every `balance.max_diff`, ranked by `objective.sort_by`.
5. **Write** the tables.

## The YAML file

`configs/example.yaml` lists every key with a comment. In short:

### `real`, `nonce`, `both`: item filters

| key | example | meaning |
|---|---|---|
| `voicing` | `voiceless` | `voiceless`, `voiced` or `any`. m, n, l, r and zero onsets count as voiced |
| `include_initials` / `exclude_initials` | `[b, d, g]` | IPA (`p`, `tʰ`) or pinyin (`b`, `t`) |
| `include_initial_classes` / `exclude_initial_classes` | `[liquid]` | `unaspirated_stop`, `aspirated_stop`, `unaspirated_affricate`, `aspirated_affricate`, `fricative`, `nasal`, `liquid`, `zero` |
| `include_places` / `exclude_places` | `[palatal]` | `labial`, `alveolar`, `dental`, `retroflex`, `palatal`, `velar`, `none` |
| `include_rimes` / `exclude_rimes` | `[ong]` | IPA (`u ŋ`) or pinyin (`ong`) |
| `include_final_types` / `exclude_final_types` | `[V, GV]` | V, VV, VN, GV, GVV, GVN (G = medial glide, VV = diphthong) |
| `exclude_apical` | `true` | drops zi ci si zhi chi shi ri |
| `include_labels` / `exclude_labels` | `[ong]` | toneless pinyin of specific items |
| `min_/max_neighbor_count`, `min_/max_nd_z` | `-1.5` | ranges |

Real-only keys: `require_all_tones`, `min_tone_frequency`,
`min_syllable_frequency`, `max_tone_cv`.

Nonce-only keys:

| key | meaning |
|---|---|
| `source` | `lexicon`, `extra` or `both` |
| `sources_any: [IPA_40]` | keep nonces whose `sources` column contains any of these |
| `column_equals: {dowls_labels: syllablegap}` | exact match on any column of the nonce file |
| `column_contains: {...}` | substring match |
| `exclude_swaps: [nasal, retroflex]` | drop a nonce if swapping its coda n↔ng, or z/c/s↔zh/ch/sh, gives a real word (or a `known_words` entry) |
| `exclude_taiwan_variants: true` | drop a nonce if a Taiwan Mandarin accent feature (f→hu, ü→i, uo→o) turns it into a real word |

`lexicon.swap_basis` chooses how swaps are found. With `ipa` (the default), the
swap keeps every other segment, so *juang* [tɕwaŋ] is not flagged by *juan*
[tɕɥɛn]. With `pinyin`, the spelling just gains or loses a g, so *juang* is
flagged. The earlier stimulus tables used `pinyin`.

### `set`: what a whole set must satisfy

```yaml
set:
  n: 4
  matching: {mode: multiset, initial: segment, final: segment}
  max_repeats: {initial: 2}          # within each group; any feature
  counts:
    - {feature: monophthong, value: true, min: 1, group: each}
    - {feature: voicing, value: voiced, max: 0, group: total}
```

The matching modes:

- `none`: no matching.
- `multiset`: both groups use the same initials and the same finals, but
  can combine them differently (reals *bi ke* ↔ nonces *ki be*).
- `paired`: every real has a nonce partner with the same initial key and
  final key. `sets.tsv` then lists the pairs.

`initial` sets what counts as "the same" initial: `segment` (identical), `class`,
`place`, `voicing` or `none`. `final` does the same for finals: `segment`,
`type`, `medial` or `none`. For example, `{mode: paired, initial: class, final: type}`
pairs *tiao* with *piu* (aspirated stop + GVV).

The features available to `counts` and `max_repeats` are: `initial`,
`initial_class`, `place`, `voicing`, `rime`, `final_type`, `medial`, `coda`,
`monophthong`, `apical`. The `group` field is one of:

- `real` or `nonce`: count within that group only.
- `each`: the rule applies to both groups separately.
- `total`: count across all 2n items together.

### `balance` and `objective`

```yaml
balance:
  - {metric: neighbor_count, weight: 1.0, max_diff: 2}
  - {metric: nd_z, weight: 1.0, max_diff: 0.5}
objective:
  real_tone_cv_weight: 0.5
  sort_by: [neighbor_count_diff, nd_z_diff, real_tone_cv]
```

- **What gets balanced:** for each metric, the search minimises |mean(real) − mean(nonce)|. Available metrics are `neighbor_count`, `nd`, `nd_z`, `phonotactic_probability(_z)` and `onset_token_frequency`.
- **`max_diff`:** a hard limit. Any set above it is rejected.
- **Ranking:** `sort_by` ranks lexicographically. Its names are `<metric>_diff`, `real_tone_cv`, `real_min_tone` and `score`; prefix a name with `-` for descending order.
- **`score`:** Σ weight × diff + `real_tone_cv_weight` × the mean tone CV of the reals. Annealing searches on this score.

### `search`

| method | what it does | guarantee |
|---|---|---|
| `exhaustive` | indexes every admissible n-set of the smaller pool by its match key, then walks the other pool depth-first, skipping any partial set that can no longer match | complete: every valid set is found (unless `max_seconds` runs out; `summary.md` says so) |
| `anneal` | simulated annealing with restarts, using moves that keep a matched set matched | heuristic: good sets can be missed |
| `auto` | exhaustive when the smaller pool has at most `max_index_combinations` n-sets, otherwise anneal | |

For n = 4 with segment matching, exhaustive takes a second or two. For n ≥ 6, or
for class-level matching on large pools, use anneal. You can check its results
by rerunning with a different `--seed` or more `restarts`.

## Shipped configs

| config | what it shows |
|---|---|
| `example.yaml` | every option; voiceless initials, ≥ 1 monophthong per group, Taiwan screens |
| `replicate_no_liquids.yaml` | reproduces the earlier 119-set "no liquids" table exactly |
| `jin_taiwan_class.yaml` | Jin et al. candidates as the nonce base (DoWLS syllable gaps only), Taiwan screens, class-level matching; reproduces the earlier 31,156-set table |
| `paired_n8_voiceless.yaml` | 8 real–nonce pairs matched on initial class and final type, annealing |

## Tests

```
pip install -e .[test]
pytest
```

The tests check the following:

- **Phonology:** pinyin spelling, final types, neighbours, swaps and Taiwan variants.
- **Neighbours on the real data:** recomputed neighbour counts and ND match the metrics file for all 502 rows.
- **Exhaustive search:** on a synthetic lexicon it returns exactly what brute force returns, in all three matching modes.
- **Annealing:** it reaches the exhaustive optimum on a small problem.
- **Shipped configs:** every set they produce passes an independent checker (`tests/verify.py`), which re-derives each constraint from the output tables without using the search code.

## Caveats

- **Pinyin labels** are generated from the IPA, so they use ü where the corpus
  writes *lyu*/*nyu* or Sharma writes *dv*/*due*. `known_words` and
  `exclude_labels` use these generated labels (for example *lü*, *düe*).
- **Taiwan screens** cover only three accent features (f→hu, ü→i, uo→o).
  Merger-based confusions are handled by the n/ng and retroflex swaps.
- **Annealing** results depend on the seed. An empty result from anneal does
  not prove that no valid set exists; try `exhaustive` on a smaller problem, or
  more restarts.
