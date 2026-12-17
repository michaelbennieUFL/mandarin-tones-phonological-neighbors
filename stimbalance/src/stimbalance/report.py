"""Write the result tables and a short run summary."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from .lexicon import TONES
from .search import Problem

ITEM_COLS = ["label", "ipa", "initial", "initial_class", "place", "voicing", "rime", "rime_pinyin",
             "final_type", "medial", "coda", "monophthong", "apical", "neighbor_count", "nd", "nd_z"] + TONES + [
             "syllable_freq", "tone_cv", "min_tone", "swap_nasal", "swap_retroflex", "taiwan_variant",
             "sources", "origin"]


def _pairing(P: Problem, ridx, nidx) -> list[tuple[int, int]]:
    """Real-nonce pairs sharing a joint key (paired mode), else by sorted label."""
    if P.mode == "paired":
        free = list(nidx)
        out = []
        for i in ridx:
            j = next(j for j in free if P.key["nonce"][j] == P.key["real"][i])
            free.remove(j); out.append((i, j))
        return out
    rs = sorted(ridx, key=lambda i: P.R.label.iat[i])
    ns = sorted(nidx, key=lambda j: P.N.label.iat[j])
    return list(zip(rs, ns))


def sets_table(P: Problem, results: list) -> pd.DataFrame:
    rows = []
    n = P.n
    for rank, (ridx, nidx, ev) in enumerate(results, start=1):
        rl = sorted(P.R.label.iat[i] for i in ridx)
        nl = sorted(P.N.label.iat[j] for j in nidx)
        row = {"rank": rank}
        row.update({f"real{k+1}": v for k, v in enumerate(rl)})
        row.update({f"nonce{k+1}": v for k, v in enumerate(nl)})
        if P.mode == "paired":
            row["pairs"] = "; ".join(f"{P.R.label.iat[i]}-{P.N.label.iat[j]}" for i, j in _pairing(P, ridx, nidx))
        row["initials"] = " ".join(sorted(P.R.initial_pinyin.iat[i] or "∅" for i in ridx))
        row["finals_real"] = " ".join(sorted(P.R.rime_pinyin.iat[i] for i in ridx))
        row["finals_nonce"] = " ".join(sorted(P.N.rime_pinyin.iat[j] for j in nidx))
        for b in P.balance:
            m = b["metric"]
            row[f"mean_{m}_real"] = round(ev[f"{m}_real"], 3)
            row[f"mean_{m}_nonce"] = round(ev[f"{m}_nonce"], 3)
            row[f"{m}_diff"] = round(ev[f"{m}_diff"], 3)
        row["mean_real_tone_cv"] = round(ev["real_tone_cv"], 3)
        row["min_real_tone_frequency"] = int(ev["real_min_tone"])
        row["real_tone_cvs"] = ", ".join(f"{P.R.label.iat[i]} {P.R.tone_cv.iat[i]:.2f}"
                                         for i in sorted(ridx, key=lambda i: P.R.label.iat[i]))
        row["score"] = round(ev["score"], 4)
        rows.append(row)
    cols = ["rank"] + [f"real{k+1}" for k in range(n)] + [f"nonce{k+1}" for k in range(n)]
    return pd.DataFrame(rows, columns=None if rows else cols)


def items_table(P: Problem, results: list) -> pd.DataFrame:
    recs = {}
    for g, df in (("real", P.R), ("nonce", P.N)):
        cols = [c for c in ITEM_COLS if c in df]
        base = df[cols].to_dict("records")
        tot = df[TONES].astype(float).sum(axis=1).to_numpy()
        for i, r in enumerate(base):
            for t in TONES:
                r[f"rel_{t}"] = round(float(df[t].iat[i]) / tot[i], 3) if tot[i] else 0.0
        recs[g] = base
    rows = []
    for rank, (ridx, nidx, _) in enumerate(results, start=1):
        for g, df, idx in (("real", P.R, ridx), ("nonce", P.N, nidx)):
            for i in sorted(idx, key=lambda i: df.label.iat[i]):
                rows.append({"rank": rank, "group": g, **recs[g][i]})
    return pd.DataFrame(rows)


def write_outputs(cfg: dict, P: Problem, results: list, stats: dict, real_pool: pd.DataFrame,
                  nonce_pool: pd.DataFrame, filter_log: pd.DataFrame, info: dict) -> dict:
    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    pre = cfg["output"]["prefix"]
    paths = {
        "sets": out / f"{pre}sets.tsv",
        "items": out / f"{pre}set_items.tsv",
        "real_pool": out / f"{pre}real_pool.tsv",
        "nonce_pool": out / f"{pre}nonce_pool.tsv",
        "filter_log": out / f"{pre}filter_log.tsv",
        "summary": out / f"{pre}summary.md",
        "config": out / f"{pre}config_used.yaml",
    }
    sets = sets_table(P, results)
    sets.to_csv(paths["sets"], sep="\t", index=False)
    items_table(P, results[: cfg["output"]["item_sets"]]).to_csv(paths["items"], sep="\t", index=False)
    pool_cols = [c for c in ITEM_COLS if c in real_pool]
    real_pool[pool_cols].sort_values("label").to_csv(paths["real_pool"], sep="\t", index=False)
    extra = [c for c in nonce_pool.columns if c not in ITEM_COLS and c not in (
        "segs", "attested", "status", "corpus_pinyin", "onset", "neighbors", "initial_pinyin")
        and nonce_pool[c].astype(str).str.len().gt(0).any()]
    nonce_pool[[c for c in ITEM_COLS if c in nonce_pool] + extra].sort_values("label").to_csv(
        paths["nonce_pool"], sep="\t", index=False)
    filter_log.to_csv(paths["filter_log"], sep="\t", index=False)
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    paths["config"].write_text(yaml.safe_dump(clean, allow_unicode=True, sort_keys=False), encoding="utf-8")

    lines = [
        "# Stimulus set search",
        "",
        f"- config: `{cfg['_config_path']}`",
        f"- n = {P.n} real + {P.n} nonce; matching = {P.mode} "
        f"(initial: {cfg['set']['matching'].get('initial')}, final: {cfg['set']['matching'].get('final')})",
        f"- pools after filters: {len(real_pool)} real, {len(nonce_pool)} nonce; "
        f"after removing unmatchable items: {stats['real_pool']} real, {stats['nonce_pool']} nonce",
        f"- method: {stats['method']}; evaluated {stats['evaluated']:,} candidate sets, "
        f"{stats['feasible']:,} feasible, in {stats.get('seconds', 0)} s",
        f"- search complete: {'yes' if stats.get('complete') else 'NO (heuristic or time limit; better sets may exist)'}",
        f"- sets written: {len(sets)} (top_k = {cfg['search']['top_k']}), ranked by {P.sort_by}",
        f"- neighbour inventory: {info['inventory_size']} attested syllables; "
        f"ND z uses mean {info['nd_mean']:.1f}, SD {info['nd_sd']:.1f}",
        "",
    ]
    if len(sets):
        best = results[0]
        lines += ["## Best set", "",
                  "| group | items |", "|---|---|",
                  f"| real | {' '.join(sorted(P.R.label.iat[i] for i in best[0]))} |",
                  f"| nonce | {' '.join(sorted(P.N.label.iat[j] for j in best[1]))} |", ""]
        lines += ["| metric | real | nonce | diff |", "|---|---|---|---|"]
        for b in P.balance:
            m = b["metric"]
            lines.append(f"| {m} | {best[2][f'{m}_real']:.3f} | {best[2][f'{m}_nonce']:.3f} | {best[2][f'{m}_diff']:.3f} |")
        lines.append(f"| mean real tone CV | {best[2]['real_tone_cv']:.3f} | | |")
        lines.append("")
    else:
        lines += ["## No set satisfied every constraint", "",
                  "Check `filter_log.tsv` for where items were lost, then relax a filter, a count,",
                  "a max_repeats limit, a balance max_diff, or the matching level.", ""]
    rem = filter_log[filter_log.removed > 0]
    if len(rem):
        lines += ["## Filters that removed items", "", "| group | step | before | after |", "|---|---|---|---|"]
        lines += [f"| {r.group} | {r.step} | {r.before} | {r.after} |" for r in rem.itertuples()]
    paths["summary"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}
