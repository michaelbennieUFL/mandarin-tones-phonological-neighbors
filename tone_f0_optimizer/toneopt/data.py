"""Read the existing Gaussian summary without refitting the corpus."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np

TONE_IDS = ("1", "2", "3", "4")


@dataclass
class DataModel:
    tone_ids: tuple[str, ...]
    labels: tuple[str, ...]
    means: np.ndarray      # (4,3), (a,b,c)
    covariances: np.ndarray  # (4,3,3)
    stds: np.ndarray       # (4,3)
    counts: np.ndarray     # (4,)


def load_stats(path: Path, tone3_category: str,
               mean_overrides: dict | None = None,
               sd_overrides: dict | None = None) -> DataModel:
    """Optional YAML overrides refer to tone IDs '1','2','3','4', not T3 subtype labels."""
    if tone3_category not in {"3-dipping", "3-falling", "3-combined"}:
        raise ValueError("data.tone3_category must be 3-dipping, 3-falling, or 3-combined")
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = {row["read_tone"]: row for row in csv.DictReader(f, delimiter="\t")}
    names = "abcd" if "mean_d" in rows["1"] else "abc"
    size = len(names)
    labels = ("1", "2", tone3_category, "4")
    required = ("1", "2", "3-dipping", "3-falling", "4") if tone3_category == "3-combined" else labels
    if not all(label in rows for label in required):
        raise ValueError(f"Missing Gaussian rows for one of {labels}")
    means, covs, counts = [], [], []
    def extract(label):
        row = rows[label]
        mean = np.array([float(row[f"mean_{k}"]) for k in names])
        cov = np.array([float(row[k]) for k in [f"var_{x}" if x == y else f"cov_{x}{y}" for x in names for y in names]]).reshape(size, size)
        return mean, cov, int(row["n"])
    for label in labels:
        if label == "3-combined":
            parts = [extract("3-dipping"), extract("3-falling")]
            count = sum(part[2] for part in parts)
            if count <= 1 or any(part[2] <= 0 for part in parts):
                raise ValueError("Combined Tone 3 requires positive category counts and at least two observations")
            mean = sum(mu*n for mu, _, n in parts) / count
            cov = sum((n-1)*cov + n*np.outer(mu-mean, mu-mean)
                      for mu, cov, n in parts) / (count-1)
        else:
            mean, cov, count = extract(label)
        means.append(mean)
        covs.append(cov)
        counts.append(count)
    means = np.asarray(means, dtype=float)
    covs = np.asarray(covs, dtype=float).reshape(4, size, size)
    covs = (covs + covs.transpose(0, 2, 1)) / 2
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covs)):
        raise ValueError("Nonfinite Gaussian parameter")
    stds = np.sqrt(np.maximum(np.diagonal(covs, axis1=1, axis2=2), 0))
    if not np.all(stds > 0):
        raise ValueError("All parameter standard deviations must be positive")

    mean_overrides = mean_overrides or {}
    sd_overrides = sd_overrides or {}
    for setting in (mean_overrides, sd_overrides):
        for tone, fields in setting.items():
            if str(tone) not in TONE_IDS:
                raise ValueError(f"Unknown override tone: {tone}")
            for coefficient in fields:
                if coefficient not in names:
                    raise ValueError(f"Unknown override coefficient: {coefficient}")
    for i, tone in enumerate(TONE_IDS):
        for j, coefficient in enumerate(names):
            if coefficient in mean_overrides.get(tone, {}):
                means[i,j] = float(mean_overrides[tone][coefficient])
            if coefficient in sd_overrides.get(tone, {}):
                revised = float(sd_overrides[tone][coefficient])
                if not np.isfinite(revised) or revised <= 0:
                    raise ValueError("Standard deviation override must be finite and > 0")
                scale = revised / stds[i,j]
                covs[i,j,:] *= scale
                covs[i,:,j] *= scale
                stds[i,j] = revised
    if not np.all(np.isfinite(means)):
        raise ValueError("Mean override must be finite")
    return DataModel(TONE_IDS, labels, means, covs, stds, np.array(counts))
