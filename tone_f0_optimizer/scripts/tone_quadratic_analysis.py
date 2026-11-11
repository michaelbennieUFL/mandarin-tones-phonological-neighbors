#!/usr/bin/env python3
"""Fit speaker-normalized quadratic tone contours and visualize tone categories.

Usage:
    python tone_quadratic_analysis.py tokens.csv --outdir tone_results

Dependencies:
    pip install numpy matplotlib plotly scipy

Output files:
    monosyllabic_tone_quadratics.tsv      original columns + read_tone,a,b,c
    tone_gaussian_parameters.tsv         Gaussian means/covariances by category
    tone_scatter_a_b.png                 scatter with 2D Gaussian ellipses
    tone_scatter_a_c.png
    tone_scatter_b_c.png
    tone_gaussians_3d.html               interactive 3D Gaussian ellipsoids

The '3-falling' classification is strictly based on the original contour's
last eight (of sixteen) points being monotonically non-increasing. All other
Tone-3 contours are assigned '3-dipping' as requested.

The polynomial is y(t) = a + b*t + c*t**2, t in [0, 1].
By default, y(t) is in semitones relative to the speaker's median F0:
    y(t) = tone_curve(t) + f0_register
You may choose --pitch-basis token to fit tone_curve itself, whose zero is
this individual token's f0_ref_hz, not the speaker baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import chi2
import plotly.graph_objects as go
import plotly.io as pio

CATEGORIES = ["1", "2", "3-dipping", "3-falling", "4", "other"]
COLORS = {
    "1": "#2563eb",          # blue
    "2": "#059669",          # green
    "3-dipping": "#d97706",  # amber
    "3-falling": "#7c3aed",  # violet
    "4": "#dc2626",          # red
    "other": "#64748b",      # slate
}
COEFFICIENTS = ("a", "b", "c")
AXIS_LABELS = {
    "a": "a  |  initial pitch (semitones)",
    "b": "b  |  linear coefficient (semitones)",
    "c": "c  |  quadratic coefficient (semitones)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_csv", type=Path, help="Source tokens.csv file")
    parser.add_argument("--outdir", type=Path, default=Path("tone_results"))
    parser.add_argument(
        "--pitch-basis", choices=("speaker", "token"), default="speaker",
        help="Reference for fitting y(t); default: speaker median F0",
    )
    parser.add_argument(
        "--quality-gate", action="store_true",
        help="Optionally discard tokens failing the dataset's quality thresholds",
    )
    parser.add_argument(
        "--max-points-3d", type=int, default=280,
        help="Max randomly sampled points per class in 3D (ellipsoids use all rows)",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def quality_passes(quality_json: str) -> bool:
    """Published v0.5.0 quality gate; only used if --quality-gate is set."""
    try:
        q = json.loads(quality_json) if quality_json else None
        if not isinstance(q, dict):
            return False
        conditions = (
            ("flatness", None, 160.0),
            ("pitch_conf", 0.80, None),
            ("hum_share", None, 0.005),
            ("clip_share", None, 0.002),
        )
        for feature, minimum, maximum in conditions:
            value = q.get(feature)
            if value is None:
                return False
            value = float(value)
            if not math.isfinite(value):
                return False
            if minimum is not None and value < minimum:
                return False
            if maximum is not None and value > maximum:
                return False
        return True
    except (ValueError, TypeError, json.JSONDecodeError):
        return False


def load_curve(raw_json: str) -> np.ndarray | None:
    """Parse a 16-point contour and reject null or non-finite samples."""
    try:
        contour = np.asarray(json.loads(raw_json), dtype=float)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    if contour.shape != (16,) or not np.all(np.isfinite(contour)):
        return None
    return contour


def read_tone_category(key: str, original_curve: np.ndarray) -> str:
    """Categorize by key's spoken tone, using the requested strict T3 rule."""
    digit = key[-1] if key else ""
    if digit == "3":
        # Last half of the actual measured contour, NOT the quadratic fit.
        return "3-falling" if np.all(np.diff(original_curve[8:]) <= 0.0) else "3-dipping"
    if digit in {"1", "2", "4"}:
        return digit
    return "other"  # Usually the neutral tone (5); also unexpected keys.


def fitted_coefficients(contour: np.ndarray, register: float) -> tuple[float, float, float]:
    """Least-squares polynomial fit on normalized time, with (a, b, c) order."""
    t = np.linspace(0.0, 1.0, len(contour))
    y = contour + register
    c, b, a = np.polyfit(t, y, deg=2)  # np.polyfit returns highest power first.
    return float(a), float(b), float(c)


def save_tsv_and_collect(
    input_csv: Path, out_tsv: Path, *, pitch_basis: str, quality_gate: bool
) -> tuple[dict[str, np.ndarray], Counter[str], list[str]]:
    samples: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    counts: Counter[str] = Counter()
    with input_csv.open("r", newline="", encoding="utf-8-sig") as stream_in, out_tsv.open(
        "w", newline="", encoding="utf-8"
    ) as stream_out:
        reader = csv.DictReader(stream_in)
        original_columns = reader.fieldnames or []
        required = {"key", "n_syllables", "tone_curve"}
        if pitch_basis == "speaker":
            required.add("f0_register")
        if quality_gate:
            required.add("quality")
        missing = required - set(original_columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")
        if "key" not in original_columns:
            raise ValueError("No 'key' column")
        extra = ["read_tone", "a", "b", "c"]
        clashes = set(extra) & set(original_columns)
        if clashes:
            raise ValueError(f"Input already contains generated columns: {sorted(clashes)}")
        # Insert precisely after key, leave ALL original columns and their order intact.
        ix = original_columns.index("key") + 1
        new_columns = original_columns[:ix] + extra + original_columns[ix:]
        writer = csv.DictWriter(stream_out, fieldnames=new_columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()

        for row in reader:
            counts["rows_read"] += 1
            if row.get("n_syllables", "").strip() != "1":
                continue
            counts["monosyllabic_rows"] += 1
            if quality_gate and not quality_passes(row.get("quality", "")):
                counts["excluded_quality"] += 1
                continue
            contour = load_curve(row.get("tone_curve", ""))
            if contour is None:
                counts["excluded_invalid_contour"] += 1
                continue
            register = 0.0
            if pitch_basis == "speaker":
                try:
                    register = float(row.get("f0_register", ""))
                    if not math.isfinite(register):
                        raise ValueError("Not finite")
                except (TypeError, ValueError):
                    counts["excluded_invalid_register"] += 1
                    continue

            category = read_tone_category(row.get("key", ""), contour)
            a, b, c = fitted_coefficients(contour, register)
            row.update(read_tone=category, a=f"{a:.10g}", b=f"{b:.10g}", c=f"{c:.10g}")
            writer.writerow(row)
            samples[category].append((a, b, c))
            counts["rows_written"] += 1
            counts[f"category_{category}"] += 1

    return {name: np.asarray(samples[name], dtype=float).reshape(-1, 3) for name in CATEGORIES}, counts, new_columns


def estimate_gaussians(samples: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    gaussians = {}
    for category in CATEGORIES:
        x = samples[category]
        if len(x) < 3:
            continue
        mean = x.mean(axis=0)
        covariance = np.cov(x, rowvar=False, ddof=1)
        # Numerical safety only: add a negligible diagonal if singular or slightly negative.
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues.min() <= 0.0:
            covariance = covariance + np.eye(3) * (1e-8 - eigenvalues.min())
        gaussians[category] = mean, covariance
    return gaussians


def export_gaussian_summary(path: Path, gaussians: dict, samples: dict[str, np.ndarray]) -> None:
    columns = ["read_tone", "n", "mean_a", "mean_b", "mean_c", "var_a", "cov_ab", "cov_ac",
               "cov_ba", "var_b", "cov_bc", "cov_ca", "cov_cb", "var_c"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(columns)
        for cat in CATEGORIES:
            if cat not in gaussians:
                continue
            mean, cov = gaussians[cat]
            writer.writerow([cat, len(samples[cat]), *[f"{v:.10g}" for v in mean],
                             *[f"{v:.10g}" for v in cov.reshape(-1)]])


def add_gaussian_ellipse(
    ax, mean: np.ndarray, cov: np.ndarray, ix: int, iy: int, mass: float, color: str
) -> None:
    marginal = cov[np.ix_((ix, iy), (ix, iy))]
    eigenvalues, eigenvectors = np.linalg.eigh(marginal)
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    radius = math.sqrt(float(chi2.ppf(mass, df=2)))
    width, height = 2.0 * radius * np.sqrt(eigenvalues)
    angle = math.degrees(math.atan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    ellipse = Ellipse(
        xy=(mean[ix], mean[iy]), width=width, height=height, angle=angle,
        edgecolor=color, facecolor="none", lw=2.4 if mass == 0.50 else 1.65,
        linestyle="-" if mass == 0.50 else "--", zorder=4,
    )
    ax.add_patch(ellipse)


def plot_2d_pair(
    samples: dict[str, np.ndarray], gaussians: dict, ix: int, iy: int, target: Path,
    pitch_basis: str
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 7.8), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fbfcff")

    present = [cat for cat in CATEGORIES if len(samples[cat]) > 0]
    for cat in present:
        xy = samples[cat]
        ax.scatter(xy[:, ix], xy[:, iy], s=11, alpha=0.23,
                   color=COLORS[cat], edgecolors="none", rasterized=True,
                   label=f"{cat}  (n={len(xy):,})", zorder=2)
    for cat in present:
        if cat not in gaussians:
            continue
        mean, cov = gaussians[cat]
        add_gaussian_ellipse(ax, mean, cov, ix, iy, 0.90, COLORS[cat])
        add_gaussian_ellipse(ax, mean, cov, ix, iy, 0.50, COLORS[cat])
        ax.scatter([mean[ix]], [mean[iy]], marker="x", s=100, lw=2.1,
                   color=COLORS[cat], zorder=5)

    # Trim a handful of extreme scatter outliers in the view only. All samples
    # (including outliers) remain in the TSV AND in the Gaussian calculations.
    all_xy = np.vstack([samples[cat][:, [ix, iy]] for cat in present])
    for axis_idx, setter in ((0, ax.set_xlim), (1, ax.set_ylim)):
        values = all_xy[:, axis_idx]
        lo, hi = np.quantile(values, [0.004, 0.996])
        if lo == hi:
            lo, hi = lo - 1.0, hi + 1.0
        # Ensure 90% Gaussian ellipses fit inside the drawn view.
        for cat, (mean, cov) in gaussians.items():
            radius = math.sqrt(float(chi2.ppf(0.90, df=2)))
            coordinate = (ix, iy)[axis_idx]
            extension = radius * math.sqrt(max(float(cov[coordinate, coordinate]), 0.0))
            lo = min(lo, float(mean[coordinate] - extension))
            hi = max(hi, float(mean[coordinate] + extension))
        margin = (hi - lo) * 0.07
        setter(lo - margin, hi + margin)

    xn, yn = COEFFICIENTS[ix], COEFFICIENTS[iy]
    ax.set_xlabel(AXIS_LABELS[xn], fontsize=12, labelpad=12)
    ax.set_ylabel(AXIS_LABELS[yn], fontsize=12, labelpad=12)
    ax.set_title(f"Quadratic tone parameters  |  {xn} vs {yn}", loc="left", fontsize=18, weight="bold", pad=22)
    ax.grid(True, alpha=0.16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.93,
              title="Read tone category", markerscale=2.5, labelspacing=0.9)
    label = "speaker-median F0" if pitch_basis == "speaker" else "token F0"
    fig.text(0.105, 0.014,
             f"Semitones relative to {label}. Solid ellipse = 50% mass; dashed = 90% mass of fitted 2D Gaussian.",
             color="#475569", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(target, dpi=190, bbox_inches="tight")
    plt.close(fig)


def gaussian_surface(mean: np.ndarray, covariance: np.ndarray, probability: float):
    """Return a 3D Gaussian probability ellipsoid on a smooth sphere grid."""
    theta = np.linspace(0.0, 2.0 * np.pi, 48)
    phi = np.linspace(0.0, np.pi, 25)
    tt, pp = np.meshgrid(theta, phi)
    sphere = np.stack((np.sin(pp) * np.cos(tt),
                       np.sin(pp) * np.sin(tt),
                       np.cos(pp)), axis=0).reshape(3, -1)
    eigval, eigvec = np.linalg.eigh(covariance)
    transform = eigvec @ np.diag(np.sqrt(np.maximum(eigval, 1e-10)))
    radius = math.sqrt(float(chi2.ppf(probability, df=3)))
    xyz = mean.reshape(3, 1) + radius * transform @ sphere
    xyz = xyz.reshape((3, *tt.shape))
    return xyz[0], xyz[1], xyz[2]


def generate_html(
    target: Path, samples: dict[str, np.ndarray], gaussians: dict, pitch_basis: str,
    max_points_3d: int, seed: int
) -> None:
    fig = go.Figure()
    rng = np.random.default_rng(seed)
    trace_kinds = []
    for cat in CATEGORIES:
        if cat not in gaussians:
            continue
        x = samples[cat]
        mean, covariance = gaussians[cat]
        color = COLORS[cat]
        selected = x[rng.choice(len(x), min(len(x), max_points_3d), replace=False)]
        fig.add_trace(go.Scatter3d(
            x=selected[:, 0], y=selected[:, 1], z=selected[:, 2],
            mode="markers", marker=dict(size=2, opacity=0.19, color=color),
            name=f"{cat} sample points", legendgroup=cat, showlegend=False,
            hovertemplate=f"{cat}<br>a=%{{x:.2f}}<br>b=%{{y:.2f}}<br>c=%{{z:.2f}}<extra></extra>",
        ))
        trace_kinds.append("points")
        for prob, opacity in ((0.90, 0.075), (0.50, 0.26)):
            gx, gy, gz = gaussian_surface(mean, covariance, prob)
            fig.add_trace(go.Surface(
                x=gx, y=gy, z=gz,
                surfacecolor=np.zeros_like(gx),
                colorscale=[[0, color], [1, color]],
                cmin=0, cmax=1, showscale=False, opacity=opacity,
                name=f"{cat}: {int(prob*100)}% Gaussian ellipsoid",
                legendgroup=cat, showlegend=False,
                hovertemplate=f"{cat}: {int(prob*100)}% probability ellipsoid<extra></extra>",
            ))
            trace_kinds.append("ellipsoid")
        fig.add_trace(go.Scatter3d(
            x=[mean[0]], y=[mean[1]], z=[mean[2]], mode="markers+text",
            marker=dict(size=6, color=color, symbol="diamond", line=dict(width=1.5, color="white")),
            text=[cat], textposition="top center", name=f"{cat}  (n={len(x):,})",
            legendgroup=cat, showlegend=True,
            hovertemplate=(f"{cat} Gaussian mean<br>a=%{{x:.2f}}"
                           "<br>b=%{y:.2f}<br>c=%{z:.2f}<extra></extra>"),
        ))
        trace_kinds.append("mean")
    default_visible = [True] * len(trace_kinds)
    no_points = [kind != "points" for kind in trace_kinds]
    fig.update_layout(
        title=dict(text="Tone categories in quadratic (a, b, c) space", font=dict(size=23)),
        scene=dict(
            xaxis=dict(title="a  |  starting height (st)", backgroundcolor="#f8fafc"),
            yaxis=dict(title="b  |  linear term (st)", backgroundcolor="#f8fafc"),
            zaxis=dict(title="c  |  curvature (st)", backgroundcolor="#f8fafc"),
            aspectmode="data", camera=dict(eye=dict(x=1.65, y=1.55, z=1.05)),
        ),
        legend=dict(orientation="h", y=-0.05, x=0, groupclick="togglegroup"),
        margin=dict(l=0, r=0, t=70, b=0),
        height=780,
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", color="#172033"),
        updatemenus=[dict(
            type="buttons", direction="right", showactive=True,
            x=0.0, y=1.07, xanchor="left", yanchor="top",
            buttons=[
                dict(label="Ellipsoids + samples", method="update", args=[{"visible": default_visible}]),
                dict(label="Ellipsoids only", method="update", args=[{"visible": no_points}]),
            ]
        )],
    )
    div = pio.to_html(fig, include_plotlyjs=True, full_html=False,
                      config={"responsive": True, "displaylogo": False})
    category_cards = "\n".join(
        f'<span class="badge"><span class="dot" style="background:{COLORS[cat]}"></span>'
        f'{cat}: {len(samples[cat]):,} tokens</span>' for cat in CATEGORIES if len(samples[cat])
    )
    baseline = "speaker's median F0" if pitch_basis == "speaker" else "individual token's F0"
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tone contour Gaussian distributions: a, b, c</title>
<style>
* {{box-sizing:border-box}} body {{font-family:system-ui,-apple-system,Segoe UI,Arial,sans-serif;background:#f3f6fa;color:#172033;margin:0}}
main {{max-width:1350px;margin:30px auto;padding:0 22px}} h1 {{font-size:30px;margin:0 0 8px}} p {{color:#475569;line-height:1.6}}
.card {{background:white;border-radius:16px;border:1px solid #e2e8f0;box-shadow:0 6px 28px #18334a0d;padding:22px;margin:22px 0}}
.badges {{display:flex;flex-wrap:wrap;gap:9px}} .badge {{font-size:13px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:999px;padding:7px 11px}}
.dot {{width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:7px}}
small {{color:#64748b}} code {{background:#e9eef7;border-radius:4px;padding:2px 5px}}
</style></head><body><main>
<h1>Taiwanese Mandarin: quadratic tone contours</h1>
<p>Interactive 3D Gaussian distributions of <strong>a</strong> (starting height), <strong>b</strong> (linear term),
<strong>c</strong> (quadratic curvature). Contours are fitted with
<code>y(t) = a + b t + c t²</code> over normalized time <code>t ∈ [0,1]</code>,
with y measured in semitones relative to the {baseline}.</p>
<div class="badges">{category_cards}</div>
<div class="card">{div}</div>
<p><strong>Reading the ellipsoids:</strong> Inner, less transparent surface encloses 50% of the fitted 3D Gaussian probability;
outer, lighter surface encloses 90%. Diamond markers show fitted class means.
Points are randomly sampled for display; Gaussian statistics use <strong>all</strong> eligible tokens.
Use the buttons to toggle points, rotate to view overlaps, and click a tone in the legend to hide/show its group.</p>
<p><small>Category rule: Tone 3 is classified as 3-falling if and only if the last 8 observed pitch samples
are monotonically non-increasing; other Tone-3 recordings are 3-dipping. "Other" includes neutral tone.
These are descriptive Gaussian approximations, not perceptual boundaries or validated tone classifiers.</small></p>
</main></body></html>'''
    target.write_text(html, encoding="utf-8")


def main():
    args = parse_args()
    if not args.input_csv.is_file():
        raise FileNotFoundError(args.input_csv)
    if args.max_points_3d <= 0:
        raise ValueError("--max-points-3d must be positive")
    args.outdir.mkdir(parents=True, exist_ok=True)
    result_tsv = args.outdir / "monosyllabic_tone_quadratics.tsv"
    samples, counts, columns = save_tsv_and_collect(
        args.input_csv, result_tsv, pitch_basis=args.pitch_basis,
        quality_gate=args.quality_gate
    )
    gaussians = estimate_gaussians(samples)
    export_gaussian_summary(args.outdir / "tone_gaussian_parameters.tsv", gaussians, samples)
    for ix, iy in ((0, 1), (0, 2), (1, 2)):
        plot_2d_pair(samples, gaussians, ix, iy,
                     args.outdir / f"tone_scatter_{COEFFICIENTS[ix]}_{COEFFICIENTS[iy]}.png",
                     args.pitch_basis)
    generate_html(args.outdir / "tone_gaussians_3d.html", samples, gaussians,
                  args.pitch_basis, args.max_points_3d, args.seed)
    print("Processed:", args.input_csv)
    print("Original rows:", f"{counts['rows_read']:,}")
    print("Monosyllabic rows:", f"{counts['monosyllabic_rows']:,}")
    print("Output rows:", f"{counts['rows_written']:,}")
    print("Excluded invalid curves:", counts['excluded_invalid_contour'])
    print("Excluded invalid registers:", counts['excluded_invalid_register'])
    if args.quality_gate:
        print("Excluded by quality gate:", counts['excluded_quality'])
    print("Categories:")
    for cat in CATEGORIES:
        print(f"  {cat:12} {counts[f'category_{cat}']:,}")
    print("TSV column order starts:", columns[:9])
    print("Output directory:", args.outdir.resolve())


if __name__ == "__main__":
    main()
