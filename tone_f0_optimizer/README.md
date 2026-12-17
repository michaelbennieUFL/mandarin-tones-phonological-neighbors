# Taiwanese Mandarin quadratic F0 tone-space optimization

Reproducible project using the **37,946-row `twsyllables` token export**, its derived **8,880-row monosyllabic coefficients TSV**, and the empirically fitted **Gaussian coefficient summary**. The optimizer uses class `1`, `2`, `3-dipping` (configurable to `3-falling`), and `4`. Neutral and the alternative T3 class are preserved in the reference input tables, but are not decision variables in the four-tone optimization.

Set `data.tone3_category: 3-combined` to pool the dipping and falling Tone 3 observations into one category. Its mean and sample covariance are calculated from both categories' counts, means and covariance matrices, including variation between their means. The existing Tone 3 net-fall constraint applies to the combined category too.

Set `data.polynomial_degree: 3` to optimize cubic contours `a + bt + ct² + dt³` using `data.cubic_gaussian_stats_tsv`; set it to `2` for the original quadratic model. Cubic statistics can be regenerated with `uv run python tone_f0_optimizer/scripts/estimate_cubic.py --input tone_f0_optimizer/data/monosyllabic_tone_quadratics.tsv --output tone_f0_optimizer/data/tone_cubic_gaussian_parameters.tsv`. Both models use the same endpoint and absolute `c` constraints; in cubic mode endpoint values include `d`. Both solvers, plots and TSV exports support the selected degree.

## Install and run

From the main repository root, dependencies are installed with `uv sync`. Run the global-search optimizer with `uv run tone-f0-global`, both solvers with `uv run tone-f0 --method both`, or Adam with `uv run tone-f0-adam`. You may also run `uv run python -m tone_f0_optimizer.run --config tone_f0_optimizer/config.yaml --method global`. Outputs are relative to the selected configuration file. Global search uses SciPy differential evolution over the discrete grid and is a stochastic heuristic, not a proof of global optimality.

Run just one solver:

```bash
python run_global.py --config config.yaml
python run_adam.py --config config.yaml
```

For a fast smoke test, reduce `solvers.global.max_iterations`, `solvers.global.restarts`, `solvers.adam.steps`, and `solvers.adam.restarts` in **config.yaml**.

## Mathematical model

Four contours `F_i(t) = a_i + b_i*t + c_i*t^2` use speaker-relative **semitones** and `t in [0,1]`. There are 12 optimization variables, constrained to exact multiples of `grid.step: 0.5` by default. Change `grid.anchor: mean` if instead you want `mean + k*step`.

The original per-class means and covariance matrices come from `data/tone_gaussian_parameters.tsv` and the 8,880 recorded 16-point contours. The original coefficient fitting procedure can be rerun using `scripts/tone_quadratic_analysis.py` and `data/tokens.csv`.

**A — Separation** (maximize): for each of six pairs, compute the *exact* RMS distance

`D_ij = sqrt( integral_0^1 [F_i(t) - F_j(t)]^2 dt )`.

Combine the worst and mean pairwise RMS distances:

`A = alpha * min(D_ij) + (1-alpha) * mean(D_ij)`, with `alpha: 0.8`.

**B — Hinge** (minimize): time-averaged pairwise hinge for threshold `x=5` semitones:

`B = mean_{i<j} integral_0^1 max(0, abs(F_i(t)-F_j(t)) - x)^p dt`, `p=1` by default, `p=2` optional.

Unlike the previous binary time-above-threshold penalty, this penalizes the *magnitude and duration* of excursions beyond 5 ST. Separately report the fraction of time above the threshold; that metric is **not** the hinge objective.

**C — Removed.** These six strict endpoint inequalities use an adjustable positive minimum gap (`constraints.minimum_endpoint_gap_st`):

- `F_2(1) - F_2(0) >= gap` (Tone 2 net rise)
- `F_4(0) - F_4(1) >= gap` (Tone 4 net fall)
- `F_2(1) - F_4(1) >= gap` (T2 ends above T4)
- `F_1(1) - F_4(1) >= gap` (T1 ends above T4)
- `F_1(1) - F_3(1) >= gap` (T1 ends above T3)
- `F_3(0) - F_3(1) >= gap` (T3 net fall)

Tone 1 also satisfies `|F_1(1)| < 1.2 * |F_1(0)|` in speaker-relative semitones, enforced with a `1e-6` margin.

Tone 3 must have a local minimum in the interval `[constraints.tone3_minimum_start, constraints.tone3_minimum_end)`, default `[0.4, 0.8)`, and strictly inside `(0, 1)`. The optimizer checks roots of its derivative and a positive second derivative. Discrete repair brackets a derivative crossing using 20 intervals; it may miss feasible cubic minima with very narrow increasing regions between samples.

The coefficient constraint `|c_1| < 0.9 * |c_3|` also applies. It is implemented as `0.9 * |c_3| - |c_1| >= 1e-6` to enforce a strict inequality numerically.

No additional T1 flatness or T3 dipping-shape constraints are imposed. Consequently, optimizers can move a contour to a different shape within its empirical coefficient SD bounds.

**D — Optional** Mahalanobis penalty for distance of each optimized coefficient triple from the corresponding category mean: `mean_i (theta_i - mu_i)^T (Sigma_i+ridge*diag(sd_i^2))^-1 (theta_i-mu_i)`. `objective.naturalness.enabled: false` by default. The ridge prevents instability near singular covariance matrices.

**YAML controls:** `grid.step`, `grid.anchor`, `constraints.sd_range`,
`constraints.minimum_endpoint_gap_st`, `objective.minimum_pair_weight`,
`objective.separation_weight`, `objective.hinge_weight`, `objective.f0_threshold_st`,
`objective.hinge_power`, `objective.integration_points`, `objective.naturalness.*`,
`solvers.global.*`, `solvers.adam.*`, `solvers.discrete_polish.*`, plots, output paths,
and random seed can all be changed in `config.yaml`. You may also edit category
means/SDs directly through `data.mean_overrides`/`data.sd_overrides`, or supply
an entirely different Gaussian TSV path.

**Combined scalar score** (maximize):

`score = separation_weight*A - hinge_weight*B - naturalness.weight*D (if enabled)`.

The default config also adds `b_weight * mean((b - mean_b) / sd_b) + c_weight * mean((c - mean_c) / sd_c)` across the four tones. Positive weights reward numerically larger coefficients, including values becoming less negative. Adjust `objective.b_weight` and `objective.c_weight` independently; set either to zero to remove its reward. Presets that omit these fields default to zero. The existing coefficient bounds and endpoint constraints still apply.

All coefficients also satisfy `mu_j +/- constraints.sd_range * sd_j` (default `0.5 SD`), which is a **hard bound**, not another objective.

## Solvers

- **Global:** SciPy `differential_evolution` searches a **12-dimensional integer lattice** using native integrality and explicit linear endpoint constraints. Multiple restarts and feasibility-preserving discrete local polish improve performance. It is a stochastic **global-search heuristic**, **not a proof of the global optimum**.
- **Adam:** PyTorch Adam maximizes the differentiable objective with a continuous relaxation, projecting onto allowed coefficient ranges each step and penalizing endpoint violations during training. A SciPy mixed-integer linear program then projects to the **nearest feasible discrete lattice point**, followed by the same discrete local polish. Hence Adam output, like global-search output, **obeys the configured grid, SD bounds and six endpoint constraints**. Continuous Adam values before projection may not obey these constraints.
- **Repair:** MILP uses weighted L1 distance to map any continuous point to a feasible discrete point; the grid is checked for feasibility before starting a solver.
- **Polish:** deterministic greedy one-coordinate search; optionally try two-coordinate moves (`pair_moves: true`).

The hinge integral uses `objective.integration_points` trapezoidal samples for efficient batch differentiation; the RMS integral is computed analytically. The two solvers evaluate the **same** objective. See tests for agreement.

## Outputs

`results/{global,adam}/` contains:

- `optimized_coefficients.tsv`: means, SDs, optimized `(a,b,c)` and offsets
- `curves.tsv`: original mean versus optimized F0 at each time point
- `optimized_tones_cents.tsv`: each optimized tone at seven evenly spaced times (start, five intermediate points, end), in cents relative to optimized T1 at time 0. One semitone equals 100 cents.
- `optimized_tones_cents_start_range_90.tsv`: the same values multiplied by a common factor so the largest difference between tone starts is 90 cents. Files named `optimized_tones_cents_start_range_90_scale_NNN.tsv` further multiply this result by NNN percent, from 95% down to 10% in steps of 5%. Scaling is undefined when all start values coincide; the export reports an error in that case.
- `pairwise_metrics.tsv`: six RMS distances, integrated hinge, fraction of time above threshold, peak difference
- `pairwise_difference_curves.tsv`: all six time-dependent differences
- `optimized_tone_contours.png`: four optimized contours with original mean and coefficient-box band
- `optimized_tones_together.png`: all four optimized contours on one set of axes
- `pairwise_hinge_curves.png`: six contrast trajectories with >threshold regions shaded
- `metrics.json` and `optimization_history.tsv`

`results/` also contains `optimizer_comparison.png`, `optimizer_comparison.tsv`, `run_summary.json`, and a frozen `config_used.yaml`.

## Input and legacy files

- `data/tokens.csv`: raw input supplied by user (~188 MB); includes all 37,946 measured syllables.
- `data/monosyllabic_tone_quadratics.tsv`: earlier 8,880-row processed dataset with all source columns and inserted `read_tone,a,b,c`.
- `data/tone_gaussian_parameters.tsv`: existing six-category Gaussian statistics, which serve as the optimization inputs; exactly as in the earlier analysis.
- `scripts/tone_quadratic_analysis.py`: **original earlier** source for generating TSV + 2D Gaussian scatter charts + 3D Gaussian HTML.
- `scripts/plot_tone_envelopes.py`: **original earlier** source for the 6-category tone plots with independent +/-0.5 SD envelopes.
- `legacy_outputs/`: previous 2D plots, 3D HTML, and tone curves for comparison.

To reproduce the earlier analyses from scratch:

```bash
python scripts/tone_quadratic_analysis.py data/tokens.csv --outdir rebuilt_initial
python scripts/plot_tone_envelopes.py --input rebuilt_initial/tone_gaussian_parameters.tsv --outdir rebuilt_initial
```

**Research caution:** Coefficient SD bounds reflect this corpus's variation, not a perceptual guarantee. Pairwise acoustic RMS separation is a proxy for tone discriminability, not measured listener accuracy. Quadratic fitting can also hide small local turns in the original 16-point trajectories.

## Included alternative YAML presets and example runs

- `config.yaml` -> `results/`: **balanced default**, hinge weight 3.0, dipping T3, no D.
- `config_equal_weights.yaml` -> `results_equal_weights/`: hinge weight 1.0, emphasizing separation more strongly.
- `config_naturalness.yaml` -> `results_naturalness/`: hinge weight 3.0 and D enabled.
- `config_tone3_falling.yaml` -> `results_tone3_falling/`: T3-falling source distribution, D disabled.

Note that `config_equal_weights.yaml` can *increase* time above 5 ST compared with
natural contours, because pair separation is rewarded strongly. The `hinge_weight`
sets the trade-off and should be selected using the metrics and eventual listening tests.

Change presets by running `python run.py --config config_naturalness.yaml --method both`.
