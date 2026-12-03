# Changelog

All notable changes to pyTOST are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Note on early history

pyTOST was developed privately from v0.1 through v0.19 as a series of versioned
archives before the project moved to public development. Those archives were later
imported into the Git history as `reconstruct: import pyTOSTvX.Y.zip` commits, so the
entries below for that period describe what the archives actually contain rather than
day-to-day development steps. Public, incremental development begins at v0.15.0.

## [Unreleased]

### Added

- Zenodo archive DOI for the v0.17.0 release, referenced from the README and
  `.zenodo.json`. The concept DOI `10.5281/zenodo.22858610` always resolves to the most
  recent release.
- `TemporalTOST` gained `method` (`"glsar"` or `"hac"`) and `ar_order`, exposed through
  `WorkflowOptions` as `temporal_method` and `temporal_ar_order`.
- Coverage simulations for the temporal and heteroskedastic engines in
  `tests/test_ci_coverage.py`.
- Coverage simulation for the heteroskedastic engine's wild cluster bootstrap path
  (`TestWildClusterBootstrapCoverage`), using the design from panel C of the paper
  figure. The bootstrap covers 0.910 against nominal 0.900 where the IID engine covers
  0.720 (RR-008). The pre-existing heteroskedastic test exercised only HC3, which
  RR-004 shows is equivalent to IID for an intercept-only mean.
- Coverage simulation for the spatiotemporal engine (`TestSpatioTemporalCoverage`),
  which runs on every commit at roughly 12 s for 200 replicates.
- `scripts/coverage_benchmark.py`, an offline coverage study for the spatial and
  spatiotemporal engines that records configuration, seeds, estimator path, and
  environment, and writes the committed artifact `docs/coverage_benchmark.md`.
  The updated default-path study covers 0.920 (spatial GLS/profile likelihood) and
  0.867 (balanced spatiotemporal GLS/conditional bootstrap) against nominal 0.900
  over 300 replicates per engine, with nominal Monte Carlo SE 0.017. It replaces
  restricted equal-weighted-path measurements. The original spatial study's shared
  field canceled in paired differences; arm-specific measurement fields now retain
  spatial dependence. Exact configuration, method counts, and source hashes are
  recorded; no inference defaults were changed (#5, RR-010).
- `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), linked from `README.md` and
  `CONTRIBUTING.md`.
- Third panel in the paper figure covering the heteroskedastic engine, so every engine
  appears once in the role it is designed for. It uses clustered data with unequal
  cluster variances (14 clusters of 10, SDs spanning 0.4 to 2.0) rather than the
  constant-variance datasets of panels A and B, where heteroskedasticity-robust and IID
  intervals coincide for a mean.

### Changed

- **Temporal engine default is now autoregressive GLS rather than Newey--West HAC.**
  Measured coverage against a nominal 0.900 on AR(1) data with n = 120 improves from
  0.787, 0.715, and 0.485 to 0.873, 0.860, and 0.858 at rho = 0.5, 0.7, and 0.9. The
  estimator applies a Marriott--Pope/Kendall bias correction to the autoregressive
  coefficient and a Student-t critical value at Bartlett's effective sample size. Pass
  `method="hac"` to restore the previous estimator. See RR-003 in
  `docs/review_register.md`.
- `TemporalTOST` now averages replicated time points before fitting instead of warning
  about them, because the engine models a single series. A warning is still issued when
  time points carry unequal numbers of observations, since the estimand then shifts.
  `require_unique_times=True` continues to reject such input.

### Fixed

- Temporal inference rejects missing responses and time labels before aggregation,
  rather than silently omitting observations. Errors identify the column and row
  labels through both the engine and `run_tost` (#4, RR-009).
- The AR(1) GLS code path was unreachable and the paper described it as available
  (RR-005). It is now the default and is covered by tests.

## [0.17.0] - 2026-09-20

### Added

- `TOSTResult.summary()` renders a human-readable equivalence decision table covering
  the primary engine, sensitivity analyses, and the bootstrap sanity check. `run_tost`
  now returns a `TOSTResult`, which is a `dict` subclass, so existing dictionary access
  is unchanged.
- `engine="heteroskedastic"` is now a first-class `run_tost` option. It uses HC3 robust
  inference, or cluster-robust wild bootstrap inference when `cluster` is supplied.
  Previously this engine was reachable only through the sensitivity output.
- `plot_ci()` draws a report-ready matplotlib figure comparing confidence intervals
  across engines, with the equivalence margins marked and bars colored by decision.
  It accepts either a `run_tost` result or a `{label: DataFrame}` mapping.
- `WorkflowOptions.max_lag` overrides the Newey–West truncation lag used by the
  temporal engine. It accepts an integer, or `"auto"` to select the lag from the sample
  size via the Newey–West (1994) plug-in rule, exposed as `auto_hac_lags()`.
- Worked example documenting a full SAV method-equivalence analysis, in
  `docs/sav_worked_example.md`, reproducible via `scripts/sav_worked_example.py`.
- Monte Carlo and analytical validation of confidence-interval coverage for the IID and
  cluster engines. The IID interval is verified to match the closed-form Student-t
  interval exactly; simulated coverage is 0.892 (IID engine on IID data) and 0.907
  (cluster engine on clustered data) against a nominal 0.900. The same simulation
  records the motivating failure quantitatively: applying the IID engine to clustered
  data yields only 0.613 coverage.
- `RobustLocationTOST` accepts `stat="trimmed_mean"` with a configurable `trim`
  fraction (removed from each tail), surfaced through
  `WorkflowOptions.robust_location_trim`. The trim fraction interpolates between the
  sample mean (`trim=0.0`) and the median, so the robust check is no longer limited to
  the median or a hard-coded 20% trim.
- Figure in `paper.md` comparing engine confidence intervals on a shared synthetic
  dataset, reproducible via `scripts/make_paper_figure.py`.
- This changelog.

### Changed

- **Breaking:** the temporal engine now selects its Newey--West truncation lag from the
  sample size by default (`hac_lags="auto"`) instead of using a fixed lag of `4`. The
  fixed lag under-smoothed long series and over-smoothed short ones. Pass
  `max_lag=4` (or `TemporalTOST(..., hac_lags=4)`) to reproduce earlier results.

- The paper affiliation now names the operating legal entity, matching the copyright
  holder in `LICENSE`.

### Fixed

- The temporal engine returned different confidence intervals for the same data
  supplied in a different row order. Rows sharing a time value were ordered
  arbitrarily, and the Newey--West autocovariances depend on that order, so results
  were not reproducible across platforms. Observations are now ordered deterministically
  and the engine warns when time values are tied, because HAC inference assumes a single
  sequence indexed by time. Pass `require_unique_times=True` to make tied times an
  error. See `docs/review_register.md` (RR-001).

- `RobustLocationTOST` silently fell back to the sample mean when given an unrecognized
  `stat`, so a typo such as `"mediam"` returned a mean-based result labelled as robust.
  Unknown statistics and out-of-range trim fractions now raise `ValueError`.

- The spatial, spatiotemporal, and building-aware engines now raise an informative
  `ValueError` naming the offending column and rows when coordinate columns contain
  NaN or infinite values. Previously such input surfaced as an opaque
  `KeyError: 'theta_log'` from inside the covariance optimizer.

### Notes

- The default temporal truncation lag remains `4`; `max_lag` is opt-in so that results
  from earlier versions stay reproducible.

## [0.15.0] — 2026-06-22

First public release of the packaged project.

### Added

- BSD-3-Clause license, with the Alliance for Energy Innovation, LLC as copyright
  holder.
- Zenodo metadata (`.zenodo.json`) and an automated release workflow for minting DOIs,
  including manual dispatch and backfill for existing release tags.
- Cleaned demonstration notebooks, relocated into `notebooks/`.
- Deterministic synthetic regression baselines in the test suite.
- GitHub Actions workflow running the test suite on Python 3.10 and 3.11, later moved
  to run through Pixi.
- `pixi` manifest so repository environments are managed reproducibly.
- JOSS paper sources (`paper.md`, `paper.bib`) tracked in the repository.

### Changed

- Packaging metadata updated to a PEP 639 SPDX license expression.
- `rpy2` documented and declared as an optional dependency.
- `nbformat` moved from runtime to optional notebook dependencies.

## Archive era (v0.1 – v0.19, reconstructed)

### [0.19] — 2026-03-19

- Reworked the parameter-optimization utilities and parameter I/O for the synthetic
  data generators; added data-generation tests.
- Follow-up archives addressed JOSS readiness items, including further work on the
  spatial engine.

### [0.18] — 2026-03-19

- Added the automated `pytest` suite covering the IID, cluster, temporal, spatial, and
  spatiotemporal engines, the workflow, and the public API surface.

### [0.17] — 2026-03-19

- Large consolidation across every engine and the workflow, and introduction of the
  structured synthetic data generation package (`data_gen`) with per-engine parameter
  optimization utilities.

### [0.13] – [0.15] — 2026-03-05 to 2026-03-17

- Substantial revisions to the bootstrap machinery and supporting notebook tooling.

### [0.2] – [0.12] — 2026-03-03 to 2026-03-04

- Iterative development of the spatiotemporal engine and the bootstrap module,
  including repeated simplification of the spatiotemporal covariance fitting path.

### [0.1] — 2026-03-03

- Initial implementation: IID, cluster, temporal, spatial, and spatiotemporal TOST
  engines; heteroskedastic and robust-location sensitivity engines; bootstrap and
  diagnostics modules; the `run_tost` workflow; and visualization helpers.
