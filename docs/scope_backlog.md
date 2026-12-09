# Scope backlog

Useful work that is out of scope for the slice that discovered it. Items here are not
commitments; they are recorded so the next session can prioritise them from repository
evidence rather than rediscovering them.

---

## SB-001 — Decide how the temporal engine should handle panel data

- **Raised:** 2026-09-20, from `docs/review_register.md` RR-001
- **Status:** Resolved, including documentation follow-up in
  [#2](https://github.com/NatLabRockies/pyTOST/issues/2).
- **Blocking:** No. The immediate reproducibility bug is fixed and the unsound case now
  warns.
- **Affected files:** `pyTOST/engines/temporal_tost.py`, `pyTOST/workflow.py`

`engine="temporal"` applies a Newey--West HAC estimator, which assumes a single sequence
indexed by time. Callers can and do pass panels (several series observed at the same
time points). The engine currently warns and proceeds, treating cross-sectional
replicates as consecutive time points, which does not match the data-generating process.

Options, in increasing order of effort:

1. Reject tied time values by default (`require_unique_times=True`) and direct users to
   the cluster or spatiotemporal engines. Simple and safe, but breaks existing callers.
2. Aggregate to one observation per time point before fitting. Well defined and keeps
   the engine usable on panels, but changes the estimand and discards within-time
   information.
3. Add a panel-aware estimator (Driscoll--Kraay standard errors, or cluster-robust
   inference with time-series correlation within clusters). Statistically the right
   answer for panels, but this is new functionality and needs its own validation.

A decision should also settle whether `run_tost` routes panel data automatically or
requires the user to choose an engine explicitly.

**Reconciled 2026-11-18.** The description above records the original problem, not
current behavior. `TemporalTOST` now defaults to corrected autoregressive GLS,
averages responses within tied time points before fitting, and supports strict
rejection with `require_unique_times=True`. No new panel estimator is required to
close this item. The README now explains the GLS default, explicit HAC selection,
within-time aggregation, its weighting implications, and strict rejection through
the engine class. Engine selection remains explicit.

## SB-002 — Extend coverage validation to the remaining engines

- **Raised:** 2026-09-20, during Month 3 validation work
- **Blocking:** No

`tests/test_ci_coverage.py` validates interval coverage by Monte Carlo simulation for
the IID and cluster engines only. The temporal, spatial, spatiotemporal, and
heteroskedastic engines have correctness tests but no coverage simulation. The spatial
and spatiotemporal engines are the expensive ones to simulate and would need to run
under the `slow` marker, or in a scheduled CI job rather than on every push.

**Resolved 2026-11-05.** Every engine now has coverage validation. The temporal,
heteroskedastic, and spatiotemporal engines run in the test suite; the spatial engine
runs offline via `scripts/coverage_benchmark.py`, which writes
`docs/coverage_benchmark.md`. See RR-003 and RR-007 in `docs/review_register.md` for
the measured numbers and the reason for the offline/CI split.

## Public follow-up tracking

The historical entries above are not new feature commitments. Remaining work:

- [#2](https://github.com/NatLabRockies/pyTOST/issues/2): Resolved. Temporal-engine user
  documentation matches the GLS default and aggregation behavior (SB-001 follow-up).
- [#1](https://github.com/NatLabRockies/pyTOST/issues/1): Reconciled the historical
  schedule and checklist in `JOSS_readiness.md` against completed work and current
  submission criteria.
- [#3](https://github.com/NatLabRockies/pyTOST/issues/3): Investigation complete.
  Public-development start remains unknown; `JOSS_readiness.md` records evidence,
  conditional timing, and the remaining maintainer-owned eligibility gate.

Closed enhancements are not reopened merely to populate the tracker.

## Near-term work identified 2026-11-18

These are evidence-backed follow-ups, not a commitment to manufacture activity.
See RR-009 through RR-011 in `docs/review_register.md` for reproductions and impact.

| Earliest start date | Work | Prerequisite / boundary |
|---|---|---|
| Completed 2026-12-02 | [#4](https://github.com/NatLabRockies/pyTOST/issues/4): Reject missing temporal observations before aggregation (RR-009) | Direct and workflow validation; GLS/HAC and valid time-label regression tests |
| Completed 2026-12-03 | [#5](https://github.com/NatLabRockies/pyTOST/issues/5): Measure default spatial and spatiotemporal interval coverage (RR-010) | Default-path coverage 0.920/0.867; configuration, source provenance, and limitations disclosed |
| 2026-12-09, 09:00 America/Denver | [#6](https://github.com/NatLabRockies/pyTOST/issues/6): Prepare a manuscript-aligned release and revision-specific provenance (RR-011) | Complete #4 and #5 first; maintainer approves version and publication |

The maintainer requested these dates on 2026-11-18: three days, ten days, and
three weeks later, respectively. They are earliest start dates, not completion
deadlines. Work proceeds one issue at a time; unresolved prerequisites delay the
next issue rather than bypassing its checks.

On 2026-12-02 the maintainer requested immediate completion of #4 and moved #5
to tomorrow. Its timer uses 09:00 America/Denver (MST, UTC-07:00), retaining the
previously chosen morning start time. #6 remains scheduled for December 9.

The maintainer clarified #4's start time as **2026-11-21 at 09:00
America/Denver (MST, UTC-07:00)**. A session-local timer was armed for that time;
it must be recreated if the owning session ends or the computer reboots.

This is a recorded plan, not an enabled scheduler. The CLI cannot initiate a new
session on these dates. Until a separately approved execution service is configured,
a maintainer must resume the agent to start the next eligible issue. No package
publication, new statistical method, or dependency change is preapproved by this
schedule.

Eligibility evidence and final author review remain separate maintainer-owned
gates in `JOSS_readiness.md`. These engineering tasks do not resolve them.

### Status check - 2026-12-02

The local and remote default branch remain at `06263a9` (2026-11-18).
Issues #4, #5, and #6 remain open; no implementation progress is recorded since
the schedule was published. There are no active session shell processes, so the
previous timer is no longer running. The cause of its termination is unknown.

- #4 missed its November 21 start and is the next eligible task.
- #5 passed its November 28 start but remains blocked by #4.
- #6 is not due until December 9 and remains blocked by #4 and #5.

The latest published CI result is green at the unchanged schedule commit; it is
not evidence that the outstanding fixes were implemented. This status check does
not change the approved sequence or authorize starting #6 early.

### Scheduled work completed - 2026-12-03

The replacement timer fired at the scheduled 09:00 Mountain start. #4 was already
closed. The #5 study now exercises the shipped defaults with 300 replicates each,
corrects spatial field cancellation, and reports the measured shortfall for the
spatiotemporal path without changing inference defaults. RR-010 and the paper
identify the actual paths and uncertainty. #6 remains scheduled for December 9;
version selection and publication still require maintainer approval.
After #5 closed with passing CI, a replacement session-local timer was armed for
#6 on December 9 at 09:00 America/Denver, retaining the morning-start convention.
It must be recreated if this session ends or the computer reboots.

### Release preparation - 2026-12-09

The timer fired on schedule. #4 and #5 are closed and #6 remains open. On commit
`817188996bd98d8b33c6c1c74f25965a29ca474e`, all 333 tests passed locally and the
published CI run passed. All 30 recorded benchmark source hashes match the current
files. The existing v0.17.0 archive is
[`10.5281/zenodo.22858611`](https://doi.org/10.5281/zenodo.22858611); it does
not include the unreleased corrections.

Build and clean-install validation remain incomplete: `pixi run -e test python -m
build --version` fails because `build` is absent, and the test environment also
lacks `setuptools` and `wheel`. The maintainer must approve adding build tooling to
the repository environment before dependency changes. The maintainer must also
select and approve the release version and separately approve publication.

No tag, package, or archive was published, and #6 remains open. Verify the release
commit, artifact contents, installation, metadata, archive identifier, and CI after
approval. Public-development eligibility and author confirmation of manuscript
claims remain separate gates.
