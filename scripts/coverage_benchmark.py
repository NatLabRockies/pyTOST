"""Monte Carlo coverage study for the spatial and spatiotemporal engines.

The test suite validates coverage for the IID, cluster, and temporal engines on every
commit. The spatial engine cannot join them: each replicate fits a Gaussian process by
profile maximum likelihood, and the cost is driven by the optimizer rather than by the
sample size, so a defensible study takes minutes rather than seconds. This script runs
that study offline and writes a dated artifact so the result is auditable without
rerunning it.

Both engines use their shipped default configurations. Each observation has the same
population mean difference ``delta``; the target is that constant mean, not the
realized sample mean. Spatial measurement fields are independent between arms so
dependence survives subtraction.

Note that the spatial generator draws from a squared-exponential covariance while the
engines fit a Matérn model. Coverage is therefore measured under a misspecified
covariance function, which is the honest test: it does not reward the estimator for
sharing a parametric form with the generator.

Run with::

    pixi run -e test python scripts/coverage_benchmark.py
    pixi run -e test python scripts/coverage_benchmark.py --replicates 50   # quick check
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from pyTOST import (
    SpatialConfig,
    SpatialTOST,
    SpatioTemporalConfig,
    SpatioTemporalTOST,
)
from pyTOST.data_gen.synthetic_tost_data import (
    generate_spatial_clusters,
    generate_spatiotemporal,
)

ALPHA = 0.05
NOMINAL = 1 - 2 * ALPHA
MARGINS = [0.5]
TRUE_MU = 0.15
REPLICATES = 300
MC_Z = 3.5

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "coverage_benchmark.md"
ROOT = OUTPUT.parents[1]

SPATIAL_DESIGN = {
    "n_clusters": 10, "points_per_cluster": 6, "length_scale": 0.5,
    "field_sd": 0.8, "nugget_sd": 0.2, "meas_field_sd": 0.8,
    "meas_shared": 0.0, "cluster_radius": 1.0, "baseline_global": False,
    "meas_global": False, "center_global_meas_field": False,
    "cluster_center_sd": 0.0, "meas_length_scale": None,
    "cluster_center_length_scale": None,
}
SPATIOTEMPORAL_DESIGN = {
    "n_space": 18, "n_time": 8, "length_scale": 0.6, "rho": 0.5,
    "spatial_sd": 0.8, "obs_sd": 0.2, "domain": (-2, 2, -2, 2),
}


def _long_to_diff(long_df: pd.DataFrame, index_cols: list[str]) -> pd.DataFrame:
    """Pivot a two-arm long frame into paired differences (arm B minus arm A)."""
    wide = long_df.pivot_table(index=index_cols, columns="arm", values="y").reset_index()
    wide.columns.name = None
    wide["diff"] = wide["B"] - wide["A"]
    return wide


def spatial_replicate(seed: int) -> pd.DataFrame:
    long_df, _meta = generate_spatial_clusters(
        delta=TRUE_MU, seed=seed, **SPATIAL_DESIGN
    )
    return _long_to_diff(
        long_df, ["sample_id", "group_id", "x", "y_sp"]
    ).rename(columns={"group_id": "cluster_id", "y_sp": "ycoord"})


def spatiotemporal_replicate(seed: int) -> pd.DataFrame:
    long_df, _meta = generate_spatiotemporal(
        delta=TRUE_MU, seed=seed, **SPATIOTEMPORAL_DESIGN
    )
    df = _long_to_diff(long_df, ["sample_id", "x", "y_sp", "t"]).rename(
        columns={"y_sp": "ycoord", "t": "time"}
    )
    # Each distinct coordinate pair is one site, which is the clustering unit here.
    sites: dict[tuple[float, float], int] = {}
    df["cluster_id"] = [
        sites.setdefault(pair, len(sites))
        for pair in zip(df["x"].round(8), df["ycoord"].round(8))
    ]
    return df


def fit_spatial(df: pd.DataFrame) -> pd.Series:
    return SpatialTOST(
        y="diff",
        cluster="cluster_id",
        x="x",
        ycoord="ycoord",
        config=SpatialConfig(),
    ).fit(df, ALPHA, MARGINS).iloc[0]


def fit_spatiotemporal(df: pd.DataFrame) -> pd.Series:
    return SpatioTemporalTOST(
        y="diff",
        cluster="cluster_id",
        time="time",
        x="x",
        ycoord="ycoord",
        config=SpatioTemporalConfig(),
    ).fit(df, ALPHA, MARGINS).iloc[0]


def run_study(name, build, fit, replicates):
    """Estimate coverage over ``replicates`` datasets whose true mean is TRUE_MU."""
    if replicates < 1:
        raise ValueError("replicates must be positive")
    hits, widths = [], []
    methods = Counter()
    started = time.perf_counter()
    for seed in range(replicates):
        with contextlib.redirect_stdout(io.StringIO()):
            row = fit(build(seed))
        low, high = float(row["ci_low"]), float(row["ci_high"])
        if not (np.isfinite(low) and np.isfinite(high) and low <= high):
            raise ValueError(f"{name} seed {seed}: invalid interval [{low}, {high}]")
        methods[str(row["method"])] += 1
        hits.append(bool(low <= TRUE_MU <= high))
        widths.append(high - low)
        if (seed + 1) % 25 == 0:
            print(f"  {name}: {seed + 1}/{replicates}", file=sys.stderr)
    elapsed = time.perf_counter() - started

    coverage = float(np.mean(hits))
    mc_se = float(np.sqrt(NOMINAL * (1 - NOMINAL) / replicates))
    tolerance = MC_Z * mc_se
    return {
        "engine": name,
        "methods": dict(methods),
        "replicates": replicates,
        "coverage": coverage,
        "mc_se": mc_se,
        "tolerance": tolerance,
        "passes": abs(coverage - NOMINAL) <= tolerance,
        "mean_width": float(np.mean(widths)),
        "seconds": elapsed,
        "seconds_per_fit": elapsed / replicates,
    }


def render(results: list[dict], replicates: int) -> str:
    lines = [
        "# Coverage benchmark: spatial and spatiotemporal engines",
        "",
        (f"Generated {date.today().strftime('%e %B %Y').strip()} by "
        "`scripts/coverage_benchmark.py`."),
        "",
        "Regenerate with:",
        "",
        "    pixi run -e test python scripts/coverage_benchmark.py",
        "",
        "## Result",
        "",
        (f"Nominal coverage is {NOMINAL:.3f}, the $(1 - 2\\alpha)$ level the TOST "
        f"decision rule uses at $\\alpha = {ALPHA}$. The true mean paired difference "
        f"is {TRUE_MU} by construction."),
        "",
        (f"Prespecified diagnostic: absolute deviation from nominal must not exceed "
         f"{MC_Z} nominal Monte Carlo standard errors. At {replicates} replicates, "
         f"the tolerance is {MC_Z * np.sqrt(NOMINAL * (1 - NOMINAL) / replicates):.3f}. "
         "This is a finite-study diagnostic, not a guarantee of calibration."),
        "",
        "| engine | replicates | coverage | Monte Carlo SE | mean CI width | s/fit | diagnostic |",
        "|--------|-----------:|---------:|---------------:|--------------:|------:|------------|",
    ]
    for r in results:
        lines.append(
            f"| {r['engine']} | {r['replicates']} | {r['coverage']:.3f} | "
            f"{r['mc_se']:.3f} | {r['mean_width']:.3f} | {r['seconds_per_fit']:.2f} | "
            f"{'pass' if r['passes'] else 'FAIL'} |"
        )
    lines += ["", "Estimator path exercised, taken from the `method` column:", ""]
    for r in results:
        for method, count in r["methods"].items():
            lines.append(f"- {r['engine']}: {method} ({count} replicates)")

    lines += [
        "",
        "## Design",
        "",
        f"- Replicates per engine: {replicates}, seeds `0 .. {replicates - 1}`.",
        (f"- Spatial: {SPATIAL_DESIGN['n_clusters']} clusters of "
        f"{SPATIAL_DESIGN['points_per_cluster']} points "
        f"(n = {SPATIAL_DESIGN['n_clusters'] * SPATIAL_DESIGN['points_per_cluster']}), "
        f"length scale {SPATIAL_DESIGN['length_scale']}, field SD 0.8, nugget SD 0.2."),
        (f"- Spatiotemporal: {SPATIOTEMPORAL_DESIGN['n_space']} sites x "
        f"{SPATIOTEMPORAL_DESIGN['n_time']} times "
        f"(n = {SPATIOTEMPORAL_DESIGN['n_space'] * SPATIOTEMPORAL_DESIGN['n_time']}), "
        f"length scale {SPATIOTEMPORAL_DESIGN['length_scale']}, AR(1) "
        f"rho = {SPATIOTEMPORAL_DESIGN['rho']}, spatial SD 0.8, observation SD 0.2."),
        "- Both engines use their default GLS configurations. The population mean",
        "  difference is constant across observations; realized sample means vary.",
        "- Spatial arm-specific measurement fields have SD 0.8 and correlation 0,",
        "  so spatial dependence survives differencing. The old study omitted these",
        "  fields: its shared spatial baseline canceled, leaving independent noise.",
        "- The spatiotemporal generator sets between-arm field correlation to",
        "  `clip(1 - 0.9 * abs(rho), 0.05, 0.95)` (0.55 here).",
        "- The spatial generator uses a squared-exponential covariance while the engines",
        "  fit a Matern model, so coverage is measured under a misspecified covariance",
        "  function rather than a matched one.",
        "- Spatial fits profile the full default smoothness grid `(0.5, 1.5, 2.5)`",
        "  and use profile likelihood-ratio intervals. Balanced spatiotemporal fits",
        "  use the default conditional parametric bootstrap, with fitted covariance",
        "  held fixed across bootstrap draws; covariance uncertainty is not refitted.",
        "",
        "## Exact configuration",
        "",
        "```json",
        json.dumps({
            "alpha": ALPHA, "margins": MARGINS, "true_mu": TRUE_MU,
            "replicates": replicates, "seed_start": 0, "mc_z": MC_Z,
            "spatial_design": SPATIAL_DESIGN,
            "spatiotemporal_design": SPATIOTEMPORAL_DESIGN,
            "spatial_config": asdict(SpatialConfig()),
            "spatiotemporal_config": asdict(SpatioTemporalConfig()),
        }, indent=2),
        "```",
        "",
        "## Source provenance",
        "",
        f"- Base revision: `{subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}`",
        "- Source SHA-256 values identify the exact files, including uncommitted changes:",
        "",
        "```json",
        json.dumps({
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__).resolve(), *sorted((ROOT / "pyTOST").rglob("*.py"))]
        }, indent=2),
        "```",
        "",
        "## Environment",
        "",
        f"- pyTOST {version('pyTOST')}",
        (f"- Python {platform.python_version()} on {platform.system()} "
        f"{platform.machine()}"),
        f"- NumPy {np.__version__}, pandas {pd.__version__}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replicates",
        type=int,
        default=REPLICATES,
        help=f"replicates per engine (default {REPLICATES})",
    )
    parser.add_argument(
        "--no-write", action="store_true", help="print results without writing the artifact"
    )
    args = parser.parse_args()

    results = [
        run_study("spatial", spatial_replicate, fit_spatial, args.replicates),
        run_study(
            "spatiotemporal",
            spatiotemporal_replicate,
            fit_spatiotemporal,
            args.replicates,
        ),
    ]

    for r in results:
        print(
            f"{r['engine']:16s} coverage={r['coverage']:.3f} "
            f"(nominal {NOMINAL:.3f}, MC SE {r['mc_se']:.3f}) "
            f"{r['seconds']:.0f}s total"
        )

    if not args.no_write:
        OUTPUT.write_text(render(results, args.replicates))
        print(f"\nwrote {OUTPUT}")


if __name__ == "__main__":
    main()
