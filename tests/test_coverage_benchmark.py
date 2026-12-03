"""Checks for the offline study's configuration and measurement contract."""

import numpy as np
import pandas as pd
import pytest

from scripts import coverage_benchmark as benchmark


@pytest.mark.parametrize(
    ("name", "engine", "config"),
    [
        ("fit_spatial", "SpatialTOST", benchmark.SpatialConfig),
        ("fit_spatiotemporal", "SpatioTemporalTOST", benchmark.SpatioTemporalConfig),
    ],
)
def test_study_exercises_default_configuration(monkeypatch, name, engine, config):
    seen = {}

    class Capture:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def fit(self, df, alpha, margins):
            return pd.DataFrame([{"method": "captured"}])

    monkeypatch.setattr(benchmark, engine, Capture)
    getattr(benchmark, name)(pd.DataFrame())
    assert seen.get("config", config()) == config()


def test_spatial_differences_include_an_uncancelled_field(monkeypatch):
    seen = {}

    def generate(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame(), {}

    monkeypatch.setattr(benchmark, "generate_spatial_clusters", generate)
    monkeypatch.setattr(benchmark, "_long_to_diff", lambda *args: pd.DataFrame())
    benchmark.spatial_replicate(0)
    assert seen["meas_field_sd"] > 0
    assert seen["meas_shared"] < 1


def test_study_records_all_methods_and_prespecified_criterion():
    def fit(seed):
        return {"method": f"path-{seed}", "ci_low": 0.0, "ci_high": 0.3}

    result = benchmark.run_study("example", lambda seed: seed, fit, 2)

    assert result["methods"] == {"path-0": 1, "path-1": 1}
    assert result["tolerance"] == pytest.approx(
        3.5 * np.sqrt(benchmark.NOMINAL * (1 - benchmark.NOMINAL) / 2)
    )


@pytest.mark.parametrize("bounds", [(np.nan, 1.0), (0.0, np.inf), (1.0, 0.0)])
def test_invalid_intervals_do_not_count_as_valid_replicates(bounds):
    def fit(seed):
        return {"method": "invalid", "ci_low": bounds[0], "ci_high": bounds[1]}

    with pytest.raises(ValueError, match="interval"):
        benchmark.run_study("example", lambda seed: seed, fit, 1)
