# Coverage benchmark: spatial and spatiotemporal engines

Generated 3 December 2026 by `scripts/coverage_benchmark.py`.

Regenerate with:

    pixi run -e test python scripts/coverage_benchmark.py

## Result

Nominal coverage is 0.900, the $(1 - 2\alpha)$ level the TOST decision rule uses at $\alpha = 0.05$. The true mean paired difference is 0.15 by construction.

Prespecified diagnostic: absolute deviation from nominal must not exceed 3.5 nominal Monte Carlo standard errors. At 300 replicates, the tolerance is 0.061. This is a finite-study diagnostic, not a guarantee of calibration.

| engine | replicates | coverage | Monte Carlo SE | mean CI width | s/fit | diagnostic |
|--------|-----------:|---------:|---------------:|--------------:|------:|------------|
| spatial | 300 | 0.920 | 0.017 | 0.622 | 4.00 | pass |
| spatiotemporal | 300 | 0.867 | 0.017 | 0.465 | 0.31 | pass |

Estimator path exercised, taken from the `method` column:

- spatial: Matérn GLS (profile Gaussian ML) + LR CI (300 replicates)
- spatiotemporal: Joint separable spatiotemporal ML (AR1 ⊗ Matérn) + Parametric bootstrap CI (B=400) (300 replicates)

## Design

- Replicates per engine: 300, seeds `0 .. 299`.
- Spatial: 10 clusters of 6 points (n = 60), length scale 0.5, field SD 0.8, nugget SD 0.2.
- Spatiotemporal: 18 sites x 8 times (n = 144), length scale 0.6, AR(1) rho = 0.5, spatial SD 0.8, observation SD 0.2.
- Both engines use their default GLS configurations. The population mean
  difference is constant across observations; realized sample means vary.
- Spatial arm-specific measurement fields have SD 0.8 and correlation 0,
  so spatial dependence survives differencing. The old study omitted these
  fields: its shared spatial baseline canceled, leaving independent noise.
- The spatiotemporal generator sets between-arm field correlation to
  `clip(1 - 0.9 * abs(rho), 0.05, 0.95)` (0.55 here).
- The spatial generator uses a squared-exponential covariance while the engines
  fit a Matern model, so coverage is measured under a misspecified covariance
  function rather than a matched one.
- Spatial fits profile the full default smoothness grid `(0.5, 1.5, 2.5)`
  and use profile likelihood-ratio intervals. Balanced spatiotemporal fits
  use the default conditional parametric bootstrap, with fitted covariance
  held fixed across bootstrap draws; covariance uncertainty is not refitted.

## Exact configuration

```json
{
  "alpha": 0.05,
  "margins": [
    0.5
  ],
  "true_mu": 0.15,
  "replicates": 300,
  "seed_start": 0,
  "mc_z": 3.5,
  "spatial_design": {
    "n_clusters": 10,
    "points_per_cluster": 6,
    "length_scale": 0.5,
    "field_sd": 0.8,
    "nugget_sd": 0.2,
    "meas_field_sd": 0.8,
    "meas_shared": 0.0,
    "cluster_radius": 1.0,
    "baseline_global": false,
    "meas_global": false,
    "center_global_meas_field": false,
    "cluster_center_sd": 0.0,
    "meas_length_scale": null,
    "cluster_center_length_scale": null
  },
  "spatiotemporal_design": {
    "n_space": 18,
    "n_time": 8,
    "length_scale": 0.6,
    "rho": 0.5,
    "spatial_sd": 0.8,
    "obs_sd": 0.2,
    "domain": [
      -2,
      2,
      -2,
      2
    ]
  },
  "spatial_config": {
    "nu_grid": [
      0.5,
      1.5,
      2.5
    ],
    "per_cluster_nugget": true,
    "verbose_diagnostics": false,
    "point_estimator": "gls"
  },
  "spatiotemporal_config": {
    "nu_grid": [
      0.5,
      1.5,
      2.5
    ],
    "per_cluster_nugget": true,
    "min_time_n": 8,
    "verbose_diagnostics": false,
    "joint_regularize": true,
    "reg_lambda": 1.0,
    "tau_ratio_min": 0.02,
    "phi_max": 0.995,
    "rho_max_factor": 3.0,
    "var_scale_target": 1.0,
    "var_scale_log_tol": 2.0,
    "var_scale_weight": 1.0,
    "se_ratio_max": 8.0,
    "se_ratio_weight": 2.0,
    "mu_ci_method": "parametric_bootstrap",
    "mu_timeblock_L": null,
    "mu_timeblock_circular": true,
    "mu_timeblock_center": true,
    "mu_timeblock_ci_style": "symmetric",
    "mu_timeblock_adapt_by_phi": true,
    "mu_timeblock_L_factor": 2.0,
    "mu_timeblock_refit_cov": false,
    "mu_timeblock_refit_maxiter": 120,
    "mu_bootstrap_B": 400,
    "mu_bootstrap_seed": 12345,
    "point_estimator": "gls",
    "require_balanced": false
  }
}
```

## Source provenance

- Base revision: `13615b5d1aced16761b96f25754bd9d688272bdd`
- Source SHA-256 values identify the exact files, including uncommitted changes:

```json
{
  "scripts/coverage_benchmark.py": "ae2630c7e9c8be982bc4a4e6bac2530340fbe7421dd9fc2bf7de5e8771af3123",
  "pyTOST/__init__.py": "09b51e128f60ff5a61b6f141dabbea82d8a4fe313f4b7057dd2b22797e404783",
  "pyTOST/bootstrap.py": "f8278d3c9949ab7535cbadb86fc62b9f7d7e0e1eb31950aa25ded21146e5d5c2",
  "pyTOST/data_gen/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "pyTOST/data_gen/notebook_utils.py": "d95bbda46a0978e36ed7b41175780db9c6e33a1b2cda03b3ab1a7140facaaa34",
  "pyTOST/data_gen/optimize_cluster_params.py": "14cf2379e18cfb7c909571cd23d9b4f72a53078b2160c5ab672d3d84be9dc48b",
  "pyTOST/data_gen/optimize_spatial_params.py": "e1c894a9ff85ce0bde845aed613f945a040d3b1d452a87fcd9827b2d8d0f3dc2",
  "pyTOST/data_gen/optimize_spatiotemporal_params.py": "09a520cb24d5b5c729e2b217d5865d51c5b789f79a860603350f7b92b14302c2",
  "pyTOST/data_gen/optimize_temporal_params.py": "8237353a6037a14aac1e6cf36d44f84a57bb48803982cba734f1bb582401a2c6",
  "pyTOST/data_gen/params_io.py": "0dbd5c7095e272a99fb942259175e701c79f8fa486d88bea240767a7f848fef9",
  "pyTOST/data_gen/synthetic_tost_data.py": "0f9782a58f9b0499be8bef8d81704dbee605799997e3992412843b4df5c51302",
  "pyTOST/diagnostics.py": "a8be3159ad6c9900d9ddd970d4d1df32255f0e788e5627d9e34aadbea3e89e8a",
  "pyTOST/engines/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "pyTOST/engines/building_aware.py": "279953655d7237f67b72d3024579baa4fa37fb6ee53b33c62bff1f82eaeed663",
  "pyTOST/engines/cluster_tost.py": "4a2ce0755020ec9112ac0a7d1202030d929fc12e97b459fec1b37969d1e80aa0",
  "pyTOST/engines/heteroskedastic_tost.py": "aedeb4b34fc62936a7aec9587482dd3b9b85a9ed5bf2c5213fad107dcece38c5",
  "pyTOST/engines/iid_tost.py": "b20ff5ed3b56326158b657e15c118688dd4de30659a3c6af7f959a2fdcff5a54",
  "pyTOST/engines/robust_location_tost.py": "34bf8a59328405f9ff3dcca229251c193d28fcdfe9297ddcf20dd92669ca3750",
  "pyTOST/engines/spatial_tost.py": "9cbd1c6ead478c6c2ad90ddcad57bc21a0173d89c53d955fdbf82123f27c6de2",
  "pyTOST/engines/spatiotemporal_tost.py": "d95f9a1cdf62764dbb18e3e34e0f43eb4f47044c8e71ae4e3461b1be35760077",
  "pyTOST/engines/temporal_tost.py": "6deff68ffff31a771305706fad7d790b3be85e71316d44db83a9e09b3c62edb9",
  "pyTOST/fewcluster.py": "fcfef71b398e3d1ec41a0a7dd5430b1f45932aafe2621302f1e08f118816424c",
  "pyTOST/mcp/__init__.py": "f1b42d92f1a0e8436a78cd112446bc6b75e0407aa4164220ea56fb14f4125d31",
  "pyTOST/mcp/__main__.py": "b578e2e20f7f1997ae891c127fc5f9a65d7a4d348d61b7bdb016570fad6b0867",
  "pyTOST/mcp/content.py": "8e51a97f91d3570d2eff5906c62dffca794df44468bf8319792445425654795c",
  "pyTOST/mcp/server.py": "b08e16b963f9a952b7e3bac66edcfacf084676c00309842ad8c1c5b2b1ea25fa",
  "pyTOST/results.py": "15caf4ef64c1a750cfe9007c53607b6362b88afebcc0cf7e8aa9340bb12727e6",
  "pyTOST/validation.py": "2202dd834297c98db61578d03ae6b69904c7014ee42b4489e26aa0d0f3068beb",
  "pyTOST/visualize.py": "13031f05fcbb8ecbcf29a350b25621025f5884c837480534290a325932462db4",
  "pyTOST/workflow.py": "fa3f9b3fd2e54029e545d0d92cbeb0a6d3dd891cf7d787dc0894c454d91c6645"
}
```

## Environment

- pyTOST 0.17.0
- Python 3.14.3 on Darwin arm64
- NumPy 2.5.1, pandas 3.0.3
