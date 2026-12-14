# Changelog

Notable changes to CycleWalk.jl. Releases before 0.2.8 are described on the
[GitHub releases page](https://github.com/jonmjonm/CycleWalk.jl/releases).

## 0.2.10

### New features

- Multi-member districts. A seat vector (`set_district_seats!`, or `[plans] district_seats` in the TOML config) gives each district a number of seats, and its population window scales with that number. The two-tree cycle walk and the BUD walk support it, and runs can be extended or restarted from a checkpoint. See "Multi-member districts" in `docs/run_cyclewalk_toml.md` and `examples/toml/param_nc_seats.toml`. (#45)
- `[plans] initial_plan` starts a TOML run from a plan in a CSV file, with or without seats. (#45)
- `BudDistrictCountDiagnostic` records how many districts each proposed and accepted BUD walk move involves. The TOML runner turns it on with `run.run_diagnostics`. (#45)

### Limits of multi-member districts

- The population windows of different seat counts must not overlap.
- The AIS, annealed SMC and parallel tempering runners refuse `district_seats` and `initial_plan`.
- The energies built by `build_coi_score` and `build_mcd_score` cannot be used with `district_seats`.

### Performance

- The BUD walk is faster. (#45)
- Cross-district edges are stored with a concrete type, `CrossDistrictEdge`, which speeds up the BUD walk further. (#47, merged through #45)

### Fixes

- `relabel_districts!` now matches node keys as strings. (#45)

### Tests

- Loosened the limit of an annealed SMC distribution check that could fail by chance. (#50)

## 0.2.9

### Fixes

- `get_target_vra_districts` now works. It threw an `UndefVarError`, so `build_performant_vra_score` and `build_performant_vra_report` also failed when the district target was derived from population columns (`num_dists`, `total_pop_col`, `mino_pop_col`) instead of given as `target_districts`. (#48)

### Examples

- New `examples/run_vra_nc.jl` samples North Carolina congressional, upper or lower chamber plans with a VRA performance score based on the 2016 and 2020 presidential elections. (#48)

### Tests

- Added tests for the VRA score, report and district target. (#48)

## 0.2.8

### New features

- Annealed importance sampling (AIS) and annealed SMC atlases now record `"map weights" => "logarithmic"` in their parameters, marking each map weight as the natural log of an unnormalized importance weight. MCMC and parallel-tempering atlases are unchanged. (#42)
- Annealed SMC records its own estimate of log(Z_target/Z_base) in the atlas header as `"chain.logZ"`. The header is now written when annealing ends, so a run stopped partway leaves no header. (#42)
- AIS atlases can be extended: `annealed_importance_sampling!` takes `first_sample` and `base_burn_in`, `run_ais_toml.jl` can checkpoint its base chain, and the new `examples/run_ais_extend.jl` adds samples by continuing that chain. See "Adding samples" in `docs/run_ais_toml.md`. (#43)

### Fixes

- `run_asmc_toml.jl`: `--gamma-start` and `--iso-start` now set the starting weight of their energy. Before, they were ignored unless the config referred to them, so the run started from zero with no warning. The run now stops if a flag could have no effect. (#41)
