# eigsep_data.calibration

Builders of the calibration products. The readers are
`eigsep_data.products.tcal` (joined to rows by `load_bundle`) and
`eigsep_data.products.noise_source` (`noise_source.load(version)`); these
are the writer half of the same contracts, as `eigsep_data.flagging` is for
the flag product.

| Module | Command | Purpose |
|---|---|---|
| `build_tcal.py` | `eigsep-build-tcal <version>` | Collects the field calibration inputs on their own cadences and writes `derived/tcal/<version>/solutions.npz` and `manifest.json`: RFAMB/RFNON visit spectra (weighted means, masked with the flag product's RFI bits) with their receiver regime, field S11 at plane P on correlator channels, load-thermistor readings, and the noise-source excess `t_ns_k` (assumed, or built from a `noise_source` version). Options from v0006: `t_ns.per_integration` also stores `T_NS`'s linear terms and each noise-source visit's board-minus-load difference, for the reader to evaluate `T_NS` per row; `visit_rejection.comb_mask` / `comb_max_fraction` drops a whole visit an identified comb covers. It computes no temperatures. |
| `validate_tcal.py` | `eigsep-validate-tcal <version>` | Leave-one-out test of linear versus nearest interpolation, a plumbing check through `load_bundle`, comparison with Christian's chain on a reference night, and coverage; writes `validation.json`. |
| `bracket_cost.py` | `eigsep-tcal-bracket-cost <version>` | What wider interpolation limits cost in temperature, and whether the largest hole can be bridged; writes `bracket_cost.json`. The limits in the config come from it. |
| `build_noise_source.py` | `eigsep-build-noise-source <version>` | Runs `eigsep_data.noise_source_bench.measure` on a bench run and writes `derived/noise_source/<version>/` with `products.noise_source.write`. Options from v0003: `choices.exclude_mhz`, `choices.line_lo_mhz` and `choices.realistic`. |
| `r60.py` | — | The R60 VNA's conjugate term and 46.875 MHz step, removed from every S11 reading of a run before the internal OSL; the config entry `s11_corrections` of both builders turns it on. |
| `d5_yfactor.py` | — | Christian's minimal Y-factor chain, vendored from `data-analysis` (58c4c64) with changes that leave its results identical: `calkit` comes from `eigsep_cal`, not `cmt_vna`, and its dB and degC conversions use `eigsep_data.units`. The validation's independent reference, used for no product. |
| `_common.py` | — | Config loading and the packages' commits. Checksums and git state come from `eigsep_data.provenance`, product paths from `eigsep_data.products.base`, times from `to_unix_time` and averaging from `eigsep_data.numerics`. |

**Campaign choices live in the campaign tree, not here.** Each builder reads
`derived/<product>/<version>/config.json` (or `--config`) and records its
path and SHA-256 in the manifest. To start a new version, copy the previous
version's `config.json` into the new directory and edit it. The configs say
why each choice was made.

All four take `--products <campaign tree>` to read the config from and write
into a tree other than the campaign root (e.g. a branch worktree); raw data
come from `EIGSEP_CAMPAIGN_ROOT`. `eigsep_cal` is imported only when a
command runs.

## Recent changes

- 2026-12-22: `r60` and the config entry `s11_corrections` (`tcal` v0006, `noise_source` v0003): `beta`, the conjugate term's line, and `lab_osl`, the lab capture that characterizes the internal standards. The step removed from a reading is partially pooled over the readings of its kind. Each product gets the internal OSL used, `internal_osl.npz`. Configs without the entry rebuild unchanged.
- 2026-12-09: `build_tcal.main` and `build_noise_source.main` take, from Python, `correct` (passed to every `eigsep_cal` `S11.calibrate`, whose hook corrects each raw reading before the internal OSL; needs an `eigsep_cal` with that hook), `osldata` (replaces the packaged internal-OSL file) and `corrections` (required with `correct`; recorded verbatim, as top-level keys of the `tcal` manifest and in the `noise_source` manifest's `provenance`). Without them the calls and products are unchanged.
- 2026-11-25: options for `tcal` v0006 and `noise_source` v0003, all off by default (existing versions rebuild unchanged). `build_tcal`: `t_ns.per_integration` (needs `t_ns.noise_source` and `t_ns.t_off`; the build stops if a kept noise-source visit has no board and load reading within `dwell_s`) and `visit_rejection.comb_mask` with `comb_max_fraction` (the fraction is of the cells the flag product tested); `check_config` refuses options that do not go together before anything is loaded. `build_noise_source`: `choices.exclude_mhz` (fixed masked bands, also left out of the chi2 cut's reference median), `choices.line_lo_mhz` (the persistent-line detector's lower edge, clipped on its 45-235 MHz MAD) and `choices.realistic` (`excess_sigma_k`). `validate_tcal.plumbing` scores the noise-source rows against `T_NS` per row when the product has it.
- 2026-10-21: the builders' own copies of the weighted mean, the complex interpolation onto channels, the product path and the time parser are gone in favour of the package's shared ones; the products they write are unchanged.
- 2026-10-21: the validation's remaining fixed choices are keyword arguments of new functions, with the old values as defaults: in `validate_tcal`, `plumbing(tol_frac=0.05, max_channels_off=50)` (the output keys are built from them, so `channel_fraction_off_5pct` keeps its name) and `coverage(min_channel_fraction=0.99)`; in `bracket_cost`, `bracket_errors(brackets=...)` and `s11_hold_errors(holds=...)`, the spans scored. Output is unchanged.
- 2026-10-21: `bracket_cost`'s matching tolerances are documented keyword arguments with the old values as defaults: `cycles(max_pair_s=300)` pairs a noise-source visit with the load visit of the same cycle, and the new `across_hole(cycle_tol_s=600, s11_tol_s=1800)` sets how closely a comparison span must match the hole's. degC to K goes through `eigsep_data.units.celsius_to_kelvin`. Results are unchanged.
- 2026-10-21: checksums and git state come from `eigsep_data.provenance`, shared with the other product generators, instead of `_common.py`; manifests are unchanged.
- 2026-10-20: added: the `tcal` builders moved from `data-analysis/scripts/marjum-2026-07/tcal/` and the `noise_source` builder from `data-analysis/scripts/marjum-2026-07/noise_source/`, with their campaign choices moved into each version's `config.json`. Rebuilding `tcal` v0004 and `noise_source` v0001 with them reproduces the arrays exactly.
