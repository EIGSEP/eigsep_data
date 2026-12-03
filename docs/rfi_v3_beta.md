# Supported-DPSS RFI products (`v3`, `v4`)

`eigsep_data.rfi_supported` fits a smooth background to an air
autocorrelation and generates a reason-coded exclusion mask. It uses the
ground autocorrelation and their complex cross correlation to detect changes
in coherent emission. Stable coherent structure is absorbed by a robust,
time-smooth cross background rather than being flagged solely because its
absolute coherence is bright.

The background model combines two jointly fitted components. The original
50 ns frequency by 1 mHz time DPSS basis describes the continuum across the
full analysis band. A second, 300 ns frequency basis covers 35--88 MHz and has
one constant-in-time coefficient per spectral mode. It follows stable
low-frequency structure that the broad continuum basis cannot represent,
without giving narrow structure independent freedom in every integration.
The correction is tapered over 5 MHz at both band edges and orthogonalized
against the original frequency basis. Design support and ridge-prior
diagnostics are calculated for the complete combined design.

The corresponding `RFIConfig` fields are
`spectral_correction_halfwidth_s`, `spectral_correction_band_mhz`,
`spectral_correction_taper_mhz`, and
`spectral_correction_svd_cutoff`. Set
`spectral_correction_halfwidth_s=0` to disable the correction for a baseline
comparison.

Released as `v3` on 2026-10-05 (Marjum: `flags@v3`, built as `flags@v3-beta.3`;
memo 006). It was developed as `v3-beta`, and older products and revision strings
keep that name. Name products explicitly, e.g. `flags@v3` and `smooth_model@v3`;
the readers imply no default version. Improvements will be new product versions.

`v4` (algorithm revision `supported-dpss-v4`, the runner's default version)
is v3 with the changes in the sections "MISSING switch rows inferred from
the data" and "Per-input validity" below, and the identified reasons of
bits 12-15 written into the product (section "Bits 12-15").

## Planning and running a campaign

```sh
eigsep-rfi-v4 --data-dir /path/to/campaign/data \
  --files corr_20260716_031155Z.h5 corr_20260716_033323Z.h5 \
  --plan
```

`--data-dir` can be omitted when `eigsep_data.set_campaign_root(...)` or
`EIGSEP_CAMPAIGN_ROOT` configures the campaign. The older positional campaign
root remains accepted. A separately mounted raw directory defaults to writing
`flags/` and `derived/` beside that directory; use `--output-root` to put those
products elsewhere.

The selection is explicit: use inclusive `--files` endpoints, a `--time`
range, or `--all`. `--plan` indexes and prints every pending complete-file
batch without fitting or writing. Inspect that JSON on the processing machine,
then run, for example:

```sh
eigsep-rfi-v4 --data-dir /data/marjum-2026-07/data --all \
  --output-root /data/marjum-2026-07 \
  --resolution-policy /data/marjum-2026-07/curation/antenna_resolution.json \
  --flags-version v4 --model-version v4 \
  --files-per-batch 10 --workers 6 --resume
```

The Marjum filtered files explicitly warn that `header/input_to_ant` is stale.
The runner therefore requires an antenna-resolution policy by default,
discovering `OUTPUT_ROOT/curation/antenna_resolution.json` when no path is
given. The approved `marjum-2026-07-rfi-safe-v1` policy selects ground/air/cross
as 3/4/35 for the 974 phase-B files with a valid 4-to-5 mux copy, and 0/4/04
for all 2,421 phase-C files. It explicitly excludes 1,588 unresolved phase-A
files and 137 phase-B files without a valid cross. The plan reports each rule's
counts and the exact excluded filenames. Policy rejection is never converted
to `missing="skip"`.

`load_bundle(..., resolution_policy=...)` exposes the same behavior to other
consumers while retaining header resolution when no policy is supplied. Passing
`--header-resolution` to the runner is the explicit opt-in to that generic
fallback; it is unsafe for this campaign.

Use a new product version such as `v3-beta.1`. Existing `v3-beta` records were
made under the stale-header contract and cannot be mixed with policy-resolved
records. Both the runner and writer reject a version directory containing a
different or absent policy hash, even with `--overwrite`.

Files are batched only within one UTC filename day, contiguous visit,
integration time, filter phase, and raw-key set. One process owns all batches
for a day, while different days run in parallel. BLAS thread counts default to
one per process to avoid oversubscription. The writer also takes a POSIX file
lock around its atomic payload and manifest updates, so worker completion order
cannot lose records.

The physical antennas are resolved from each HDF5 file independently,
including cross-correlation orientation; the runner does not assume that one
correlator key has the same meaning throughout the range. Use `--set
NAME=VALUE` repeatedly to override `RFIConfig` fields. `--dry-run` fits without
writing. Every product records the exact flagger source hash, numerical
algorithm revision, antenna-resolution policy hash, resolved keys, and matched
rules. `--resume` skips only files recorded in both product manifests with the
same parameters, numerical revision, and resolution policy. Partial or
mismatched products stop with an error. `--overwrite` replaces payloads only
within a policy-compatible product version. Time selections expand the two
endpoint files to their complete row sets because published companions are
whole-file products.

The runner writes the product layouts already consumed by
`Selection.load_bundle`:

- `flags/v3-beta/flags_YYYYMMDD.h5`, dataset
  `mask/<raw filename>/<input key>`, dtype `uint16`
- `derived/smooth_model/v3-beta/<raw filename>`, dataset
  `input_<key>/model`, dtype `float32`

Both version directories contain `manifest.json`. Each raw filename maps to
its source SHA-256 and the SHA-256 of the full parameter set. The flags
directory also contains `flag_bits.json`.

## Point threshold (`point_scale`)

`positive_auto_excess` compares the radiometer-normalized residual
`z = (data/model - 1) sqrt(2 dt df)` with `point_cut` (6 in the report bands,
`other_point_cut` 8 elsewhere). Since revision
`supported-dpss-v3-beta-lowband-2-empirical-point`, `point_scale="empirical"`
(the default) divides `z` by each channel's measured temporal scatter (robust,
from reference cells with `z < fit_clip`, never below 1) before thresholding.
On Marjum data the scatter of `z` on unflagged cells is 1.4-3.4 times the
radiometer level, so the fixed radiometer threshold flagged smooth-model error
as RFI (13-50% of sky cells in `flags@v3-beta.1`; memo 006).
`point_scale="radiometer"` reproduces the earlier behaviour.

## Revision 3 (`supported-dpss-v3-beta-lowband-3-extended`)

Changes made to promote v3-beta to the campaign default (memo 006):

- **Unconverged cross channels.** The cross-background fit is tested for
  convergence per channel. A channel that has not settled after
  `cross_iterations` gets no cross score, so no cross detection; its auto fit
  and detectors stand. Before, any such channel failed the whole batch (57 of
  the 70 failed batches of `flags@v3-beta.1`). The count is in the segment
  diagnostics (`cross.unconverged_channels`).
- **Uneven sampling.** When sample times are not evenly spaced, the DPSS time
  modes are built on an even grid spanning the segment and interpolated to the
  sample times (3 failed batches).
- **CG budget.** `cg_maxiter` 300 to 2000, tolerance unchanged; the failed
  solves had stopped at relative residuals of about 2e-8 against 1e-8.
- **Calibration states.** `extra_states` (default RFNON, RFAMB) are flagged
  against their own backgrounds. Their rows keep bit 0 and gain the RFI and
  support bits; sky rows are unchanged.
- **Channels the background cannot describe.** Where a channel's robust,
  untruncated residual scatter exceeds `max_scatter_ratio` (5) times radiometer
  noise, its cells get the advisory bit 9 `high_scatter` (revision 5; revision 3
  used bit 7). Detection there is weak: in the rotating-antenna raster, where
  the scatter is 8-11 times radiometer noise whatever the time basis, lines
  planted at 20 times radiometer noise were not recovered. Advisory bits are not
  excluded by default (`RFIResult.mask`); `mask_conservative` includes them.
- **Both antennas.** Run once with `--air-antenna box-air` and once with
  `--air-antenna box-gnd --ground-antenna box-air` into the same version; the
  manifest keeps a record per antenna under `antennas`, and `--resume` is per
  antenna.

## Revision 4 (`supported-dpss-v3-beta-lowband-4-daemonless`)

Files with no `metadata/rfswitch` at all were recorded with the switch daemon
off, when the RF switch sat on the antenna (Aaron, 2026-10-04). Their rows are
treated as `daemonless_switch_state` (default `RFANT`) and flagged as sky; the
product manifest records `assumed_switch_state` for each such file. A row
missing inside a file that does carry switch records is not reassigned. In the
Marjum products this covers 1,280 files (319,127 rows, mostly 07-15) that
revision 3 left as non-sky.

## MISSING switch rows inferred from the data (flags v4)

Revision 4's assumption fails where box-air was dead: on 07-17 its 55
daemonless files fall in the battery outage. A MISSING row now counts as
sky only if box-air (`switch_antenna`) shows FM, `fm_excess` (mean over
median power in 88-108 MHz) at least 1.1, inside a stretch of MISSING rows
with no load visit: a 30-300 s run (`missing_visit_s`) below 1.02
(`missing_fm_excess`). Loads read 1.01 and a dead box-air 1.05, so a dead
spell is neither sky nor a visit. Other MISSING rows, in any file, stay
non-sky (bit 0); `assumed_switch_state` lists the files with inferred sky
rows. Box-gnd has no switch board (CHB, 2026-11-22), so in its run every
row is `RFANT` whatever box-air's switch reports; only `switch_antenna`'s
rows follow `rfswitch`. The exception is box-air's S11 sweeps: while its
switch reports a `VNA*` state (`other_antenna_nonsky_prefixes`), box-gnd's
rows keep that state and are non-sky, since the sweep's stepped tone
reaches box-gnd and distorts its background fit.

## Per-input validity (flags v4)

Bit 1 now depends only on the flagged input's own data (finite, positive,
in the tested domain). The other input and the cross gate only the cross
detector: where either is missing or nonpositive the cross score is
undefined and bit 4 is not set, also in a segment with no valid cross
at all. In v3, rows where box-air was dead gave
box-gnd bit 1 on 48 % of its tested pixels (0 % with both live).

## Bits 12-15 (flags v4)

The v4 runner ORs four identified reasons (`eigsep_data.flag_union`) into
each batch's mask before writing it; `flag_bits.json` lists them, and like
every non-advisory bit they are excluded by default. Three campaign
curation files are required inputs, by default under
`OUTPUT_ROOT/curation/` (`--self-emi`, `--comb-rows`, `--dead-reference`),
and their SHA-256 are recorded per file (`curation_sha256`) and checked by
`--resume`:

- bit 12 `identified_self_emi`: `boxair_emi_presence.jsonl` (every file);
- bit 13 `identified_calibration_comb`: `calibration_comb_rows.jsonl`,
  native row ranges per file;
- bit 14 `dead_input`: `dead_input_reference.json`, the median low-band
  power of each antenna's switch states per filter phase over the
  deployment, with MISSING rows inferred as in the run. Write it once
  before the run:

  ```sh
  eigsep-rfi-v4 --data-dir /data/marjum-2026-07/data --all \
    --output-root /data/marjum-2026-07 --write-dead-reference
  ```

- bit 15 `recurring_line`: static (152.10 MHz).

## Bit 11 (flags v5)

Bit 11 `identified_boxair_line` is box-air's own 110.60 MHz line (channel
453), whose strength follows the antenna's roll (memo 006). It is set on
every sky row of box-air's input in phase C and of its ADC mux copy, by
`flag_union.add_line_release`, which writes a new release from an
existing one without rerunning the flagger (`v4` -> `v5`);
`flag_union.check_line_release` checks the result cell by cell against
its base. `rfi.line_excess` measures such a line per row against its
neighbouring channels, and `rfi.trough_signal_loss` prices a channel
mask on injected Gaussian troughs.

## Flag meanings

Every nonzero value except the advisory bit 9 alone means that the cell is
excluded; bit 9 marks cells where detection is weak, for users to apply when they
want a conservative mask. Bits can overlap.

| Bit | Name | RFI evidence |
| ---: | --- | :---: |
| 0 | `non_sky_switch_state` | no |
| 1 | `invalid_input_or_domain` | no |
| 2 | `positive_auto_excess` | yes |
| 3 | `negative_or_model_failure` | no |
| 4 | `cross_change` | yes |
| 5 | `band_group_trigger` | yes |
| 6 | `comb_group_trigger` | yes |
| 7 | `unsupported_background` | no |
| 8 | `guard` | no |
| 9 | `high_scatter` (advisory) | no |
| 11 | `identified_boxair_line` (v5) | yes |
| 12 | `identified_self_emi` | yes |
| 13 | `identified_calibration_comb` | yes |
| 14 | `dead_input` | no |
| 15 | `recurring_line` | yes |

`RFIResult.mask` includes every reason except the advisory bit 9;
`RFIResult.mask_conservative` includes it too. `RFIResult.rfi_mask` includes only the
rows marked as RFI evidence above. A non-sky switch state is flagged over
the entire frequency axis before fitting. Missing or nonpositive inputs and
the untested domain are also excluded.

The public model is NaN wherever bit 7 is set. These cells are not filled by
interpolation: the design-noise and ridge-prior diagnostics say the fit is not
reliably constrained there. The raw extrapolation remains available in the
in-memory `model_raw` result for diagnosis, but is not published as the model.

Selections are split at time gaps and integration-time changes, and each block
is fitted independently. A block containing no sky-state row is returned with
bits 0 and 7 set and a fully NaN model.

The stationary spectral-correction solve uses a Cholesky preconditioner built
from separable mask marginals, restricted to the active tensor and stationary
coefficients. It retains coupling between those coefficients and adds the
existing ridge after restriction. This replaces diagonal preconditioning for
sparse support without changing the fitted objective, `cg_rtol`, `cg_maxiter`,
parameter hash, or numerical algorithm revision. Products record the updated
source hash; already converged products remain resume-compatible. Results need
not be bitwise identical because the iterative solve follows a different path.
Nonconvergence still raises; no relaxed residual threshold is used. The matrix
is coefficient-sized (quadratic storage and cubic Cholesky cost), not a full
time-frequency design matrix.

If initial selection or subsequent robust/refit trimming leaves no more samples
than active fit coefficients, the affected time segment is returned with bit 7
(`unsupported_background`) set everywhere and NaN model/residual arrays.
Switch-state and invalid-input reasons remain explicit; valid sky rows are not
relabeled as non-sky. Diagnostics record the sample count, coefficient count,
and completed solver history. No earlier fit is substituted after support is
lost. Adjacent segments continue normally. Only this specific insufficient-fit
condition is handled: CG nonconvergence and unrelated errors still raise.
This adds outputs for previously failing segments and preserves parameters,
numerical revision, and results of previously successful segments, including
the established no-sky output. Existing successful products remain resumable.

Bounded campaign replay validation (no product writes): batch 0,
`corr_20260714_041043Z.h5` through `corr_20260714_041327Z.h5`, completed
with a maximum of 127 CG iterations; batch 204, `corr_20260716_002210Z.h5`
through `corr_20260716_004130Z.h5`, completed with a maximum of 64. Both
met the existing 1e-8 tolerance on every solve. Batch 98,
`corr_20260715_003217Z.h5` through `corr_20260715_004157Z.h5`, reproduced
the 108-samples/275-coefficients exception during refitting and now returns
an explicitly unsupported segment. These are bounded failure-case checks,
not evidence that every campaign batch will complete.

The campaign runner continues after batch exceptions (including CG, cross-fit,
and irregular-time-axis errors). A failed fit writes no new flags or models,
so missing products indicate unprocessed data, never clean data. Remaining
batches in that day and other day workers continue. This runner change does
not repair irregular time axes or relax any numerical tolerance. Successful
products and their parameter/revision compatibility are unchanged.

Each failure is immediately printed to stderr and appended to
`flags/VERSION/run_reports/RUN_ID/YYYYMMDD.jsonl`. Records contain exact
filenames, batch IDs, exception type/message/traceback, stage (`fit`, `write`,
or `worker`), UTC time, parameters and source/policy provenance. Each invocation
has a new run ID; old reports are historical attempts, not completion markers.
The final JSON reports `completed with failures`, failed filenames/counts, and
successful counts; fractions are null when no batch succeeded. Dry runs print
diagnostics but do not write reports or products. Failure-report write errors
also go to stderr without stopping remaining work.

Resume with the same versions and parameters to skip completed products and
retry missing files. Write-stage failures can leave some products already
written; the existing strict resume checks still reject partial product pairs
and require inspection/repair rather than treating them as complete. Worker
failures report the day's assigned files as unconfirmed; existing manifests
remain the authority for successfully written files. Ordinary worker exceptions
are isolated, but a killed process or exhausted machine can break the process
pool itself; this is not automatic process-pool recovery.
