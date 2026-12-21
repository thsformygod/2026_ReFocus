# Source provenance and final-configuration locations

## What is authoritative

The source of record for release `v1.0.0` is the authors' 14-file `p23v10_f25` archive.
Those 14 `.py` files were copied byte-for-byte to [`../final/`](../final/) and were not
edited, reformatted, or patched for publication. The hashes in
[`../final/manifest.sha256`](../final/manifest.sha256) are the same 14 source hashes from
the authoritative manifest.

The authoritative manifest also contained two documentation entries (an archive README
and an internal preregistration note). Those documents are not included in this public
release: they contain operational notes and unpublished research-process material. The
public manifest retains only the 14 source entries; no source file hash was recomputed
or changed. Its SHA-256 fingerprint (for audit of the released file) is recorded in the
release report accompanying the delivery, not in this repository.

The pre-existing `codes/` directory and `docs/README_p23v11_cn.md` in this repository
are an earlier public snapshot. They are retained unchanged for history and are not
part of the `p23v10_f25` final payload. The top-level README, `.gitattributes`,
`requirements.txt`, `scripts/`, this file, and `RELEASE_NOTES_v1.0.0.md` are new
release documentation/utilities.

## Final phase-2 behavior

- [`_m4_energy.py:42-43`](../final/_m4_energy.py#L42-L43) declares module defaults
  `BASELINE_MODE = 'ref'` and `SELF_GAMMA = 1.10`.
- [`_m4_energy.py:62-64`](../final/_m4_energy.py#L62-L64) selects `baseline_mode` and
  `self_gamma` for each `M4Scorer`.
- [`_m4_energy.py:153-170`](../final/_m4_energy.py#L153-L170) implements the scoring
  formula: `ref` subtracts the fixed per-band reference minimum; `self` subtracts
  `self_gamma × min(current full-band radial spectrum)` at each band.
- [`RefineCPU_phase2_run_02_v02_smooth_patch_fast.py:981-993`](../final/RefineCPU_phase2_run_02_v02_smooth_patch_fast.py#L981-L993)
  defines `--m4-baseline`, `--m4-self-gamma`, `--m4-baseline-level`,
  `--m4-dev-guard`, `--m4-dev-min-bands`, `--m4-dev-sref-min`, and
  `--m4-dev-ratio-max`.
- [`RefineCPU_phase2_run_02_v02_smooth_patch_fast.py:1101-1156`](../final/RefineCPU_phase2_run_02_v02_smooth_patch_fast.py#L1101-L1156)
  runs the initial `ref` anchored M4 solution, evaluates the guard preconditions, runs
  `self` when eligible, accepts it only if `anchored` and `dev_med(self) < dev_med(ref)`,
  and otherwise restores `ref`.
- [`RefineCPU_phase2_run_02_v02_smooth_patch_fast.py:1246-1253`](../final/RefineCPU_phase2_run_02_v02_smooth_patch_fast.py#L1246-L1253)
  selects `self` or `ref` for patch scoring according to the guard's acceptance decision.
- [`RefineCPU_phase2_run_02_v02_smooth_patch_fast.py:1308-1309`](../final/RefineCPU_phase2_run_02_v02_smooth_patch_fast.py#L1308-L1309)
  writes guard diagnostics to `UID_xcf_info.json`. With the exact final flags the
  accepted decision, gamma, and precondition values are in `m4_dev_guard` (the
  top-level `m4_self_gamma` field can be null when the baseline argument is `ref`).

The final guards use: minimum bands 6, `S/ref_min > 0.20`, range ratio `< 0.8`,
`gamma = 1.10`, and strict improvement `dev_med(self) < dev_med(ref)`.

## Final phase-3 behavior

- [`RefineCPU_phase3_run_02_v02_fast.py:192-215`](../final/RefineCPU_phase3_run_02_v02_fast.py#L192-L215)
  defines the `PatchField(..., fuse_r=...)` weighting; line 214 computes
  `exp(-fr × sqrt(d²))` inside the support mask.
- [`RefineCPU_phase3_run_02_v02_fast.py:386-388`](../final/RefineCPU_phase3_run_02_v02_fast.py#L386-L388)
  defines `--fuse-r` with legacy default `100.0`.
- [`RefineCPU_phase3_run_02_v02_fast.py:451-453`](../final/RefineCPU_phase3_run_02_v02_fast.py#L451-L453)
  passes the CLI value to `PatchField`. The final configuration passes `--fuse-r 25`.

## Final invocation in this repository

[`../scripts/run_refocus_f25.sh`](../scripts/run_refocus_f25.sh) is the supported driver.
It supplies every final flag above together with the authors' dataset-independent
final-run settings. [`../scripts/README.md`](../scripts/README.md) expands the exact
phase-2 and phase-3 commands.
