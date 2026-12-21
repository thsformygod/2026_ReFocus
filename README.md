# ReFocus — final paper configuration (`p23v10_f25`)

Public code for **ReFocus**, the peak-band spectral-energy motion-correction method described in:

> S. Zheng, Q. Sun, "Moving the CTF into the search: peak-band spectral energy as the
> objective for cryo-EM motion correction", *Journal of Structural Biology* (2026).

**Release `v1.0.0` is the final configuration used for the paper.** Its authoritative
implementation is the 14-file `p23v10_f25` source archive in [`final/`](final/), together
with the parameterized driver in [`scripts/`](scripts/). The pre-existing `codes/` tree and
`docs/README_p23v11_cn.md` are an earlier public snapshot retained unchanged for history;
they are **not** the final paper configuration. Use `final/` and the `v1.0.0` tag.

## Final configuration (`p23v10_f25`)

`p23v10_f25` starts from the `p23v10` legacy behavior. Its defaults remain legacy:
the final behavior is enabled **only by the explicit flags below**.

The final version contains two changes:

1. **Phase 2: M4 dev guard with a self baseline.** The M4 energy kernel supports a fixed
   reference baseline (`ref`) and a self baseline that subtracts
   `gamma × min(current-spectrum full band)` at each peak band. With `--m4-dev-guard`,
   phase 2 first evaluates the `ref` solution. If the preconditions pass
   (`anchored`, at least 6 bands, `S/ref_min > 0.20`, and range ratio `< 0.8`), it tries
   `self` with `gamma = 1.10` and accepts that solution only when it remains anchored
   and `dev_med(self) < dev_med(ref)`; otherwise it keeps the `ref` result. The patch
   baseline follows the same accept/fallback decision.
2. **Phase 3: sharper PatchField fusion.** The PatchField weight is
   `exp(-fuse_r × normalized_distance)` with `fuse_r = 25` instead of the legacy `100`.
   The same value is used for every dataset.

### Exact flags for the final configuration

Append these flags to the author's phase-2 invocation (the full dataset-specific driver
is provided below):

```text
--kernel-energy m4 --m4-baseline ref --m4-dev-guard \
--m4-dev-min-bands 6 --m4-dev-sref-min 0.20 --m4-dev-ratio-max 0.8 \
--m4-self-gamma 1.10
```

Pass this flag to phase 3:

```text
--fuse-r 25
```

The final phase-2 configuration deliberately starts with `--m4-baseline ref` and lets
`--m4-dev-guard` choose the self baseline. It is **not** equivalent to simply passing
`--m4-baseline self`. Omitting `--m4-dev-guard` or `--fuse-r 25` leaves legacy behavior
(`--fuse-r` defaults to 100; the guard defaults to off).

The key implementation locations are listed in
[`docs/SOURCE_PROVENANCE.md`](docs/SOURCE_PROVENANCE.md).

## Requirements

- Python 3.11+ (offline validation used Python 3.11.9)
- CPU-only scientific stack: `numpy`, `scipy`, and `tifffile` (the last is needed by
  phase 1). Versions used in the release validation are pinned in
  [`requirements.txt`](requirements.txt).
- Enough RAM and disk for the input movie and its depth cache. The authors' final batch
  configuration requested 12 FFT workers and 48 GB per movie. No imaging data or fitted
  results are included in this repository.

```bash
python -m pip install -r requirements.txt
```

## Recommended invocation: one movie, phase 1 → phase 2 → phase 3

[`scripts/run_refocus_f25.sh`](scripts/run_refocus_f25.sh) is a site-neutral,
parameterized version of the author's final-run driver. It runs `_s1prep.py` (unless a
precomputed S1 `.npy` already exists), phase 2 with **all final flags**, and phase 3 with
`--fuse-r 25`.

```bash
bash scripts/run_refocus_f25.sh \
    --uid my_movie \
    --tif /path/to/my_movie.tif \
    --outdir /path/to/results/my_movie \
    --pixel-size 0.26 --kv 300 --cs-mm 2.7 --output-bin 4 \
    --fft-workers 12
```

The paths, UID, and microscope parameters above are placeholders/illustrative values;
supply the values for your own movie. `--output-bin` must be 1, 2, or 4. To reuse an
existing phase-1 cache, pass `--s1-npy /path/to/my_movie.s1.npy` instead of `--tif`.
Run `bash scripts/run_refocus_f25.sh --help` for all options.

Outputs are written below the chosen `--outdir`: an S4 reconstruction
`<outdir>/<uid>_S4_output.mrc`, phase-2/3 arrays and JSON reports, and console logs in
`<outdir>/logs/`. The wrapper encodes the actual final-run settings: 2.0 Å search pixel,
group sizes 1/4, 8 global and 6 patch rounds, 5×5 patch grid, template kernels with
automatic defocus, `--no-intermediates`, phase-3 stride 16/block 512/float32 fields and
single-process execution. See [`scripts/README.md`](scripts/README.md) for the complete
mapping and for the explicit Python commands if you prefer not to use the wrapper.

## Offline checks

From the repository root, without any movie data:

```bash
python final/_m4_energy.py                 # synthetic M4 ref/self scoring self-test
python final/RefineCPU_phase2_run_02_v02_smooth_patch_fast.py --help
python final/RefineCPU_phase3_run_02_v02_fast.py --help
python -m compileall -q final               # compile all 14 Python files
(cd final && sha256sum -c manifest.sha256) # verify the 14 final source files
```

For `v1.0.0`, these offline checks passed in a fresh clone of the released commit:
all 14 files compiled, the M4 self-test passed, both final entry points exposed their
CLI help, and every source hash matched the manifest. **No end-to-end run on real
cryo-EM movies was performed as part of the code-release validation**; the paper's
scientific results are not re-derived by these checks.

As an integration smoke test only, a deterministic 8-frame 128×128 synthetic stack was
also passed through the full wrapper; phase 1, phase 2 and phase 3 completed and wrote
an MRC output. Its guard prefilter returned `pre=false` (fallback to `ref`), so this toy
test does not exercise the accepted `self` branch or establish scientific accuracy.

### Files that are not final entry points

The 14 files are kept byte-identical to the authoritative archive, including some
historical research/benchmark helpers. A few unused helpers contain developer-workstation
defaults or import historical template modules that are not part of this public release.
In particular, `_run_one.py` does not expose the final guard or `--fuse-r` flag, and
`_selftest.py` is not self-contained here. Use the phase-2 and phase-3 entry points via
the wrapper above, not those auxiliary files. The presence of a file in `final/` does not
mean it was used in the final production invocation.

## Source layout

| File in `final/` | Role |
|---|---|
| `RefineCPU_phase2_run_02_v02_smooth_patch_fast.py` | Final phase-2 entry point; CLI, M4 dev guard, alignment/fusion and JSON reports |
| `RefineCPU_phase3_run_02_v02_fast.py` | Final phase-3 entry point; PatchField fusion (`--fuse-r`) and S4 MRC output |
| `_m4_energy.py` | M4 scoring kernel, `ref`/`self` baselines, `SELF_GAMMA`, runnable synthetic self-test |
| `RefineCPU_P23_v8_ablation_SNR_plus_02_v02.py` | Numerical backend imported by phase 2 |
| `_beff_core.py` | Alternative B_eff kernel helper imported by phase 2 (not the final kernel) |
| `_s1prep.py` | Phase 1: raw TIFF stack → in-depth `.npy` memory-mapped cache |
| `_run_one.py` | Historical convenience runner; lacks the final flags, not supported for f25 |
| `_selftest.py` | Historical equivalence harness; depends on template modules not shipped here |
| `_cfg.py` | Historical experimental dataset/config table with local workstation defaults |
| `_bench_equiv.py` | Historical benchmark helper |
| `_bench_p3.py` | Historical phase-3 benchmark helper |
| `_calib_score.py` | Historical score-calibration helper |
| `_check_field_real.py` | Historical phase-3 field diagnostic helper |
| `_score_all.py` | Historical score-aggregation helper |

`final/manifest.sha256` lists the 14 source hashes. It preserves the source entries of
the authors' authoritative `p23v10_f25` manifest; the archive-internal documentation
entries are not redistributed here. See [`docs/SOURCE_PROVENANCE.md`](docs/SOURCE_PROVENANCE.md)
for provenance details and [`docs/RELEASE_NOTES_v1.0.0.md`](docs/RELEASE_NOTES_v1.0.0.md)
for the release summary.

## Data and license

No raw movies, fitted displacement fields, or reconstruction outputs are included.
ReFocus and this release are distributed under the MIT License; see [LICENSE](LICENSE).
If you use this code, please cite the paper above.
