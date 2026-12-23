# ReFocus production (p23v10_f25_cpuopt)

`v2.0.0` is the current production release and the only production target on `main`.
Earlier research/ReFocus-P trees were removed from `main`; they remain only in git
history and the immutable `v1.0.0` tag for paper reproducibility.

ReFocus estimates and corrects beam-induced motion in cryo-EM movies by scoring
peak-band spectral energy along CTF-predicted bands.

## Production implementation

`p23v10_f25_cpuopt` is the CPU-optimized production version of the final paper
configuration `p23v10_f25`. It adds explicit CPU parallelism only: candidate and
per-patch search plus fusion in phase 2, and frame-level gather/FFT/crop/ramp in
phase 3. Algorithm, thresholds, search rounds, precision, RNG semantics, and output
formats are unchanged.

`--workers N` defaults to `1`, which preserves the original serial path. For
production on a 12-core CPU allocation, explicitly pass `--workers 12` to **both**
phase 2 and phase 3. The authors' reference run used 12 FFT workers and 48 GB RAM per
movie. `--workers 1` (or omitting it) is the serial equivalence path.

## Equivalence and performance

Acceptance against the original final `p23v10_f25` found bitwise-identical outputs:

- E0 synthetic: all phase-2 and phase-3 cases pass.
- E1 real movies: 14/14 pass.
- E2 official: 80/80 runs pass (40 movies x two repeats).
- E3 extra same-node fresh controls: 12/12 pass.

Guard decisions, trajectories, MRC/yflip outputs, and scores agree.

On the controlled same-hardware 40-movie CPU acceptance protocol, production is
**~2.20-4.24x faster than the original f25**. Its runtime relative to the same-machine
`p23v11prod` reference is **0.61-1.00x** (geometric mean 0.7869); `170sets` is **+0.25%**
slower than that reference. These are measurements from that protocol, not a general
performance guarantee.

## Requirements

Python 3.11+, CPU only: NumPy, SciPy, and tifffile. Install with:

```bash
python -m pip install -r requirements.txt
```

## Recommended invocation

Phase 1, if an S1 cache is needed:

```bash
python codes/_s1prep.py MOVIE.tif OUTDIR/UID.s1.npy
```

Phase 2 (the authors' final f25 settings, plus explicit CPU workers):

```bash
python codes/RefineCPU_phase2_run_02_v02_smooth_patch_fast.py UID S1 OUTDIR \
  --pixel-size PX --kv KV --cs-mm CS --output-bin BIN --fft-workers 12 --workers 12 \
  --search-pixel-size 2.0 --full-group-n 1 --patch-group-n 4 --amp 0.07 --b-factor 150 \
  --g-rounds 8 --p-rounds 6 --score-mode current --smooth-weight 0.5 --patch-grid 5 5 \
  --no-intermediates --kernel-global template --kernel-patch template --df-init auto \
  --kernel-energy m4 --m4-baseline ref --m4-dev-guard --m4-dev-min-bands 6 \
  --m4-dev-sref-min 0.20 --m4-dev-ratio-max 0.8 --m4-self-gamma 1.10
```

Phase 3:

```bash
python codes/RefineCPU_phase3_run_02_v02_fast.py UID S1 \
  OUTDIR/UID_sp_global.npy OUTDIR/UID_sp_patch.npy OUTDIR/UID_patch_centers_xcf.npy OUTDIR \
  --output-bin BIN --pixel-size PX --fft-workers 12 --workers 12 --multi-proc 1 \
  --stride 16 --block 512 --field-dtype float32 --no-intermediates --fuse-r 25
```

`UID` is the sample ID; `S1` is the phase-1 `.npy`; `OUTDIR` is the output directory;
`PX` is raw Angstrom/pixel; `KV` is voltage in kV; `CS` is Cs in mm; `BIN` is 1, 2, or 4.
The output reconstruction is `OUTDIR/UID_S4_output.mrc`.

## Evidence and source

- Acceptance summary and engineering notes: `codes/README_CPUOPT.md`.
- Complete code delta vs final f25: `codes/SOURCE_CHANGES.patch`.
- Production checksums: `codes/manifest.sha256` (19 entries); baseline checksums:
  `codes/manifest_v1.0.0_baseline.sha256`.
- The `codes/` directory is the frozen 20-file production archive. Its other
  documentation files are retained verbatim for checksum integrity.

## Citation

S. Zheng, Q. Sun, "ReFocus moves the CTF into the search for cryo-EM motion correction",
*manuscript submitted to Ultramicroscopy* (2026).

MIT License; see `LICENSE`.
