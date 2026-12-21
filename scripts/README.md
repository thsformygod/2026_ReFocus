# Final-run driver

`run_refocus_f25.sh` is a generic, site-neutral version of the authors' final `m1_f25`
driver. It contains no cluster paths or scheduler directives; run it on a machine with
the Python requirements, or invoke it from an allocation you create. It is not a
benchmarking/analysis suite and it does not download datasets.

## Usage

```bash
bash scripts/run_refocus_f25.sh --help

bash scripts/run_refocus_f25.sh \
    --uid my_movie \
    --tif /path/to/my_movie.tif \
    --outdir /path/to/results/my_movie \
    --pixel-size 0.26 --kv 300 --cs-mm 2.7 --output-bin 4 \
    --fft-workers 12
```

All paths and physical values above are placeholders. The driver accepts `--s1-npy PATH`
for an existing phase-1 `.npy` cache. Without it, `--tif` is converted to
`OUTDIR/UID.s1.npy`; an existing non-empty cache at that path is reused. Use a new output
directory for a clean independent run. Console output is saved to `OUTDIR/logs/`.

## Exact settings encoded in the wrapper

Phase 1 (when needed):

```text
python -u final/_s1prep.py RAW.tif OUTDIR/UID.s1.npy
```

Phase 2 (`UID`, `S1`, `OUTDIR`, `PIXEL_SIZE`, `KV`, `CS_MM`, `OUTPUT_BIN`, `FFT_WORKERS`
are the command-line values; fixed settings follow the authors' final runs):

```text
python -u final/RefineCPU_phase2_run_02_v02_smooth_patch_fast.py UID S1 OUTDIR \
  --pixel-size PIXEL_SIZE --search-pixel-size 2.0 --full-group-n 1 --patch-group-n 4 \
  --kv KV --cs-mm CS_MM --amp 0.07 --b-factor 150 \
  --g-rounds 8 --p-rounds 6 --fft-workers FFT_WORKERS \
  --score-mode current --smooth-weight 0.5 --patch-grid 5 5 --no-intermediates \
  --kernel-global template --kernel-patch template --df-init auto \
  --kernel-energy m4 --m4-baseline ref --m4-dev-guard \
  --m4-dev-min-bands 6 --m4-dev-sref-min 0.20 --m4-dev-ratio-max 0.8 \
  --m4-self-gamma 1.10 --output-bin OUTPUT_BIN
```

Phase 3:

```text
python -u final/RefineCPU_phase3_run_02_v02_fast.py UID S1 \
  OUTDIR/UID_sp_global.npy OUTDIR/UID_sp_patch.npy OUTDIR/UID_patch_centers_xcf.npy OUTDIR \
  --output-bin OUTPUT_BIN --pixel-size PIXEL_SIZE --multi-proc 1 \
  --fft-workers FFT_WORKERS --stride 16 --block 512 --field-dtype float32 \
  --no-intermediates --fuse-r 25
```

The authors' batch runs used 12 FFT workers and requested 48 GB per movie. That is a
reference configuration, not a measured minimum. The driver does not add any scoring or
dataset-specific branches. It has been syntax-checked and its `--help` was exercised
during the v1.0.0 offline release validation. A tiny deterministic synthetic stack also
completed phase 1 → 2 → 3 through this wrapper; its guard prefilter returned
`pre=false`, so that toy integration test only exercises the fallback path. Running on
a real movie requires the input data and sufficient CPU/RAM and was not part of the
release validation.
