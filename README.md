# ReFocus — Peak-band spectral energy as the objective for cryo-EM motion correction

Production CPU implementation of **ReFocus** and **ReFocus-P**, the motion-correction
aligners described in:

> S. Zheng, Q. Sun, "Moving the CTF into the search: peak-band spectral energy as the
> objective for cryo-EM motion correction", *Journal of Structural Biology* (2026).
> *(full reference and DOI will be added upon publication)*

## Overview

Mainstream movie aligners weight in-band frequencies with a smooth, nearly flat envelope,
so a Thon-ring peak and its valley receive the same weight. ReFocus instead moves the CTF
into the alignment search:

- an **analytic CTF²**, evaluated at a defocus estimated automatically on the averaged
  unaligned frames, defines the peak-band windows retained by the band criteria;
- within each window the objective scores the **in-band energy minus the valley level**
  (the in-band peak excess), so its value rises only when energy is added where a
  CTF-predicted ring should be;
- each refinement step is held near its previous displacement by a quadratic penalty
  outside the objective (the *anchoring*).

**ReFocus-P** differs from ReFocus by a leading *phase layer* (`codes/p23_phase.py`):
pairwise Fourier-shift cross-correlations of the frames, combined by weighted least
squares, supply per-frame initial displacements; the CTF-weighted prior search starts from
them and the peak-band energy then anchors the refinement.

## Repository layout

| File | Role |
|---|---|
| `codes/p23_run.py` | Single entry point: prep → align → refine, writes `{uid}_aligned.mrc` |
| `codes/p23_prep.py` | Stage 1: tif/mrc → in-depth `.npy` cache (gain/throw/skip) |
| `codes/p23_align.py` | Stage 2: full-frame + per-patch displacement search (temporal-consistency constraints T1/T2) |
| `codes/p23_score.py` | Scoring-kernel library: PhaseShifter / FastCTFScorer / defocus estimation / FFT backends |
| `codes/p23_energy.py` | M4 differential in-band energy kernel (`--kernel-energy m4`, production) |
| `codes/p23_phase.py` | PhaseAligner (ReFocus-P): CTF-weighted pairwise CC + WLS chain fusion |
| `codes/p23_refine.py` | Stage 3: weight field + upsampled displacement field → full-resolution MRC |
| `codes/_params.py` | Single source of parameters, frozen constants, dataset registry |
| `codes/_g1_selftest.py` | Local self-test of the math (no data needed) |
| `codes/_m1_matrix.py` | Interface-matrix self-test on synthetic data |
| `codes/README.md` | Detailed interface table and full parameter defaults (Chinese) |
| `docs/README_p23v11_cn.md` | Full usage notes of the production build (Chinese) |

## Requirements

- Python 3.11+
- numpy, scipy, tifffile (CPU path has no GPU dependency; `cupy` is optional)

## Quick start

```bash
cd codes
python _g1_selftest.py     # expect 27/27 PASS (about 30 s, no data needed)
python _m1_matrix.py       # expect 35/35 PASS (about 80 s, synthetic data)

# single movie, production settings
python p23_run.py \
    --uid <sample-uid> --tag <output-tag> \
    --device cpu --workers 12 \
    --kernel-energy m4 --trajectory
```

Register your movies in `codes/_params.py` (local root `DATA_ROOT/<dataset>/Movies/<file>.tif`).
The production scoring kernel is `--kernel-energy m4`; the returned trajectory is written
alongside the aligned sum.

## Data

No imaging data is included in this repository. The datasets analysed in the paper are
EMPIAR-10204, EMPIAR-10655 and EMPIAR-11170, plus one in-house dataset (available from the
corresponding author on reasonable request).

## Citation

If you use ReFocus or ReFocus-P, please cite the paper above. A Zenodo DOI will be added
after acceptance.

## License

MIT — see [LICENSE](LICENSE).
