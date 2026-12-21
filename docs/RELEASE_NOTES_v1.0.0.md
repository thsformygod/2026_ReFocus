# ReFocus v1.0.0 — final `p23v10_f25` paper configuration

This release publishes the final configuration used for the paper as a clearly separated,
reproducible source payload.

## What is published

- `final/`: the authoritative 14-file `p23v10_f25` Python implementation, copied
  byte-for-byte. It includes the phase-2 M4 dev-guard/self-baseline (`gamma = 1.10`)
  implementation and the phase-3 `--fuse-r 25` PatchField fusion weight.
- `final/manifest.sha256`: SHA-256 hashes of all 14 final source files, retaining the
  source entries of the authoritative manifest.
- `scripts/run_refocus_f25.sh`: a site-neutral, parameterized one-movie phase 1 → 2 → 3
  driver containing all final flags. `scripts/README.md` gives the expanded commands.
- `requirements.txt`, `docs/SOURCE_PROVENANCE.md`, and the top-level README.
- `LICENSE` is the repository's existing MIT license. The earlier `codes/` and its old
  documentation remain in the tree as a historical public snapshot and are explicitly
  not the final configuration.

No imaging data, fitted outputs, credentials, or internal review material is included.

## Final flags

Phase 2:

```text
--kernel-energy m4 --m4-baseline ref --m4-dev-guard \
--m4-dev-min-bands 6 --m4-dev-sref-min 0.20 --m4-dev-ratio-max 0.8 \
--m4-self-gamma 1.10
```

Phase 3:

```text
--fuse-r 25
```

The final configuration starts from the `ref` baseline and lets the guard select the
`self` baseline; it is not the same as passing `--m4-baseline self` without the guard.
Legacy behavior remains the default when these flags are omitted.

## Validation scope

Offline validation of the released commit in a fresh clone checked all source hashes
against `final/manifest.sha256`, compiled all 14 Python files, ran the synthetic
`_m4_energy.py` self-test, and exercised `--help` on the two final entry points and the
driver. A tiny deterministic 8-frame 128×128 synthetic stack also ran through the full
wrapper and produced an MRC output; its guard prefilter was `false` (fallback to `ref`),
so it is only an integration smoke test, not evidence for the accepted `self` branch or
scientific accuracy. The validation did **not** run the pipeline on real cryo-EM movies;
no data are bundled. Scientific result reproduction requires the original movies and
sufficient compute.

See `docs/SOURCE_PROVENANCE.md` for line-level pointers to the final implementation.
