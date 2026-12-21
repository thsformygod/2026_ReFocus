#!/usr/bin/env bash
# One-movie Phase 1 -> Phase 2 -> Phase 3 driver for the final p23v10_f25 configuration.
# This is a site-neutral, parameterized adaptation of the authors' final-run driver.
set -euo pipefail

die() {
    printf 'run_refocus_f25.sh: error: %s\n' "$*" >&2
    exit 2
}

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_refocus_f25.sh --uid UID --outdir DIR \
      --pixel-size ANGSTROM --kv KV --cs-mm CS_MM --output-bin N \
      (--tif RAW.tif | --s1-npy EXISTING_OR_TARGET.npy) [options]

Required:
  --uid NAME             Sample identifier used in phase-2/3 output names.
  --outdir DIR           Output directory for phase-2/3 products and logs.
  --pixel-size ANGSTROM Raw detector pixel size passed to phase 2 and phase 3.
  --kv KV                Accelerating voltage in kV.
  --cs-mm CS_MM          Spherical aberration coefficient in mm.
  --output-bin N         Output binning: 1, 2, or 4.

Phase-1 input (one is required unless the default cache already exists):
  --tif RAW.tif          Raw movie TIFF. If no --s1-npy is given, the cache is
                         written to OUTDIR/UID.s1.npy (reused if already non-empty).
  --s1-npy PATH          Existing phase-1 .npy cache. If PATH is non-empty it is reused;
                         otherwise --tif is converted to PATH.

Options:
  --fft-workers N        FFT worker count (default: 12, as in the authors' final runs).
  --python EXECUTABLE    Python interpreter (default: python3).
  --help                 Show this help and exit.

Always used final phase-2 flags:
  --kernel-energy m4 --m4-baseline ref --m4-dev-guard --m4-dev-min-bands 6
  --m4-dev-sref-min 0.20 --m4-dev-ratio-max 0.8 --m4-self-gamma 1.10
Always used final phase-3 flag:
  --fuse-r 25

The script runs locally (or inside an allocation you create). It does not submit
Slurm jobs, download data, or delete inputs. Use a fresh OUTDIR for independent runs.
EOF
}

PYTHON="python3"
SAMPLE_UID=""
OUTDIR=""
TIF=""
S1=""
PIXEL_SIZE=""
KV=""
CS_MM=""
OUTPUT_BIN=""
FFT_WORKERS="12"

while (($# > 0)); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --python)
            (($# >= 2)) || die "missing value for $1"
            PYTHON="$2"
            shift 2
            ;;
        --uid)
            (($# >= 2)) || die "missing value for $1"
            SAMPLE_UID="$2"
            shift 2
            ;;
        --outdir)
            (($# >= 2)) || die "missing value for $1"
            OUTDIR="$2"
            shift 2
            ;;
        --tif)
            (($# >= 2)) || die "missing value for $1"
            TIF="$2"
            shift 2
            ;;
        --s1-npy)
            (($# >= 2)) || die "missing value for $1"
            S1="$2"
            shift 2
            ;;
        --pixel-size)
            (($# >= 2)) || die "missing value for $1"
            PIXEL_SIZE="$2"
            shift 2
            ;;
        --kv)
            (($# >= 2)) || die "missing value for $1"
            KV="$2"
            shift 2
            ;;
        --cs-mm)
            (($# >= 2)) || die "missing value for $1"
            CS_MM="$2"
            shift 2
            ;;
        --output-bin)
            (($# >= 2)) || die "missing value for $1"
            OUTPUT_BIN="$2"
            shift 2
            ;;
        --fft-workers)
            (($# >= 2)) || die "missing value for $1"
            FFT_WORKERS="$2"
            shift 2
            ;;
        *)
            die "unknown argument: $1 (try --help)"
            ;;
    esac
done

[[ -n "$SAMPLE_UID" ]] || die "--uid is required"
[[ -n "$OUTDIR" ]] || die "--outdir is required"
[[ -n "$PIXEL_SIZE" ]] || die "--pixel-size is required"
[[ -n "$KV" ]] || die "--kv is required"
[[ -n "$CS_MM" ]] || die "--cs-mm is required"
[[ -n "$OUTPUT_BIN" ]] || die "--output-bin is required"
[[ "$PIXEL_SIZE" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--pixel-size must be a decimal number"
[[ "$KV" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--kv must be a decimal number"
[[ "$CS_MM" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--cs-mm must be a decimal number"
[[ "$OUTPUT_BIN" =~ ^[124]$ ]] || die "--output-bin must be 1, 2, or 4"
[[ "$FFT_WORKERS" =~ ^[1-9][0-9]*$ ]] || die "--fft-workers must be a positive integer"
[[ "$SAMPLE_UID" != */* && "$SAMPLE_UID" != *\\* ]] || die "--uid must not contain path separators"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FINAL_DIR="$(cd -- "$SCRIPT_DIR/../final" && pwd)"
P1="$FINAL_DIR/_s1prep.py"
P2="$FINAL_DIR/RefineCPU_phase2_run_02_v02_smooth_patch_fast.py"
P3="$FINAL_DIR/RefineCPU_phase3_run_02_v02_fast.py"

for required_file in "$P1" "$P2" "$P3"; do
    [[ -f "$required_file" ]] || die "missing final source file: $required_file"
done
command -v "$PYTHON" >/dev/null 2>&1 || die "Python executable not found: $PYTHON"

mkdir -p -- "$OUTDIR/logs"
if [[ -z "$S1" ]]; then
    [[ -n "$TIF" ]] || die "provide --tif RAW.tif or --s1-npy PATH"
    S1="$OUTDIR/${SAMPLE_UID}.s1.npy"
fi

if [[ -s "$S1" ]]; then
    echo "[refocus-f25] reusing S1 cache: $S1"
else
    [[ -n "$TIF" ]] || die "S1 cache not found and no --tif was supplied: $S1"
    [[ -f "$TIF" ]] || die "TIFF not found: $TIF"
    echo "[refocus-f25] Phase 1: $TIF -> $S1"
    "$PYTHON" -u "$P1" "$TIF" "$S1" 2>&1 | tee "$OUTDIR/logs/phase1.log"
    [[ -s "$S1" ]] || die "phase 1 did not create a non-empty cache: $S1"
fi

echo "[refocus-f25] Phase 2 (final M4 dev-guard configuration)"
"$PYTHON" -u "$P2" "$SAMPLE_UID" "$S1" "$OUTDIR" \
    --pixel-size "$PIXEL_SIZE" --search-pixel-size 2.0 \
    --full-group-n 1 --patch-group-n 4 \
    --kv "$KV" --cs-mm "$CS_MM" --amp 0.07 --b-factor 150 \
    --g-rounds 8 --p-rounds 6 --fft-workers "$FFT_WORKERS" \
    --score-mode current --smooth-weight 0.5 \
    --patch-grid 5 5 --no-intermediates \
    --kernel-global template --kernel-patch template --df-init auto \
    --kernel-energy m4 --m4-baseline ref --m4-dev-guard \
    --m4-dev-min-bands 6 --m4-dev-sref-min 0.20 --m4-dev-ratio-max 0.8 \
    --m4-self-gamma 1.10 --output-bin "$OUTPUT_BIN" \
    2>&1 | tee "$OUTDIR/logs/phase2.log"

SG="$OUTDIR/${SAMPLE_UID}_sp_global.npy"
SP="$OUTDIR/${SAMPLE_UID}_sp_patch.npy"
PC="$OUTDIR/${SAMPLE_UID}_patch_centers_xcf.npy"
for required_output in "$SG" "$SP" "$PC"; do
    [[ -s "$required_output" ]] || die "phase 2 did not produce: $required_output"
done

echo "[refocus-f25] Phase 3 (fuse-r 25)"
"$PYTHON" -u "$P3" "$SAMPLE_UID" "$S1" "$SG" "$SP" "$PC" "$OUTDIR" \
    --output-bin "$OUTPUT_BIN" --pixel-size "$PIXEL_SIZE" \
    --multi-proc 1 --fft-workers "$FFT_WORKERS" \
    --stride 16 --block 512 --field-dtype float32 --no-intermediates \
    --fuse-r 25 \
    2>&1 | tee "$OUTDIR/logs/phase3.log"

MRC="$OUTDIR/${SAMPLE_UID}_S4_output.mrc"
[[ -s "$MRC" ]] || die "phase 3 did not produce: $MRC"
echo "[refocus-f25] complete: $MRC"
