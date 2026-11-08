#!/usr/bin/env python3
""" _b3_compare.py — A/B 两臂等价性数值比对 + ctf_cc 评分（Task33 改名适配版）。

A 臂 mrc: Task32_p23_integrate/codes/work/b3/<ds>_<uid>/<uid>_S4_output.mrc （Task32 收口基线，旧输出名）
B 臂 mrc: codes/work/b3/<ds>_<uid>/<uid>_aligned.mrc                        （Task33 改名版，新输出名）

比对项：
  1) mrc 逐字节是否 identical（cmp 语义）；
  2) 同形状下逐像素 Pearson cc、max|Δ|；
  3) 位移场 sp_global.npy / sp_patch.npy 两臂 max|Δ|（存在才比）；
  4) ctf_cc：评分核（CTFCalculatorV28，与 auto_df 同一代码路径，
     extract_xcf_spectrum + search_defocus），kv/cs/pixel 按各部；
     另附 FastCTFScorer.fast_score（df 取上一步 best_df）作为参考分。

判据：mrc cc ≥ 0.999（预期 1.0）；ctf_cc B 不劣于 A（|Δ| ≤ 2e-4）。

用法：python _b3_compare.py --uid 0398 [--json out.json]
"""
import os
import sys
import json
import argparse
import importlib.util
import filecmp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODES = HERE   # 本文件位于 Task33 codes/ 内（Task32 版位于仓库根、脚本内再进 codes/）
# A 臂基线 = Task32 收口版 codes（旧文件名/旧输出名原样保留，只读）
REF = os.path.normpath(os.path.join(os.path.dirname(os.path.dirname(HERE)),
                                    'Task32_p23_integrate', 'codes'))
sys.path.insert(0, CODES)
sys.path.insert(0, os.path.join(CODES))   # _mrc_read 在 codes/
import _params                                            # noqa: E402

# phase3 write_mrc 落的是最简头（无 "MAP " 字串 / machst=0），_mrc_read 的
# MRC2014 严格校验不适用；这里用宽松解析（两臂同一 writer，口径一致）。

# 导入 Task32 基线的冻结评分核（旧文件名，Task32 收口版原样）
_p23_path = os.path.join(REF, 'RefineCPU_P23_v8_ablation_SNR_plus_02_v02.py')
_spec = importlib.util.spec_from_file_location('p23v8_ref', _p23_path)
p23v8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p23v8)

_AMP = 0.07        # _params.A_DEFAULTS / _cfg.COMMON['amp']
B_FACTOR = 150.0   # _cfg.COMMON['b_factor']

_MODES = {0: np.dtype('int8'), 1: np.dtype('int16'),
          2: np.dtype('float32'), 6: np.dtype('uint16')}


def mrc_loose_read(path):
    """宽松 MRC 读取：nx/ny/nz(0/4/8) mode(12) mx(24) cella_x(36) nsymbt(92)。"""
    with open(path, 'rb') as f:
        raw = f.read(1024)
    i32 = np.frombuffer(raw, dtype='<i4', count=24, offset=0)
    nx, ny, nz, mode = int(i32[0]), int(i32[1]), int(i32[2]), int(i32[3])
    mx, cella_x, nsymbt = int(i32[7]), float(np.frombuffer(raw, '<f4', 1, 36)[0]), int(i32[23])
    dt = _MODES[mode]
    off = 1024 + nsymbt
    arr = np.memmap(path, dtype=dt, mode='r', offset=off, shape=(nz, ny, nx))
    apix = cella_x / mx if mx else float('nan')
    return arr, apix


def ctf_score(mrc_path, raw_px, kv, cs, output_bin):
    """对输出 mrc 算 (ctf_cc, best_df, fast_score, apix)。"""
    img, apix_hdr = mrc_loose_read(mrc_path)
    apix = float(raw_px) * int(output_bin)
    if abs(apix_hdr - apix) > 1e-3:
        print(f"[warn] 头内 pixel={apix_hdr:.4f} 与 raw_px*bin={apix:.4f} 不一致，用后者")
    img2 = np.asarray(img[0], dtype=np.float32)
    X = p23v8.fft_rfft2(img2, workers=1)

    calc = p23v8.CTFCalculatorV28()
    calc.params['voltage_kv'] = float(kv)
    calc.params['cs_mm'] = float(cs)
    calc.params['pixel_size'] = apix
    calc.params['bfactor_envelope'] = B_FACTOR
    ed = calc.extract_xcf_spectrum(X, pixel_size=apix)
    sr = calc.search_defocus(ed)
    ctf_cc, df = float(sr['best_cc']), float(sr['best_df'])

    fs = p23v8.FastCTFScorer(df, X.shape[0], X.shape[1], pixel_a=apix,
                             kv=float(kv), cs_mm=float(cs), amp_w=_AMP, bfactor=B_FACTOR)
    fscore = float(fs.fast_score(X))
    return dict(ctf_cc=ctf_cc, df=df, fast_score=fscore, apix=apix,
                shape=list(img2.shape), apix_header=float(apix_hdr))


def field_maxdiff(pa, pb):
    """两个 .npy 位移场的 max|Δ|；不存在返回 None。"""
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return None
    a, b = np.load(pa), np.load(pb)
    if a.shape != b.shape:
        return dict(error=f'shape mismatch {a.shape} vs {b.shape}')
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return dict(shape=list(a.shape), max_abs=float(d.max()),
                mean_abs=float(d.mean()), exact=bool(np.array_equal(a, b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uid', required=True)
    ap.add_argument('--json', default=None)
    args = ap.parse_args()

    g = _params.get(args.uid)
    ds, uid = g['dataset'], g['uid']
    wd_a = os.path.join(REF, 'work', 'b3', f'{ds}_{uid}')
    wd_b = os.path.join(CODES, 'work', 'b3', f'{ds}_{uid}')
    mrc_a = os.path.join(wd_a, f'{uid}_S4_output.mrc')   # Task32 基线旧输出名
    mrc_b = os.path.join(wd_b, f'{uid}_aligned.mrc')     # Task33 新输出名

    rep = dict(dataset=ds, uid=uid,
               mrc_a=mrc_a, mrc_b=mrc_b,
               raw_px=g['raw_px'], kv=g['kv'], cs=g['cs'], output_bin=g['output_bin'])

    if not (os.path.exists(mrc_a) and os.path.exists(mrc_b)):
        rep['error'] = f'mrc 缺失: A={os.path.exists(mrc_a)} B={os.path.exists(mrc_b)}'
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        sys.exit(2)

    # 1) 逐字节
    rep['byte_identical'] = filecmp.cmp(mrc_a, mrc_b, shallow=False)

    # 2) 逐像素
    a, _ = mrc_loose_read(mrc_a)
    b, _ = mrc_loose_read(mrc_b)
    if a.shape != b.shape:
        rep['error'] = f'shape mismatch {a.shape} vs {b.shape}'
        print(json.dumps(rep, ensure_ascii=False, indent=1)); sys.exit(2)
    af = a[0].astype(np.float64); bf = b[0].astype(np.float64)
    d = np.abs(af - bf)
    if af.std() > 0 and bf.std() > 0:
        cc = float(np.corrcoef(af.ravel(), bf.ravel())[0, 1])
    else:
        cc = 1.0 if np.array_equal(af, bf) else float('nan')
    rep['pixel'] = dict(shape=list(a.shape), pearson_cc=cc,
                        max_abs=float(d.max()), mean_abs=float(d.mean()),
                        exact=bool(np.array_equal(af, bf)))

    # 3) 位移场
    for name in ('sp_global', 'sp_patch'):
        fa = os.path.join(wd_a, f'{uid}_{name}.npy')
        fb = os.path.join(wd_b, f'{uid}_{name}.npy')
        rep[name] = field_maxdiff(fa, fb)

    # 4) ctf_cc
    rep['ctf_a'] = ctf_score(mrc_a, g['raw_px'], g['kv'], g['cs'], g['output_bin'])
    rep['ctf_b'] = ctf_score(mrc_b, g['raw_px'], g['kv'], g['cs'], g['output_bin'])
    rep['ctf_cc_delta'] = rep['ctf_b']['ctf_cc'] - rep['ctf_a']['ctf_cc']

    # 判据
    rep['pass_mrc_cc'] = bool(rep['pixel']['pearson_cc'] >= 0.999)
    rep['pass_ctf_cc'] = bool(abs(rep['ctf_cc_delta']) <= 2e-4
                              and rep['ctf_b']['ctf_cc'] >= rep['ctf_a']['ctf_cc'] - 2e-4)

    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
