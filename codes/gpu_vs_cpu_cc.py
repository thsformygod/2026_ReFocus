#!/usr/bin/env python3
"""gpu_vs_cpu_cc.py — Task35 GPU vs CPU 输出等价性比对（集群跑；判据照任务书冻结）。

判据（任务书 Task35 节，冻结）：
  1) 输出 mrc 逐像素 Pearson cc ≥ 0.999；
  2) ctf_cc 不劣化：|Δctf_cc| ≤ 2e-4 且 GPU 侧 ≥ CPU 侧 − 2e-4；
  3) df 估计一致（两侧 phase2 kernel_info.json 的 global.df 相同；
     df 网格步长 50Å，均为 auto_df 网格 argmax）。
另附：max|Δ|/mean|Δ|/逐字节 md5、sp_global/sp_patch 位移场 max|Δ|（存在才比）。

ctf_cc 口径与 _b3_compare.py 完全一致（同一冻结评分核：CTFCalculatorV28
extract_xcf_spectrum + search_defocus；kv/cs/pixel 按数据集物理参数）。

用法（集群）：
  python gpu_vs_cpu_cc.py --uid groel_77-11_008 --json work/groel_gpu_vs_cpu.json
默认路径：
  CPU 臂 = /home/client/Task34_cpu_speedup/codes/work/w12/<ds>_<uid>/<uid>_aligned.mrc
  GPU 臂 = /home/client/Task35_gpu/codes/work/gpu1/<ds>_<uid>/<uid>_aligned.mrc
"""
import os
import sys
import json
import hashlib
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODES = os.path.normpath(os.path.join(HERE, '..', 'codes'))
sys.path.insert(0, CODES)
import _params                                            # noqa: E402
from p23_score import CTFCalculatorV28, FastCTFScorer, fft_rfft2   # noqa: E402

B_FACTOR = 150.0        # _cfg.COMMON / _params.COMMON['b_factor']
AMP = 0.07              # _cfg.COMMON['amp']

_MODES = {0: np.dtype('int8'), 1: np.dtype('int16'),
          2: np.dtype('float32'), 6: np.dtype('uint16')}


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def mrc_loose_read(path):
    """宽松 MRC 读取（与 _b3_compare.py 同口径；phase3 writer 落最简头）。"""
    with open(path, 'rb') as f:
        raw = f.read(1024)
    i32 = np.frombuffer(raw, dtype='<i4', count=24, offset=0)
    nx, ny, nz, mode = int(i32[0]), int(i32[1]), int(i32[2]), int(i32[3])
    mx = int(i32[7])
    cella_x = float(np.frombuffer(raw, '<f4', 1, 36)[0])
    nsymbt = int(i32[23])
    dt = _MODES[mode]
    off = 1024 + nsymbt
    arr = np.memmap(path, dtype=dt, mode='r', offset=off, shape=(nz, ny, nx))
    apix = cella_x / mx if mx else float('nan')
    return arr, apix


def ctf_score(mrc_path, raw_px, kv, cs, output_bin):
    """对输出 mrc 算 (ctf_cc, best_df, fast_score, apix)——与 _b3_compare.ctf_score 同构。"""
    img, apix_hdr = mrc_loose_read(mrc_path)
    apix = float(raw_px) * int(output_bin)
    if abs(apix_hdr - apix) > 1e-3:
        print(f"[warn] 头内 pixel={apix_hdr:.4f} 与 raw_px*bin={apix:.4f} 不一致，用后者")
    img2 = np.asarray(img[0], dtype=np.float32)
    X = fft_rfft2(img2, workers=1)

    calc = CTFCalculatorV28()
    calc.params['voltage_kv'] = float(kv)
    calc.params['cs_mm'] = float(cs)
    calc.params['pixel_size'] = apix
    calc.params['bfactor_envelope'] = B_FACTOR
    ed = calc.extract_xcf_spectrum(X, pixel_size=apix)
    sr = calc.search_defocus(ed)
    ctf_cc, df = float(sr['best_cc']), float(sr['best_df'])

    fs = FastCTFScorer(df, X.shape[0], X.shape[1], pixel_a=apix,
                       kv=float(kv), cs_mm=float(cs), amp_w=AMP, bfactor=B_FACTOR)
    fscore = float(fs.fast_score(X))
    return dict(ctf_cc=ctf_cc, df=df, fast_score=fscore, apix=apix,
                shape=list(img2.shape), apix_header=float(apix_hdr))


def field_maxdiff(pa, pb):
    """两个 .npy 位移场的 max|Δ|；任一不存在返回 None。"""
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return None
    a, b = np.load(pa), np.load(pb)
    if a.shape != b.shape:
        return dict(error=f'shape mismatch {a.shape} vs {b.shape}')
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return dict(shape=list(a.shape), max_abs=float(d.max()),
                mean_abs=float(d.mean()), exact=bool(np.array_equal(a, b)))


def kernel_df(wd, uid):
    """读 phase2 kernel_info.json 的 global.df；缺失返回 None。"""
    p = os.path.join(wd, f'{uid}_kernel_info.json')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f).get('global', {}).get('df')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uid', required=True)
    ap.add_argument('--cpu-root', default='/home/client/Task34_cpu_speedup/codes/work')
    ap.add_argument('--cpu-tag', default='w12')
    ap.add_argument('--gpu-root', default='/home/client/Task35_gpu/codes/work')
    ap.add_argument('--gpu-tag', default='t36cmp')   # [Task36 棒2] 默认与 sbatch TAG 常量一致
    ap.add_argument('--json', default=None)
    args = ap.parse_args()

    g = _params.get(args.uid)
    ds, uid = g['dataset'], g['uid']
    wd_a = os.path.join(args.cpu_root, args.cpu_tag, f'{ds}_{uid}')
    wd_b = os.path.join(args.gpu_root, args.gpu_tag, f'{ds}_{uid}')
    mrc_a = os.path.join(wd_a, f'{uid}_aligned.mrc')
    mrc_b = os.path.join(wd_b, f'{uid}_aligned.mrc')

    rep = dict(dataset=ds, uid=uid,
               mrc_cpu=mrc_a, mrc_gpu=mrc_b,
               raw_px=g['raw_px'], kv=g['kv'], cs=g['cs'], output_bin=g['output_bin'],
               criteria=dict(mrc_cc='>=0.999', ctf_cc='|Δ|<=2e-4 且不劣化', df='一致'))

    if not (os.path.exists(mrc_a) and os.path.exists(mrc_b)):
        rep['error'] = (f'mrc 缺失: cpu={os.path.exists(mrc_a)} gpu={os.path.exists(mrc_b)} '
                        f'（先跑对应 sbatch）')
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        sys.exit(2)

    # 1) md5 + 逐像素
    rep['md5_cpu'] = md5_file(mrc_a)
    rep['md5_gpu'] = md5_file(mrc_b)
    a, _ = mrc_loose_read(mrc_a)
    b, _ = mrc_loose_read(mrc_b)
    if a.shape != b.shape:
        rep['error'] = f'shape mismatch {a.shape} vs {b.shape}'
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        sys.exit(2)
    af = a[0].astype(np.float64)
    bf = b[0].astype(np.float64)
    d = np.abs(af - bf)
    if af.std() > 0 and bf.std() > 0:
        cc = float(np.corrcoef(af.ravel(), bf.ravel())[0, 1])
    else:
        cc = 1.0 if np.array_equal(af, bf) else float('nan')
    rep['pixel'] = dict(shape=list(a.shape), pearson_cc=cc,
                        max_abs=float(d.max()), mean_abs=float(d.mean()),
                        exact=bool(np.array_equal(af, bf)))

    # 2) 位移场（存在才比）
    for name in ('sp_global', 'sp_patch'):
        rep[name] = field_maxdiff(os.path.join(wd_a, f'{uid}_{name}.npy'),
                                  os.path.join(wd_b, f'{uid}_{name}.npy'))

    # 3) ctf_cc + df
    rep['ctf_cpu'] = ctf_score(mrc_a, g['raw_px'], g['kv'], g['cs'], g['output_bin'])
    rep['ctf_gpu'] = ctf_score(mrc_b, g['raw_px'], g['kv'], g['cs'], g['output_bin'])
    rep['ctf_cc_delta'] = rep['ctf_gpu']['ctf_cc'] - rep['ctf_cpu']['ctf_cc']
    df_a = kernel_df(wd_a, uid)
    df_b = kernel_df(wd_b, uid)
    rep['df_cpu'] = df_a
    rep['df_gpu'] = df_b
    rep['df_consistent'] = bool(df_a is not None and df_b is not None
                                and float(df_a) == float(df_b))

    # 判据（任务书冻结）
    rep['pass_mrc_cc'] = bool(rep['pixel']['pearson_cc'] >= 0.999)
    rep['pass_ctf_cc'] = bool(abs(rep['ctf_cc_delta']) <= 2e-4
                              and rep['ctf_gpu']['ctf_cc'] >= rep['ctf_cpu']['ctf_cc'] - 2e-4)
    rep['pass_df'] = rep['df_consistent']
    rep['pass'] = bool(rep['pass_mrc_cc'] and rep['pass_ctf_cc'] and rep['pass_df'])

    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print('\nGPU_VS_CPU ' + ('PASS' if rep['pass'] else 'FAIL')
          + f"  (cc={cc:.6f}, Δctf_cc={rep['ctf_cc_delta']:+.2e}, "
            f"df {df_a} vs {df_b})", flush=True)
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)
    if not rep['pass']:
        sys.exit(1)


if __name__ == '__main__':
    main()
