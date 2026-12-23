#!/usr/bin/env python3
""" _score_all.py — 事后评分（R3：一律 Task01 ms.analyze_image_2d，2D 扇区，do_selftest=True）

★ R1：四路与 sa 的分数是**事后评分**——本脚本在本轮**重构全部完成之后**才运行；
  搜索/选优/调参路径从未读过 MotionCorrected/*.mrc 或 Sidecar/*。
  ours 先打分，四路/sa 后打分；不存在「先看四路成绩再回调参数」。

用法：
  python _score_all.py --tag run            # 门内 4 部：ours + 四路 + sa
  python _score_all.py --tag run --ours-only
  python _score_all.py --tag sps --dataset EMPIAR_10655
"""
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cfg
sys.path.insert(0, _cfg.TASK01_LIB)
import common, mpscore as ms

BAND = (ms.K_LO_DEF, ms.K_HI_DEF)
from common import VARIANTS, mc_path, sa_path


def score_one(img, apix, cfg):
    sc, _, dinfo = ms.analyze_image_2d(img, apix, cfg, band=BAND, do_selftest=True)
    return dict(B_eff=float(sc["B_eff"]), se=float(sc["B_eff_se"]), eta_mid=float(sc["eta_mid"]),
                eta_peak=float(sc["eta_peak"]), n_rings=float(sc["n_rings"]),
                selftest=float(sc.get("selftest", np.nan)), R2=float(sc["R2"]),
                df=float(sc["df"]), ddf_iqr=float(dinfo["ddf_iqr"]) if dinfo.get("ddf_iqr") is not None else None,
                S_int=float(sc["S_int"]), flag=sc["flag"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='run')
    ap.add_argument('--dataset', default=None)
    ap.add_argument('--ours-only', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    g0 = [_cfg.get(args.dataset)] if args.dataset else _cfg.GATE
    rows = []
    t0 = time.time()
    for g in g0:
        ds, uid = g['dataset'], g['uid']
        cfg = common.SETS[ds]
        wd = os.path.join(_cfg.DEV, 'work', args.tag, f"{ds}_{uid}")
        mrc = os.path.join(wd, f'{uid}_S4_output.mrc')
        if not os.path.exists(mrc):
            print(f"[skip] ours 不存在: {mrc}", flush=True); continue
        img, apix = ms.mrc_load(mrc)
        r = score_one(img, apix, cfg)
        r.update(dataset=ds, uid=uid, method='ours', mrc=mrc, shape=list(img.shape), apix=float(apix))
        rows.append(r)
        print(f"ours   {ds:14s}{uid[-12:]:14s} B={r['B_eff']:8.3f}±{r['se']:6.3f}  eta={r['eta_mid']:.4f}  "
              f"nring={r['n_rings']:.1f} st={r['selftest']:+.2f} flag={r['flag']}  {time.time()-t0:.0f}s", flush=True)

        if args.ours_only:
            continue
        # ── 以下是**事后评分**：四路 + sa，仅用于对照 ──
        for m in VARIANTS:
            p = sa_path(ds, uid) if m == 'sa' else mc_path(ds, uid, m)
            if not os.path.exists(p):
                print(f"[skip] {m} 不存在: {p}", flush=True); continue
            im2, ap2 = ms.mrc_load(p)
            r2 = score_one(im2, ap2, cfg)
            r2.update(dataset=ds, uid=uid, method=m, mrc=p, shape=list(im2.shape), apix=float(ap2))
            rows.append(r2)
            print(f"  {m:6s} {ds:14s}{uid[-12:]:14s} B={r2['B_eff']:8.3f}±{r2['se']:6.3f}  eta={r2['eta_mid']:.4f}  "
                  f"nring={r2['n_rings']:.1f} st={r2['selftest']:+.2f} flag={r2['flag']}  {time.time()-t0:.0f}s", flush=True)

    out = args.out or os.path.join(_cfg.DEV, 'work', f'scores_{args.tag}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # 合并既有
    old = []
    if os.path.exists(out):
        try:
            old = json.load(open(out, encoding='utf-8'))
        except Exception:
            old = []
    key = lambda r: (r['dataset'], r['uid'], r['method'])
    merged = {key(r): r for r in old}
    for r in rows:
        merged[key(r)] = r
    json.dump(list(merged.values()), open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f"\n[scores] -> {out}  ({len(merged)} rows)", flush=True)


if __name__ == '__main__':
    main()
