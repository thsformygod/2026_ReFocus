#!/usr/bin/env python3
""" _calib_score.py — 校准评分口径：让本棒的评分链路与 Task01 out/table_scores_2d.md 逐片对齐。

做法：对 0398 的 mc3_flip，比较两条 df 来源
  (a) df_global=None（analyze_image_2d 内部用 1600-bin 径向谱自动拟）
  (b) df_global = 缓存 3200-bin 径向谱（Task01 cache/radial.npz）拟出的 df  ← run_final_2d.py 的口径
判据：与 Task01 记录的 B_eff=70.4 / η_mid=0.3162 / flag=OK 何者一致。
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cfg
sys.path.insert(0, _cfg.TASK01_LIB)
import common, mpscore as ms

BAND = (ms.K_LO_DEF, ms.K_HI_DEF)

CACHE = np.load(os.path.join(common.CACHE, 'radial.npz'))
img, apix = ms.mrc_load(common.mc_path("170sets", "0398", "mc3_flip"))
cfg = common.SETS["170sets"]
print(f"img {img.shape} apix={apix}")

# (a)
sc, _, _ = ms.analyze_image_2d(img, apix, cfg, band=BAND, do_selftest=True)
print(f"(a) df_global=None : B_eff={sc['B_eff']:.3f} se={sc['B_eff_se']:.3f} eta_mid={sc['eta_mid']:.4f} "
      f"nring={sc['n_rings']:.1f} st={sc['selftest']:+.2f} flag={sc['flag']} df={sc['df']:.0f}")

# (b)
k = CACHE["170sets|0398|mc3_flip|k"]; P = CACHE["170sets|0398|mc3_flip|P"]
s1, _, df1 = ms.analyze(k, P, cfg, BAND[0], BAND[1])
sc2, _, _ = ms.analyze_image_2d(img, apix, cfg, band=BAND, df_global=df1, do_selftest=True)
print(f"(b) df_global=cache: B_eff={sc2['B_eff']:.3f} se={sc2['B_eff_se']:.3f} eta_mid={sc2['eta_mid']:.4f} "
      f"nring={sc2['n_rings']:.1f} st={sc2['selftest']:+.2f} flag={sc2['flag']} df={sc2['df']:.0f}")
print("Task01 记录      : B_eff=70.4         se=2.1            eta_mid=0.3162            nring=9.9  st=+0.86  flag=OK")
