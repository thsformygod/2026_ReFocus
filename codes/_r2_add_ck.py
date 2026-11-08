#!/usr/bin/env python3
"""_r2_add_ck.py — [Task37 第四轮] P23_DEBUG_CK 校验和探针（一次性补丁脚本，执行后删）。
只读打点；默认（无 P23_DEBUG_CK=1）所有 _ck() 调用零开销返回，数值路径逐位不变。"""
NL = chr(10)
p = 'p23_align.py'
s = open(p, encoding='utf-8').read()
n_patches_applied = 0


def rep(old, new, tag, cnt=1):
    global s, n_patches_applied
    assert s.count(old) == cnt, f'{tag}: count={s.count(old)} (expect {cnt})'
    s = s.replace(old, new)
    n_patches_applied += 1
    print(f'  {tag}: OK')


# ═══ 0) 探针基础设施（模块级，import numpy 之后）═══
old = ("import p23_xp as _XPM")
new = ("import p23_xp as _XPM" + NL +
       NL +
       "# ═══ [Task37 第四轮] 诊断探针（P23_DEBUG_CK=1 门控；默认零开销零输出）═══" + NL +
       "# 只读：对关键中间量计算 md5/shape/dtype，逐行 JSONL 写 <out_dir>/ck_<device>.jsonl。" + NL +
       "# 数值路径零改动；关闭时所有 _ck() 调用在第一行返回。" + NL +
       "_CK = os.environ.get('P23_DEBUG_CK', '').strip() == '1'" + NL +
       "_CK_FH = None" + NL +
       "_CK_DEV = 'cpu'" + NL +
       "_CK_N = 0" + NL +
       NL +
       NL +
       "def _ck_init(out_dir, device):" + NL +
       "    \"\"\"main() 起始调用：打开 ck_<device>.jsonl（仅 P23_DEBUG_CK=1）。\"\"\"" + NL +
       "    global _CK_FH, _CK_DEV, _CK_N" + NL +
       "    _CK_DEV = str(device)" + NL +
       "    _CK_N = 0" + NL +
       "    if not _CK:" + NL +
       "        return" + NL +
       "    import hashlib" + NL +
       "    _ck_hashlib = hashlib" + NL +
       "    _CK_FH = open(os.path.join(out_dir, f'ck_{_CK_DEV}.jsonl'), 'w', encoding='utf-8')" + NL +
       NL +
       NL +
       "def _ck_file(step, path):" + NL +
       "    \"\"\"文件级校验和（S1 npy 全量 md5，诊断作业可接受）。\"\"\"" + NL +
       "    global _CK_N" + NL +
       "    if not _CK:" + NL +
       "        return" + NL +
       "    import hashlib" + NL +
       "    h = hashlib.md5()" + NL +
       "    with open(path, 'rb') as f:" + NL +
       "        for chunk in iter(lambda: f.read(1 << 22), b''):" + NL +
       "            h.update(chunk)" + NL +
       "    _CK_FH.write(json.dumps(dict(n=_CK_N, step=step, md5=h.hexdigest())," + NL +
       "                            ensure_ascii=False) + NL)" + NL +
       "    _CK_FH.flush()" + NL +
       "    _CK_N += 1" + NL +
       NL +
       NL +
       "def _ck(step, arr, idx=None):" + NL +
       "    \"\"\"数组/标量校验和（asnumpy 只读；不改数值）。\"\"\"" + NL +
       "    global _CK_N" + NL +
       "    if not _CK:" + NL +
       "        return" + NL +
       "    import hashlib" + NL +
       "    if isinstance(arr, np.ndarray):" + NL +
       "        a = np.ascontiguousarray(arr)" + NL +
       "        h = hashlib.md5(a.tobytes()).hexdigest()" + NL +
       "        shape = list(a.shape)" + NL +
       "        dtype = str(a.dtype)" + NL +
       "    else:" + NL +
       "        v = np.float64(arr)" + NL +
       "        h = hashlib.md5(v.tobytes()).hexdigest()" + NL +
       "        shape = []" + NL +
       "        dtype = 'float64'" + NL +
       "    rec = dict(n=_CK_N, step=step, md5=h, shape=shape, dtype=dtype)" + NL +
       "    if idx is not None:" + NL +
       "        rec['idx'] = int(idx)" + NL +
       "    _CK_FH.write(json.dumps(rec, ensure_ascii=False) + NL)" + NL +
       "    _CK_FH.flush()" + NL +
       "    _CK_N += 1" + NL +
       NL +
       NL +
       "# [Task35] GPU 后端设备抽象层")
rep(old, new, '0 probe infra')

# ═══ 1) main：_ck_init + S1 文件 md5 + xf md5 + gc + 定稿 ═══
rep("    uid = args.uid; out_dir = args.output_dir" + NL +
    "    os.makedirs(out_dir, exist_ok=True)",
    "    uid = args.uid; out_dir = args.output_dir" + NL +
    "    os.makedirs(out_dir, exist_ok=True)" + NL +
    "    _ck_init(out_dir, args.device)   # [Task37 第四轮] 探针初始化（默认关闭）",
    '1a ck_init')

rep("    raw_px = float(args.pixel_size)" + NL +
    "    src = np.load(args.s1_npy, mmap_mode='r')" + NL +
    "    nF, H, W = src.shape",
    "    raw_px = float(args.pixel_size)" + NL +
    "    src = np.load(args.s1_npy, mmap_mode='r')" + NL +
    "    nF, H, W = src.shape" + NL +
    "    _ck_file('s1_file', args.s1_npy)   # [Task37 第四轮]",
    '1b s1_file')

gpu_xf_tail = "        xf = _XPM.asnumpy(xf_dev)" + NL + \
              "        _XPM.free_mempool()" + NL + \
              "    else:" + NL + \
              "        xf = np.zeros((nF, cxH, cxX), np.complex64)"
new_gpu_xf_tail = "        xf = _XPM.asnumpy(xf_dev)" + NL + \
                  "        _XPM.free_mempool()" + NL + \
                  "        _ck('xf_built', xf)   # [Task37 第四轮]" + NL + \
                  "    else:" + NL + \
                  "        xf = np.zeros((nF, cxH, cxX), np.complex64)"
rep(gpu_xf_tail, new_gpu_xf_tail, '1c xf(gpu)')
old_xf_end = "        if cxH - cH > 0 and ff.shape[0] - cH > 0: r[cxH - cH:, :cX] = ff[ff.shape[0] - cH:, :cX]" + NL + \
             "            xf[i] = r"
# 注意：host 分支的缩进与原版一致，锚定循环末两行
old_xf_end = "            if cxH - cH > 0 and ff.shape[0] - cH > 0: r[cxH - cH:, :cX] = ff[ff.shape[0] - cH:, :cX]" + NL + \
             "            xf[i] = r" + NL + \
             "    print(f\" bin2 + XCF build: {time.time()-t_b2:.1f}s\", flush=True)"
new_xf_end = "            if cxH - cH > 0 and ff.shape[0] - cH > 0: r[cxH - cH:, :cX] = ff[ff.shape[0] - cH:, :cX]" + NL + \
             "            xf[i] = r" + NL + \
             "    _ck('xf_built', xf)   # [Task37 第四轮]" + NL + \
             "    print(f\" bin2 + XCF build: {time.time()-t_b2:.1f}s\", flush=True)"
rep(old_xf_end, new_xf_end, '1d xf(cpu)')

# gc 两个分支后各打（gpu 在 free_mempool 前、cpu 在赋值后）
rep("        gc = _XPM.correct_global_from_xf_gpu(xf_dev, sp_global, cxH, xW, full_shifter," + NL +
    "                                             norm_bin2=norm_bin2," + NL +
    "                                             fft_workers=args.fft_workers," + NL +
    "                                             batch=max(1, args.workers))" + NL +
    "        _XPM.free_mempool()",
    "        gc = _XPM.correct_global_from_xf_gpu(xf_dev, sp_global, cxH, xW, full_shifter," + NL +
    "                                             norm_bin2=norm_bin2," + NL +
    "                                             fft_workers=args.fft_workers," + NL +
    "                                             batch=max(1, args.workers))" + NL +
    "        _XPM.free_mempool()" + NL +
    "        _ck('gc_built', gc)   # [Task37 第四轮]",
    '1e gc(gpu)')
rep("        gc = correct_global_from_xf(xf, sp_global, cxH, xW, full_shifter, fft_workers=args.fft_workers, norm_bin2=norm_bin2)" + NL +
    "    print(f\" GC: {gc.shape} mean={gc.mean():.4f} ({time.time()-t_g:.1f}s)\", flush=True)",
    "        gc = correct_global_from_xf(xf, sp_global, cxH, xW, full_shifter, fft_workers=args.fft_workers, norm_bin2=norm_bin2)" + NL +
    "        _ck('gc_built', gc)   # [Task37 第四轮]" + NL +
    "    print(f\" GC: {gc.shape} mean={gc.mean():.4f} ({time.time()-t_g:.1f}s)\", flush=True)",
    '1f gc(cpu)')

# sp_global 定稿（smooth 后）、sp_patch 定稿
rep("        print(f\" Smooth sp_global: weight={args.smooth_weight:.2f} max_delta={delta.max():.6f} mean_delta={delta.mean():.6f}\"" + NL +
    "              + (f\" [豁免 {int(or_protect.sum())} 帧：真实位移]\" if or_protect is not None else \"\"), flush=True)",
    "        print(f\" Smooth sp_global: weight={args.smooth_weight:.2f} max_delta={delta.max():.6f} mean_delta={delta.mean():.6f}\"" + NL +
    "              + (f\" [豁免 {int(or_protect.sum())} 帧：真实位移]\" if or_protect is not None else \"\"), flush=True)" + NL +
    "    _ck('sp_global_final', sp_global)   # [Task37 第四轮]",
    '1g sp_global_final')
rep("    print(f\" Interpolated patch shifts: {all_pat_shifts.shape} ({args.patch_group_n}-frame groups)\", flush=True)",
    "    _ck('sp_patch_final', all_pat_shifts)   # [Task37 第四轮]" + NL +
    "    print(f\" Interpolated patch shifts: {all_pat_shifts.shape} ({args.patch_group_n}-frame groups)\", flush=True)",
    '1h sp_patch_final')

open(p, 'w', encoding='utf-8', newline='').write(s)
print(f'part1 done, {n_patches_applied} patches')
