#!/usr/bin/env python3
""" _mrc_read.py — Task32 棒 2：纯 numpy MRC 2014 读取（不依赖 mrcfile 库，集群可用）。

职责（任务书_Task32_p23整合.md §5 棒 2）：
  · 解析 MRC 2014 头：nx/ny/nz、mode（0=int8 / 1=int16 / 2=float32 / 6=uint16）、
    mapc/mapr/maps 轴序、dmin/dmax、nsymbt；
  · 返回 (nz, ny, nx) 的 numpy 数组（按帧堆叠），按 mapc/mapr/maps 做轴序置换；
  · 头不合法（map 字串非 "MAP "、mode 不支持、轴序非 1/2/3 排列、数据长度不足）
    即报错退出（SystemExit），不静默。

MRC 2014 格式要点（1024 字节头，偏移按字节）：
  0/4/8   nx, ny, nz       (int32)  采样数（nx 最快）
  12      mode             (int32)
  24/28/32 mx, my, mz      (int32)
  36..44  cella x/y/z      (float32, Å)
  64/68/72 mapc, mapr, maps(int32)  快/中/慢变化轴对应的坐标轴号（1=x,2=y,3=z）
  76/80/84 dmin/dmax/dmean (float32)
  88/92   ispg, nsymbt     (int32)  nsymbt = 头后附加字节数
  196..   origin x/y/z     (float32)
  208     "MAP "           (4 bytes)
  212     machst           (4 bytes; 0x44 0x41 开头 = little-endian)
  216     rms              (float32)
  220     nlabl            (int32)
数据自 1024 + nsymbt 起，存储顺序为 (maps 轴最慢, mapr 轴次之, mapc 轴最快)。
"""
import os
import sys
import numpy as np

HEADER_SIZE = 1024
MODES = {0: np.dtype('int8'), 1: np.dtype('int16'),
         2: np.dtype('float32'), 6: np.dtype('uint16')}


def _die(msg):
    raise SystemExit(f"[_mrc_read] {msg}")


def read_header(path):
    """解析 MRC 头，返回 dict；头不合法直接 SystemExit（不静默）。"""
    if not os.path.isfile(path):
        _die(f"文件不存在: {path}")
    if os.path.getsize(path) < HEADER_SIZE:
        _die(f"文件小于 1024 字节，不是 MRC: {path}")
    with open(path, 'rb') as f:
        raw = f.read(HEADER_SIZE)

    # 字节序：优先按 machst 判定（0x44,0x41 = little）；否则双端尝试 map 字串。
    machst = raw[212:216]
    orders = ['<', '>']
    if machst[:2] == b'\x44\x41':
        orders = ['<']
    elif machst[:2] == b'\x44\x41'[::-1]:
        orders = ['>']
    hdr = None
    for o in orders:
        h = _parse_with_order(raw, o)
        if h['map'] == b'MAP ':
            hdr = h
            break
    if hdr is None:
        seen = {o: _parse_with_order(raw, o)['map'] for o in orders}
        _die(f"map 字串非 b'MAP '（machst={machst.hex()}），不是合法 MRC 2014 头: "
             f"{path}（各字节序实测 map={ {k: v.decode('latin1') for k, v in seen.items()} }）")
    return hdr


def _parse_with_order(raw, order):
    i32 = np.frombuffer(raw, dtype=order + 'i4', count=24, offset=0)
    cella = np.frombuffer(raw, dtype=order + 'f4', count=3, offset=36)   # 像胞 x/y/z
    cellb = np.frombuffer(raw, dtype=order + 'f4', count=3, offset=48)   # 像胞角 α/β/γ
    dval = np.frombuffer(raw, dtype=order + 'f4', count=3, offset=76)    # dmin/dmax/dmean
    origin = np.frombuffer(raw, dtype=order + 'f4', count=3, offset=196)
    rms = float(np.frombuffer(raw, dtype=order + 'f4', count=1, offset=216)[0])
    return dict(
        endian=order,
        nx=int(i32[0]), ny=int(i32[1]), nz=int(i32[2]),
        mode=int(i32[3]),
        nxstart=int(i32[4]), nystart=int(i32[5]), nzstart=int(i32[6]),
        mx=int(i32[7]), my=int(i32[8]), mz=int(i32[9]),
        cella=(float(cella[0]), float(cella[1]), float(cella[2])),
        cellb=(float(cellb[0]), float(cellb[1]), float(cellb[2])),
        mapc=int(i32[16]), mapr=int(i32[17]), maps=int(i32[18]),
        dmin=float(dval[0]), dmax=float(dval[1]), dmean=float(dval[2]),
        ispg=int(i32[22]), nsymbt=int(i32[23]),
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        map=raw[208:212], machst=raw[212:216],
        rms=rms,
        nlabl=int(np.frombuffer(raw, dtype=order + 'i4', count=1, offset=220)[0]),
    )


def read_mrc(path):
    """读取 MRC 为 (nz, ny, nx) numpy 数组（memmap + 轴序置换视图，按帧堆叠）。

    合法性校验失败一律 SystemExit，不静默。
    """
    h = read_header(path)
    if h['mode'] not in MODES:
        _die(f"不支持的 mode={h['mode']}（仅支持 0=int8/1=int16/2=float32/6=uint16）: {path}")
    nx, ny, nz = h['nx'], h['ny'], h['nz']
    if min(nx, ny, nz) <= 0:
        _die(f"非法采样数 nx/ny/nz={nx}/{ny}/{nz}: {path}")
    # 轴序必须是 1/2/3 的排列
    axes = (h['mapc'], h['mapr'], h['maps'])
    if sorted(axes) != [1, 2, 3]:
        _die(f"mapc/mapr/maps={axes} 不是 (1,2,3) 的排列: {path}")
    if h['nsymbt'] < 0:
        _die(f"非法 nsymbt={h['nsymbt']}: {path}")

    dtype = MODES[h['mode']]
    # 存储形状：dim0 = maps 轴长, dim1 = mapr 轴长, dim2 = mapc 轴长（最快）
    size_of_axis = {1: nx, 2: ny, 3: nz}
    shape_stored = (size_of_axis[h['maps']], size_of_axis[h['mapr']],
                    size_of_axis[h['mapc']])
    nbytes = int(np.prod(shape_stored)) * dtype.itemsize
    offset = HEADER_SIZE + h['nsymbt']
    if os.path.getsize(path) < offset + nbytes:
        _die(f"数据区不足：需要 {nbytes} 字节（offset={offset}），"
             f"文件仅 {os.path.getsize(path)} 字节: {path}")

    raw = np.memmap(path, dtype=dtype, mode='r', offset=offset,
                    shape=shape_stored)
    # 置换回 (nz, ny, nx)：当前 dim 对应轴 (maps, mapr, mapc)，
    # 目标轴顺序 (3, 2, 1)。
    cur_axes = (h['maps'], h['mapr'], h['mapc'])   # cur_axes[d] = 该 dim 的轴号
    order = [cur_axes.index(t) for t in (3, 2, 1)]
    out = raw.transpose(order)                     # 形状 (nz, ny, nx) 的视图
    out.flags.writeable = False
    return out


if __name__ == '__main__':
    # 独立自检：python _mrc_read.py <file.mrc>
    if len(sys.argv) != 2:
        _die("用法: python _mrc_read.py <file.mrc>")
    h = read_header(sys.argv[1])
    a = read_mrc(sys.argv[1])
    print(f"nx/ny/nz={h['nx']}/{h['ny']}/{h['nz']} mode={h['mode']} "
          f"mapc/mapr/maps={h['mapc']}/{h['mapr']}/{h['maps']} "
          f"dmin={h['dmin']:.6g} dmax={h['dmax']:.6g}")
    print(f"array shape={a.shape} dtype={a.dtype}")
