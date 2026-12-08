#!/usr/bin/env python3
"""
augment.py —— 数据增强库（B 的数据工程交付物，对应分工文件 2027.04）

设计目标
  1. 严格遵守接口契约第 3 节 transform 硬契约：
       I1, I2, mask = transform(I1, I2, mask)   # 三元组进、三元组出
     （每个 transform 额外接受可选 rng= 参数，便于显式控制随机源；
       不传时退回受控的全局默认流。这是向后兼容的扩展，不破坏三元组调用。）
  2. 几何变换对 I1 / I2 / mask 施加【完全相同】的操作，mask 绝不产生
     0/1 之外的值（本文件只用"纯索引操作"：翻转/旋转/带边距裁剪，
     本质是像素位置的重排，不做任何插值，因此天然满足"mask 用最近邻"）。
  3. 输出形状恒为 (C,256,256) / (1,256,256)，能通过 loader 的 _validate。
  4. 输出连续内存（np.ascontiguousarray），方便组员 D 直接 torch.from_numpy。

随机性（v0.3 修订）—— 契约要"可复现"指的是【划分的可复现】，与增强无关；
  增强本身允许随机，但必须受控、且在 DataLoader 多进程下不退化。本文件提供
  三档随机源，按需选用：
    (a) 全局默认流（不传 rng 时）：主进程按 base_seed 播种；在 DataLoader 子
        worker 里首次取用时，按 worker_id 派生统计独立的子流，避免各 worker
        复制同一初始状态、对同一 tile 做出【完全相同】的增强（伪随机退化）。
    (b) 显式 rng=Generator：完全由调用方决定，适合实验对拍。
    (c) seed_for_tile(tile_id, epoch)：由【样本身份】派生独立流——同一 tile 在
        同一 epoch 永远得到同一增强、不同 tile 互不撞车、跨进程可复现。
        推荐给 D 在 __getitem__ 里：transform(..., rng=seed_for_tile(tid, epoch))。
  set_seed(seed) 只改 (a) 的 base_seed，向后兼容。

依赖：仅 numpy（worker-safe 检测会可选地读 torch，无 torch 时自动降级，不强制依赖）。
"""
from __future__ import annotations

import hashlib
import numpy as np

# ---------- 随机性：统一受控、满足"可复现"且多进程不退化 ----------
_DEFAULT_SEED = 42
_base_seed = _DEFAULT_SEED
# _rng 为默认流；_rng_key 记录当前 _rng 是按什么上下文播种的（用于惰性重播种）
_rng = np.random.default_rng(np.random.SeedSequence(_base_seed))
_rng_key = ("main", _base_seed, None)


def _worker_id():
    """返回当前 DataLoader worker 的 id；非 worker（主进程/无 torch）返回 None。"""
    try:
        import torch
        wi = torch.utils.data.get_worker_info()
    except Exception:
        return None
    return None if wi is None else wi.id


def _default_rng():
    """惰性返回与当前进程上下文匹配的默认随机流。

    主进程：按 base_seed 播种（与历史行为一致）。
    DataLoader 子 worker：按 (base_seed, worker_id) 用 SeedSequence 派生统计独立
    子流，保证不同 worker 不再复制同一初始状态 → 不再对同一 tile 产生相同增强。
    """
    global _rng, _rng_key
    wid = _worker_id()
    key = ("worker" if wid is not None else "main", _base_seed, wid)
    if key != _rng_key:
        spawn_key = () if wid is None else (wid + 1,)
        _rng = np.random.default_rng(
            np.random.SeedSequence(_base_seed, spawn_key=spawn_key))
        _rng_key = key
    return _rng


def set_seed(seed: int = _DEFAULT_SEED):
    """重设默认随机源的 base_seed（只影响"不传 rng"的全局默认流）。"""
    global _base_seed, _rng, _rng_key
    _base_seed = int(seed)
    _rng = np.random.default_rng(np.random.SeedSequence(_base_seed))
    _rng_key = ("main", _base_seed, None)
    return _rng


def seed_for_tile(tile_id, epoch: int = 0, base_seed: int = _DEFAULT_SEED):
    """由样本身份派生一条【独立、稳定可复现】的随机流。

    - 同一 (tile_id, epoch) 跨进程/跨运行得到完全相同的流 -> 逐样本可复现；
    - 不同 tile_id / epoch 得到互不相关的流 -> 既不退化又保持多样；
    - 哈希用 blake2b（不依赖 PYTHONHASHSEED），故 tile_id 为字符串时也稳定。

    推荐给 D：transform(..., rng=seed_for_tile(self.tile_ids[idx], epoch))
    """
    digest = hashlib.blake2b(
        f"{tile_id}|{int(epoch)}".encode("utf-8"), digest_size=8).digest()
    n = int.from_bytes(digest, "big")
    return np.random.default_rng(
        np.random.SeedSequence([base_seed, n & 0xFFFFFFFF, (n >> 32) & 0xFFFFFFFF]))


def _get_rng(rng):
    return rng if rng is not None else _default_rng()


def _contig(a: np.ndarray, mask: bool) -> np.ndarray:
    """统一 dtype 与内存布局；mask 固定 float32 且仍只含 {0,1}。"""
    a = np.ascontiguousarray(a)
    if mask:
        a = a.astype(np.float32, copy=False)
    return a


# ---------- 三个核心几何增强（签名一律 (I1, I2, mask, rng=None)） ----------
def random_flip(I1, I2, mask, rng=None):
    """以 0.5 概率各自独立地做水平/垂直翻转（可叠加）。索引重排，无插值。"""
    r = _get_rng(rng)
    do_h = r.random() < 0.5
    do_v = r.random() < 0.5
    if do_h:
        I1, I2, mask = I1[:, :, ::-1], I2[:, :, ::-1], mask[:, :, ::-1]
    if do_v:
        I1, I2, mask = I1[:, ::-1, :], I2[:, ::-1, :], mask[:, ::-1, :]
    return _contig(I1, False), _contig(I2, False), _contig(mask, True)


def random_rot90(I1, I2, mask, rng=None):
    """随机旋转 0/90/180/270 度（CHW 里空间轴是轴1、轴2）。索引重排，无插值。"""
    # rot90 会交换 H、W 两轴，仅对正方形 patch 安全；当前数据恒为 256×256，
    # 这里加断言做防御：一旦切片尺寸改成非正方形，立刻报清楚原因。
    assert I1.shape[1] == I1.shape[2], \
        "random_rot90 仅对正方形 patch 安全（rot90 会交换 H/W，破坏输出尺寸）"
    r = _get_rng(rng)
    k = int(r.integers(0, 4))
    I1, I2, mask = (np.rot90(a, k=k, axes=(1, 2)) for a in (I1, I2, mask))
    return _contig(I1, False), _contig(I2, False), _contig(mask, True)


def random_crop(I1, I2, mask, padding: int = 16, rng=None):
    """随机裁剪（先按 padding 扩边，再随机取回原尺寸窗口）。

    - 影像用边缘复制扩边（不引入黑边伪影）；mask 用 0 扩边（0=未变，语义正确）。
    - 裁剪是切片、非缩放，输出尺寸 = 原 H/W（默认数据已切成 256，故仍为 256），
      满足 loader 对 H=W=256 的断言；mask 全程只做切片，值恒为 {0,1}。
    - 注意：影像按边缘复制扩边、mask 按 0 扩边，裁到最贴边窗口时存在
      "增强边界标签噪声"（详见数据质量报告），当前变化贴边比例极低、可接受。
    """
    r = _get_rng(rng)
    C, H, W = I1.shape
    pad = int(padding)
    if pad <= 0:
        return _contig(I1, False), _contig(I2, False), _contig(mask, True)

    pad_hw = ((pad, pad), (pad, pad))                       # (上,下),(左,右)
    I1p = np.pad(I1, ((0, 0),) + pad_hw, mode="edge")
    I2p = np.pad(I2, ((0, 0),) + pad_hw, mode="edge")
    maskp = np.pad(mask, ((0, 0),) + pad_hw, mode="constant", constant_values=0.0)

    top = int(r.integers(0, 2 * pad + 1))
    left = int(r.integers(0, 2 * pad + 1))
    I1c = I1p[:, top:top + H, left:left + W]
    I2c = I2p[:, top:top + H, left:left + W]
    maskc = maskp[:, top:top + H, left:left + W]
    return _contig(I1c, False), _contig(I2c, False), _contig(maskc, True)


# ---------- 组合器：像点菜一样把多个增强串成一个 transform ----------
class Compose:
    """把若干 transform 串成一条流水线，自身仍满足三元组契约。

    用法：ds = ChangeDataset("LEVIR-CD", "train", transform=Compose([random_flip, random_rot90]))
    传 rng= 时整条流水线共用同一条随机流（与 seed_for_tile 配合可逐样本可复现）。
    """
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, I1, I2, mask, rng=None):
        for f in self.transforms:
            I1, I2, mask = f(I1, I2, mask, rng=rng)
        return I1, I2, mask


# ---------- 自检：python augment.py 直接跑，全过才说明增强没把 mask 改坏 ----------
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    def _fake(channels=3):
        I1 = rng.random((channels, 256, 256)).astype(np.float32)
        I2 = rng.random((channels, 256, 256)).astype(np.float32)
        m = rng.choice([0, 1], size=(1, 256, 256), p=[0.85, 0.15]).astype(np.float32)
        return I1, I2, m

    def _check_shape(a, b, m, name):
        assert a.shape == (a.shape[0], 256, 256), f"{name}: I 形状应为 (C,256,256)"
        assert a.shape == b.shape, f"{name}: I1/I2 形状不一致"
        assert m.shape == (1, 256, 256), f"{name}: mask 应为 (1,256,256)"
        assert a.dtype == np.float32 and m.dtype == np.float32, f"{name}: dtype 应 float32"
        assert set(np.unique(m).tolist()) <= {0.0, 1.0}, f"{name}: mask 含 0/1 之外的值"
        assert 0.0 <= a.min() and a.max() <= 1.0, f"{name}: 影像越界"
        assert a.flags["C_CONTIGUOUS"], f"{name}: 输出应连续内存(torch 友好)"

    # 1) 每个函数都满足三元组契约 + 形状/值域
    for fn in (random_flip, random_rot90, random_crop):
        a, b, m = _fake()
        a, b, m = fn(a, b, m)
        _check_shape(a, b, m, fn.__name__)

    # 2) mask 像素数守恒（翻转/旋转只搬位置不增删，变化像素总数不变）
    for fn in (random_flip, random_rot90):
        a, b, m = _fake()
        n0 = int(m.sum())
        _, _, m2 = fn(a, b, m)
        assert int(m2.sum()) == n0, f"{fn.__name__}: 变化像素数不应改变"

    # 3) 确定性：同一 seed 两次调用 random_crop 结果逐位一致（满足"可复现"）
    a, b, m = _fake()
    r1 = np.random.default_rng(123); r2 = np.random.default_rng(123)
    o1 = random_crop(a, b, m, rng=r1)
    o2 = random_crop(a, b, m, rng=r2)
    assert np.array_equal(o1[0], o2[0]) and np.array_equal(o1[2], o2[2]), \
        "同 seed 的 random_crop 必须可复现"

    # 4) Compose 串联后仍是合法三元组
    comp = Compose([random_flip, random_rot90, random_crop])
    a, b, m = comp(*_fake())
    _check_shape(a, b, m, "Compose")

    # 5) 随机源可复现：seed_for_tile 同 (tile,epoch) 同流、异 tile 异流
    x1 = seed_for_tile("tile_007", 3).random()
    x2 = seed_for_tile("tile_007", 3).random()
    x3 = seed_for_tile("tile_008", 3).random()
    assert x1 == x2, "seed_for_tile 同 (tile_id,epoch) 必须可复现"
    assert x1 != x3, "seed_for_tile 不同 tile_id 必须派生不同流"

    # 6) 几何同步：左上角的变化区翻转后须整体搬到右上角，I1/I2 同步跟走
    a, b, _ = _fake()
    m = np.zeros((1, 256, 256), np.float32); m[0, :64, :64] = 1.0   # 仅左上角标变化
    _, _, mf = random_flip(a, b, m, rng=np.random.default_rng(0))    # 必触发水平翻转需固定
    # 用确定 rng 强制水平翻转：取首个 <0.5、第二个 >0.5 的流
    for s in range(200):
        rr = np.random.default_rng(s)
        if rr.random() < 0.5 and rr.random() > 0.5:                   # do_h=T, do_v=F
            _, _, mf = random_flip(a, b, m, rng=np.random.default_rng(s)); break
    assert mf[0, :64, -64:].sum() == 64 * 64, "水平翻转后变化区应整体移到右上角"
    assert mf[0, :64, :64].sum() == 0, "水平翻转后左上角应无变化残留"

    print("augment.py 自检全部通过 [OK]")
    print("  函数             =", "random_flip / random_rot90 / random_crop / Compose")
    print("  随机源           = 全局默认流(worker-safe) / 显式 rng / seed_for_tile(tile_id,epoch)")
    print("  契约             = transform(I1,I2,mask)->(I1,I2,mask) 三元组")
    print("  输出 shape/dtype = (C,256,256)&(1,256,256) / float32，mask 属于 {0,1}")
