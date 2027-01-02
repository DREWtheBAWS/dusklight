"""BC7 texture compression with numpy: one byte per pixel instead of four. Only mode 6 of the format, which has one line
of 16 colors per block of 4 x 4 pixels, alpha included, and suits painted surfaces well."""
import numpy as np

WEIGHTS = np.float32([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64]) / 64


def _quantize(ends, opaque):
    """Endpoints to 7 bits per channel and one shared lowest bit."""
    best, error = None, None
    for low in (0, 1):
        q = np.clip(np.round((ends - low) / 2), 0, 127)
        off = ((q * 2 + low - ends) ** 2).sum(-1)
        if low == 0:
            best, error, bit = q, np.where(opaque, 1e9, off), np.zeros(off.shape, np.uint64)
        else:
            better = off < error
            best, bit = np.where(better[:, None], q, best), np.where(better, np.uint64(1), bit)
    return best, bit


def _nearest(blocks, a, b):
    way = b - a
    t = ((blocks - a[:, None]) * way[:, None]).sum(-1) / np.maximum((way * way).sum(-1), 1e-6)[:, None]
    return np.abs(np.clip(t, 0, 1)[..., None] - WEIGHTS).argmin(-1)


def _encode(blocks):
    """blocks: n x 16 x 4, 0 to 255. Gives n x 16 bytes."""
    opaque = blocks[..., 3].min(1) > 254.5
    middle = blocks.mean(1)
    away = blocks - middle[:, None]
    spread = np.einsum("nij,nik->njk", away, away)
    axis = spread[np.arange(len(blocks)), spread.diagonal(axis1=1, axis2=2).argmax(1)] + 1e-4
    for _ in range(6):
        axis = np.einsum("njk,nk->nj", spread, axis)
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
    t = (away * axis[:, None]).sum(-1)
    a = np.clip(middle + axis * t.min(1)[:, None], 0, 255)
    b = np.clip(middle + axis * t.max(1)[:, None], 0, 255)
    # With the steps known, the ends that fit them best.
    w = WEIGHTS[_nearest(blocks, a, b)]
    aa, ab, bb = ((1 - w) ** 2).sum(1), (w * (1 - w)).sum(1), (w * w).sum(1)
    ra, rb = (blocks * (1 - w)[..., None]).sum(1), (blocks * w[..., None]).sum(1)
    size = aa * bb - ab * ab
    fits = size > 1e-3
    size = np.where(fits, size, 1)[:, None]
    a = np.where(fits[:, None], np.clip((ra * bb[:, None] - rb * ab[:, None]) / size, 0, 255), a)
    b = np.where(fits[:, None], np.clip((rb * aa[:, None] - ra * ab[:, None]) / size, 0, 255), b)
    (qa, pa), (qb, pb) = _quantize(a, opaque), _quantize(b, opaque)
    real = [q * 2 + p[:, None].astype(np.float32) for q, p in ((qa, pa), (qb, pb))]
    index = _nearest(blocks, *real)
    # The first pixel's highest bit is not stored, so it has to be 0.
    turn = index[:, 0] > 7
    index = np.where(turn[:, None], 15 - index, index).astype(np.uint64)
    qa, qb = np.where(turn[:, None], qb, qa).astype(np.uint64), np.where(turn[:, None], qa, qb).astype(np.uint64)
    pa, pb = np.where(turn, pb, pa), np.where(turn, pa, pb)
    low = np.full(len(blocks), 64, np.uint64)
    high = np.zeros(len(blocks), np.uint64)
    at = 7
    for c in range(4):
        for q in (qa, qb):
            low |= q[:, c] << np.uint64(at)
            at += 7
    low |= pa << np.uint64(63)
    high |= pb
    at = 1
    for i in range(16):
        high |= index[:, i] << np.uint64(at)
        at += 3 if i == 0 else 4
    return np.stack([low, high], 1).astype("<u8").tobytes()


def compress(rgba):
    """rgba: h x w x 4, 0 to 1."""
    h, w = rgba.shape[:2]
    a = np.pad(rgba, ((0, -h % 4), (0, -w % 4), (0, 0)), mode="edge").astype(np.float32) * 255
    h, w = a.shape[:2]
    blocks = a.reshape(h // 4, 4, w // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)
    return b"".join(_encode(blocks[i:i + 16384]) for i in range(0, len(blocks), 16384))


def decompress(data, w, h):
    """The way back, for checks."""
    words = np.frombuffer(data, "<u8").reshape(-1, 2)
    low, high = words[:, 0], words[:, 1]
    ends = np.stack([(low >> np.uint64(7 + 7 * i)) & np.uint64(127) for i in range(8)], -1).astype(np.int64).reshape(-1, 4, 2)
    ends = ends * 2 + np.stack([low >> np.uint64(63), high & np.uint64(1)], -1).astype(np.int64)[:, None]
    places = [1] + [4 + 4 * i for i in range(15)]
    index = np.stack([(high >> np.uint64(p)) & np.uint64(7 if i == 0 else 15) for i, p in enumerate(places)], -1).astype(int)
    t = np.round(WEIGHTS[index] * 64).astype(np.int64)[..., None]
    out = ((64 - t) * ends[:, None, :, 0] + t * ends[:, None, :, 1] + 32) >> 6
    bw, bh = (w + 3) // 4, (h + 3) // 4
    return (out.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)[:h, :w] / 255).astype(np.float32)
