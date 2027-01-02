#!/usr/bin/env python3
"""Redraws the game's own textures at several times their size, with relief, roughness and metal.

Nothing is downloaded and no model is involved: layouts and colors come from the originals, the marble, stone and
metal in them is drawn by the code below. What comes out is made from the game's textures, so it stays on your PC.

  1. Run the game with the path tracing mod and its dev file set to "dumpTextures 1" and "dump 1". The mod writes
     what is drawn to <user folder>/mod_data/<mod>/textures. Or get all of them with read_textures.py.
  2. redraw_textures.py <user folder> [name ...]     names as in RECIPES; all of them when left out

Needs numpy and OpenImageIO. The Python that comes with Blender has both.
"""

import argparse
import concurrent.futures
import fnmatch
import os
import struct
import sys
import time
import zlib

import numpy as np

import hylian_letters
import bc7
import texture_outlines

MOD = "dev.drewthebaws.pathtrace_mod"
REPEAT, MIRROR = 1, 2


# ---- basics --------------------------------------------------------------------------------------

def load_tga(path):
    data = open(path, "rb").read()
    w, h = struct.unpack("<HH", data[12:16])
    a = np.frombuffer(data, np.uint8, w * h * 4, 18).reshape(h, w, 4)
    return a[..., [2, 1, 0, 3]].astype(np.float32) / 255


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def luma(c):
    return c[..., 0] * 0.3 + c[..., 1] * 0.59 + c[..., 2] * 0.11


def frequencies(shape):
    return np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None, :]


def blur(a, sigma):
    """Soft blur of something that repeats."""
    if sigma <= 0:
        return a
    fy, fx = frequencies(a.shape)
    k = np.exp(-2 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy))
    if a.ndim == 3:
        return np.stack([blur(a[..., c], sigma) for c in range(a.shape[2])], -1)
    return np.fft.irfft2(np.fft.rfft2(a) * k, a.shape).astype(np.float32)


def sample(a, x, y):
    """Reads between the pixels of something that repeats."""
    h, w = a.shape[:2]
    left, top = np.floor(x), np.floor(y)
    fx, fy = (x - left).astype(np.float32), (y - top).astype(np.float32)
    if a.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    x0, y0 = left.astype(np.int32) % w, top.astype(np.int32) % h
    x1, y1 = x0 + 1, y0 + 1
    x1[x1 == w] = 0
    y1[y1 == h] = 0
    y0 *= w
    y1 *= w
    flat = a.reshape((h * w,) + a.shape[2:])
    upper = np.take(flat, y0 + x0, 0) * (1 - fx) + np.take(flat, y0 + x1, 0) * fx
    lower = np.take(flat, y1 + x0, 0) * (1 - fx) + np.take(flat, y1 + x1, 0) * fx
    return upper * (1 - fy) + lower * fy


def grid(shape):
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    return x.astype(np.float32), y.astype(np.float32)


def noise(shape, seed, largest, smallest=1.5, slope=1.0, angle=0.0, stretch=1.0):
    """Cloudy noise that repeats: features from largest to smallest pixels, with an average of 0 and a spread of 1."""
    rng = np.random.default_rng(seed)
    fy, fx = frequencies(shape)
    u = fx * np.cos(angle) + fy * np.sin(angle)
    v = -fx * np.sin(angle) + fy * np.cos(angle)
    f = np.sqrt((u * stretch) ** 2 + v * v)
    f[0, 0] = 1
    band = f ** -(1 + slope) * (1 - np.exp(-(f * largest) ** 4)) * np.exp(-(f * smallest) ** 2)
    band[0, 0] = 0
    a = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape)) * band, shape)
    return (a / max(a.std(), 1e-9)).astype(np.float32)


# ---- materials -----------------------------------------------------------------------------------

def veins(shape, seed, spacing, width, bend, angle):
    """Cracks filled with another mineral: long, mostly one way, thick and thin. 0 to 1."""
    x, y = grid(shape)
    dx = noise(shape, seed + 1, spacing, 2, 0.55) * bend
    dy = noise(shape, seed + 2, spacing, 2, 0.55) * bend
    field = sample(noise(shape, seed, spacing * 1.3, spacing / 5, 0.9, angle, 0.28), x + dx, y + dy)
    gy, gx = np.gradient(blur(field, 1.5))
    distance = np.abs(field) / np.maximum(np.hypot(gx, gy), 0.3 / spacing)
    w = width * np.exp(0.9 * noise(shape, seed + 3, spacing * 0.7, spacing / 20, 0.7))
    fade = smooth(0.0, 1.6, noise(shape, seed + 4, spacing * 1.2, spacing / 8, 0.8))
    return np.exp(-(distance / np.maximum(w, 0.35)) ** 1.1) * fade


def marble(shape, seed, unit, angle=0.6):
    """Clouds (-1 to 1) and two sets of veins (0 to 1). unit is the size of a slab in pixels."""
    x, y = grid(shape)
    dx = noise(shape, seed + 11, unit * 0.5, 2, 0.7) * unit * 0.05
    dy = noise(shape, seed + 12, unit * 0.5, 2, 0.7) * unit * 0.05
    clouds = sample(noise(shape, seed + 10, unit * 0.55, 1.5, 0.45, angle, 0.45), x + dx, y + dy)
    # Where pieces broke and grew together again there are patches with clear borders.
    patches = sample(noise(shape, seed + 13, unit * 0.3, unit / 25, 0.9, angle, 0.5), x + dx * 1.6, y + dy * 1.6)
    clouds = clouds * 0.65 + np.tanh(patches * 2.5) * 0.35
    bold = veins(shape, seed + 20, unit * 0.9, unit / 260, unit * 0.022, angle)
    halo = blur(bold, unit / 60) * 1.3
    fine = veins(shape, seed + 30, unit * 0.35, unit / 700, unit * 0.012, angle + 0.7)
    return np.tanh(clouds * 0.95), np.clip(bold + halo * 0.5, 0, 1), fine


def rock(shape, seed, unit):
    """Height of a hewn stone face, about -1 to 1, and its pits, 0 to 1."""
    x, y = grid(shape)
    dx = noise(shape, seed + 1, unit * 0.3, 4, 0.9) * unit * 0.03
    dy = noise(shape, seed + 2, unit * 0.3, 4, 0.9) * unit * 0.03
    broad = sample(noise(shape, seed, unit * 0.7, unit / 14, 1.2, 0.4, 0.5), x + dx, y + dy)
    # Stone breaks off in steps rather than rolling.
    layers = sample(noise(shape, seed + 3, unit * 0.5, unit / 16, 1.3, 0.4, 0.4), x + dx, y + dy) * 0.9
    step = np.floor(layers)
    flakes = (step + smooth(0.4, 1.0, layers - step)) / 0.9
    grain = noise(shape, seed + 4, unit / 12, 1.5, 0.5)
    spots = noise(shape, seed + 5, unit / 9, unit / 70, 0.5)
    pits = smooth(1.9, 2.9, spots + 0.5 * noise(shape, seed + 6, unit, unit / 6, 1.0))
    return broad * 0.5 + flakes * 0.35 + grain * 0.04 - pits * 0.25, pits


# ---- layouts -------------------------------------------------------------------------------------

def boxes(shape, scale, rects, seed, chip, size):
    """Which slab each pixel belongs to and how far it is from that slab's edge, in pixels. rects are x0, y0, x1, y1
    in pixels of the original and may run over the right and bottom edge. Chipped corners by the noise in chip."""
    w, h = size
    x, y = grid(shape)
    x, y = (x + 0.5) / scale, (y + 0.5) / scale
    which = np.zeros(shape, np.int32)
    edge = np.full(shape, -1e3, np.float32)
    for i, (x0, y0, x1, y1) in enumerate(rects):
        for ox in (0, w, -w):
            for oy in (0, h, -h):
                if x0 + ox >= w or x1 + ox <= 0 or y0 + oy >= h or y1 + oy <= 0:
                    continue
                ax = np.minimum(x - x0 - ox, x1 + ox - x) * scale
                ay = np.minimum(y - y0 - oy, y1 + oy - y) * scale
                # Corners are a little rounder than edges.
                d = np.minimum(np.minimum(ax, ay), (ax + ay) * 0.75 - 0.5)
                better = d > edge
                which[better] = i
                edge[better] = d[better]
    wear = noise(shape, seed, 50, 4, 0.9)
    edge = edge - chip * (0.5 * smooth(1.0, 2.6, wear) + 0.2 * np.abs(noise(shape, seed + 1, 40, 2, 0.8)))
    return which, edge


def per_slab(which, values):
    return np.asarray(values, np.float32)[which]


def shuffled(field, which, count, seed):
    """Cuts each slab from another part of the field, so that veins stop at the joints."""
    rng = np.random.default_rng(seed)
    x, y = grid(which.shape)
    flip = per_slab(which, rng.choice([-1, 1], count))
    return sample(field, x * flip + per_slab(which, rng.integers(0, 4096, count)),
                  y + per_slab(which, rng.integers(0, 4096, count)))


# ---- tracing drawn shapes ------------------------------------------------------------------------

def pad_source(a, wraps, n):
    for axis, wrap in ((1, wraps[0]), (0, wraps[1])):
        widths = [(0, 0)] * a.ndim
        widths[axis] = (n, n)
        mode = "wrap" if wrap == REPEAT else "symmetric" if wrap == MIRROR else "edge"
        a = np.pad(a, widths, mode)
    return a


def enlarge(a, k):
    """Smooth enlargement, pixel centers kept."""
    h, w = a.shape[:2]
    x, y = grid((h * k, w * k))
    x, y = (x + 0.5) / k - 0.5, (y + 0.5) / k - 0.5
    fx, fy = x - np.floor(x), y - np.floor(y)
    # Smoother than straight lines between pixels, and never overshoots.
    sx, sy = np.floor(x) + mix(fx, smooth(0, 1, fx), 0.4), np.floor(y) + mix(fy, smooth(0, 1, fy), 0.4)
    return sample(a, sx, sy)


def flow(a, sigma, rho):
    """Direction along the lines of a picture, and how clear they are."""
    l = blur(luma(a) if a.ndim == 3 else a, sigma)
    gy, gx = np.gradient(l)
    jxx, jyy, jxy = blur(gx * gx, rho), blur(gy * gy, rho), blur(gx * gy, rho)
    angle = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
    strength = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-5)
    return np.cos(angle), np.sin(angle), strength, l


def straighten(tx, ty):
    """Lines that run nearly level or upright are meant to."""
    level, upright = np.abs(ty) < 0.22, np.abs(tx) < 0.22
    return (np.where(level, np.sign(tx), np.where(upright, 0, tx)).astype(np.float32),
            np.where(upright, np.sign(ty), np.where(level, 0, ty)).astype(np.float32), level | upright)


def along(a, tx, ty, length, step=1.0):
    """Averages along the lines, which takes the steps out of them."""
    x, y = grid(a.shape[:2])
    channels = a if a.ndim == 3 else a[..., None]
    packed = np.concatenate([channels, tx[..., None], ty[..., None]], -1).astype(np.float32)
    total, weight = channels.copy(), 1.0
    for side in (1, -1):
        px, py, dx, dy = x, y, tx * side * step, ty * side * step
        for i in range(length):
            px, py = px + dx, py + dy
            read = sample(packed, px, py)
            nx, ny = read[..., -2], read[..., -1]
            turn = np.where(nx * dx + ny * dy < 0, -step, step)
            dx, dy = nx * turn, ny * turn
            w = np.exp(-2 * ((i + 1) / length) ** 2)
            total = total + read[..., :-2] * w
            weight += w
    total = total / weight
    return total if a.ndim == 3 else total[..., 0]


def fill_in(rgba, gone):
    """Continues the colors around the pixels in gone over them."""
    c = rgba[..., :3]
    known = (~gone).astype(np.float32)
    filled = np.broadcast_to(c[~gone].mean(0), c.shape)
    # From far to near, each only where it has something to go by.
    for sigma in (40, 15, 6, 2.5, 1):
        weight = blur(known, sigma)
        filled = mix(filled, blur(c * known[..., None], sigma) / np.maximum(weight, 0.01)[..., None],
                     smooth(0.02, 0.15, weight)[..., None])
    c[gone] = np.clip(filled, 0, 1)[gone]


def without_noise(a):
    """Medians where neighbours agree on no direction. Keeps lines, even those one pixel wide."""
    around = np.stack([np.roll(a, (y, x), (0, 1)) for y in (-1, 0, 1) for x in (-1, 0, 1)])
    quiet = blur(np.median(around, 0), 0.5)
    _, _, clear, _ = flow(a, 0.8, 2.5)
    strong = np.abs(blur(luma(a), 0.8) - blur(luma(a), 4)) / np.maximum(blur(luma(a), 4), 0.05)
    return mix(quiet, a, np.maximum(smooth(0.6, 0.85, clear) * smooth(0.10, 0.25, strong), smooth(0.35, 0.6, strong))[..., None])


def spread_out(a):
    for axis in (0, 1):
        a = np.maximum(a, np.maximum(np.roll(a, 1, axis), np.roll(a, -1, axis)))
    return a


def drawn_lines(l):
    """Where a picture has lines and borders rather than grain, 0 to 1."""
    gy, gx = np.gradient(blur(l, 0.7))
    jxx, jyy, jxy = blur(gx * gx, 1.3), blur(gy * gy, 1.3), blur(gx * gy, 1.3)
    clear = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 2e-5)
    # Small curls turn within a few pixels, but are stronger than grain.
    strong = np.sqrt(np.maximum(jxx + jyy, 0)) / np.maximum(blur(l, 3), 0.05)
    return blur(np.maximum(smooth(0.45, 0.75, clear), smooth(0.10, 0.18, strong)), 0.7)


def calm(a):
    """Takes the grain out of a picture and leaves its borders: each pixel becomes the average of those around it that
    look alike. Faint lines are no grain: where neighbours agree on a direction, much less is taken out."""
    l = luma(a)
    lines = drawn_lines(l)[..., None]
    around = np.stack([np.roll(l, (y, x), (0, 1)) for y in (-1, 0, 1) for x in (-1, 0, 1)])
    # The grain is what is left in most of the picture. Fine drawings have more, and need their lines.
    grain = float(np.clip(np.median(np.abs(l - np.median(around, 0))) * 1.5, 0.008, 0.045))
    start, gentle = a, None
    for reach, alike in ((1, 1.6), (2, 3.2), (2, 2.6), (3, 2.2)):
        soft = blur(a, 0.6)
        total, weight = np.zeros_like(a), np.zeros(l.shape, np.float32)
        for y in range(-reach, reach + 1):
            for x in range(-reach, reach + 1):
                d = ((np.roll(soft, (y, x), (0, 1)) - soft) ** 2).sum(-1)
                w = np.exp(-d / (2 * 3 * (grain * alike) ** 2) - (x * x + y * y) / (reach * reach))
                total += np.roll(a, (y, x), (0, 1)) * w[..., None]
                weight += w
        if gentle is None:
            gentle = total / weight[..., None]
            a = start
        else:
            a = total / weight[..., None]
    return mix(a, gentle, lines).astype(np.float32)


def combed(a):
    """Takes grain and steps out of lines and moldings, along them, before they are outlined."""
    tx, ty, clear, _ = flow(a, 0.7, 2.0)
    sx, sy, _ = straighten(tx, ty)
    a = mix(a, along(a, sx, sy, 4), (0.8 * smooth(0.55, 0.9, clear))[..., None])
    # Long straight ones can take much more of it.
    tx, ty, clear, _ = flow(a, 0.7, 4.0)
    sx, sy, straight = straighten(tx, ty)
    sure = smooth(0.80, 0.95, clear) * straight
    return mix(a, along(a, sx, sy, 14), np.minimum(sure, smooth(0.5, 0.9, blur(sure, 2)))[..., None]).astype(np.float32)


def by_outlines(source, guides, k):
    """Enlarges k times without mixing what lies on different sides of the outlines in guides."""
    h, w = source.shape[:2]
    small = [g.reshape(h, k, w, k).mean((1, 3)) for g in guides]
    x, y = grid((h * k, w * k))
    x, y = (x + 0.5) / k - 0.5, (y + 0.5) / k - 0.5
    ix, iy = np.rint(x).astype(np.int32), np.rint(y).astype(np.int32)
    total = np.zeros((h * k, w * k, 3), np.float32)
    weight = np.zeros((h * k, w * k), np.float32)
    for oy in range(-2, 3):
        for ox in range(-2, 3):
            px, py = np.clip(ix + ox, 0, w - 1), np.clip(iy + oy, 0, h - 1)
            at = py * w + px
            far = ((x - ix - ox) ** 2 + (y - iy - oy) ** 2) * 0.9
            for g, low in zip(guides, small):
                far = far + np.minimum((np.take(low, at) - g) ** 2 * 14, 20)
            m = np.exp(-far) + 1e-12
            total += np.take(source.reshape(-1, 3), at, 0) * m[..., None]
            weight += m
    return total / weight[..., None]


# ---- results -------------------------------------------------------------------------------------

class Result:
    """color (gamma, h x w x 3), height in pixels, rough and metal from 0 to 1."""

    def __init__(self, color, height, rough, metal=0.0):
        shape = color.shape[:2]
        self.color = np.clip(color, 0, 1).astype(np.float32)
        self.height = np.broadcast_to(np.float32(height), shape)
        self.rough = np.broadcast_to(np.float32(rough), shape)
        self.metal = np.broadcast_to(np.float32(metal), shape)
        self.alpha = np.ones(shape, np.float32)
        self.emblem = None  # x0, y0, x1, y1 of a symbol in otherwise new stone
        self.by_hand = False  # parts of it are drawn by hand
        self.own_outline = False  # the recipe has made alpha already
        self.drawn = False  # follows the shapes of the original, rather than being new stone


# Rods, flutes and moldings that run straight: parts of a texture, as x0, y0, x1, y1, and the axis they run along.
STRAIGHT = {
    "E_lv6_obj632block*": [(0, 34, 128, 62, "y"), (0, 0, 128, 32, "x")],
    "E_lv6r02_ramp*": [(46, 24, 64, 128, "y"), (33, 40, 46, 128, "y"), (0, 0, 46, 22, "x")],
    "R_cercle*": [(85, 0, 114, 32, "x"), (0, 50, 38, 128, "y")],
    "R_lv6stopper*": [(28, 64, 53, 128, "y"), (28, 0, 128, 5, "x"), (28, 22, 128, 28, "x")],
    "R_togetrap*": [(0, 46, 21, 128, "y"), (0, 0, 128, 22, "x")],
}


# Patterns of lines one or two pixels apart, which would run into each other when evened along their way.
TINY = ("Lv9_candl*", "D_aotubo*")
# Strong noise over everything, which has to go before shapes are looked for.
GRAINY = ("cs_boss", "cs_obj_body", "cs_b_body")

# Flat rectangles that mark where something else goes on top, as x0, y0, x1, y1. Their edges show; the skin goes on there.
PATCHES = {"besu_face": [(10, 48, 26, 77), (24, 37, 39, 52)]}
# Where single dark pixels are freckles, as x0, y0, x1, y1. They are taken out and drawn as round dots at the end.
FRECKLES = {"besu_face": (0, 66, 26, 84)}


class Source:
    def __init__(self, name, file, wraps, folder, target):
        self.name, self.file, self.wraps = name, file, wraps
        self.rgba = load_tga(os.path.join(folder, file + ".tga"))
        alpha = self.rgba[..., 3]
        self.cut_out = np.mean(alpha < 0.5) > 0.01 and np.mean((alpha > 0.1) & (alpha < 0.9)) < 0.15
        if self.cut_out:
            # What lies under the transparent parts never shows: leftovers of the compression in blocks.
            fill_in(self.rgba, alpha < 0.5)
        self.original = self.rgba.copy()
        for pattern, parts in STRAIGHT.items():
            for x0, y0, x1, y1, axis in parts if fnmatch.fnmatchcase(name, pattern) else ():
                part = self.rgba[y0:y1, x0:x1, :3]
                part[:] = mix(part, part.mean(0 if axis == "y" else 1, keepdims=True), 0.9)
        for x0, y0, x1, y1 in PATCHES.get(name.lower(), ()):
            gone = np.zeros(alpha.shape, bool)
            gone[y0:y1, x0:x1] = True
            fill_in(self.rgba, gone)
        self.dots = self.freckles(*FRECKLES[name.lower()]) if name.lower() in FRECKLES else []
        self.tiny = any(fnmatch.fnmatchcase(name, n) for n in TINY)
        if any(fnmatch.fnmatchcase(name, n) for n in GRAINY):
            for _ in range(2):
                self.rgba[..., :3] = without_noise(self.rgba[..., :3])
        self.stain = "shimi" in name.lower()  # lies flat on what is below it
        self.size = self.rgba.shape[1], self.rgba.shape[0]
        self.inlays = []  # (mask at full size, color) of what is drawn anew in gold
        self.scale = 1
        while max(self.size) * self.scale < target and self.scale < 16:
            self.scale *= 2
        self.shape = self.size[1] * self.scale, self.size[0] * self.scale
        self.px = max(self.shape) / 1024
        self.seed = zlib.crc32(name.encode()) % 100000

    def freckles(self, x0, y0, x1, y1):
        """Takes single dark pixels out of the original. Where they were, and how much is left of the light there."""
        rgb, dots = self.rgba[..., :3], []
        l = np.pad(luma(rgb), 3, mode="edge")
        around = np.lib.stride_tricks.sliding_window_view(l, (7, 7)).reshape(*rgb.shape[:2], 49)
        usual = np.percentile(around, 65, axis=-1)
        left = luma(rgb) / np.maximum(usual, 1e-3)
        for y in range(y0, y1):
            for x in range(x0, x1):
                if left[y, x] < 0.86 and left[y, x] <= left[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].min() + 1e-6:
                    dots.append((x + 0.5, y + 0.5, float(left[y, x])))
        gone = np.zeros(left.shape, bool)
        gone[y0:y1, x0:x1] = left[y0:y1, x0:x1] < 0.93
        if gone.any():
            fill_in(self.rgba, gone)
        return dots

    def part(self, x0, y0, x1, y1):
        """Only these pixels of the original, as if it was a texture of its own."""
        r = Source.__new__(Source)
        r.__dict__.update(self.__dict__)
        r.rgba, r.original = self.rgba[y0:y1, x0:x1].copy(), self.original[y0:y1, x0:x1].copy()
        r.size, r.shape = (x1 - x0, y1 - y0), ((y1 - y0) * self.scale, (x1 - x0) * self.scale)
        r.wraps, r.inlays, r.seed = tuple(0 for _ in self.wraps), [], self.seed + 131 * x0 + 17 * y0
        return r

    def enlarged(self, sigma):
        """The original without details smaller than sigma of its pixels."""
        n = 16
        a = enlarge(blur(pad_source(self.rgba[..., :3], self.wraps, n), sigma), self.scale)
        return self.crop(a, n)

    def crop(self, a, n):
        n *= self.scale
        return a[n:a.shape[0] - n, n:a.shape[1] - n]

    def exact(self, metal=None, smallest=2.5, faint=1.0, quick=False):
        """The original with exact outlines: lines and arcs instead of steps. Each place takes its color from pixels of
        the original on its side of the outlines. Second, with metal: where gold is, 0 to 1.

        metal: "mixed" looks for what is yellow. A function gets the source and returns where gold is inlaid.
        smallest: area of the smallest shapes that are only lighter or darker. faint below 1 also follows weaker outlines.
        quick: smooth outlines instead of fitted lines and arcs, for what has thousands of specks and no design."""
        n, rim = 6, 16
        k = self.scale
        gold = metal(self) if callable(metal) else None  # may tidy up the original first
        raw = pad_source(self.rgba[..., :3], self.wraps, n + rim)
        wide = calm(raw)
        if not self.tiny:
            wide = combed(wide)
        source = wide[rim:-rim, rim:-rim]
        l = luma(wide)
        base = np.maximum(blur(l, max(min(self.size) / 18, 4)), 0.03)
        detail = ((l - base) / np.maximum(base, 0.15))[rim:-rim, rim:-rim]
        levels = [faint * level for level in (-0.24, -0.09, 0.09, 0.24)]
        if quick:
            field = enlarge(blur(detail, 0.6), k)
            light = sum(smooth(level - 0.04, level + 0.04, field) for level in levels)
        else:
            light = sum(texture_outlines.redraw(detail, level, k, clear=0.10 * faint, smallest=smallest) for level in levels)
        guides = [light * 3]
        if gold is not None:
            guides.append(pad_source(gold, self.wraps, n * k) * 4)
        elif metal:
            mask = metal_mask(source)
            near = spread_out(mask)
            # Its edges shine nearly white.
            shine = smooth(0.62, 0.78, luma(source)) * smooth(0.03, 0.10, source[..., 0] - source[..., 2]) * (near > 0.6)
            guides.append(texture_outlines.redraw(np.maximum(mask, shine), 0.5, k, clear=0.3) * 4)
        color = self.crop(by_outlines(source, guides, k), n)
        return color, self.crop(guides[1] / 4, n) if metal else np.zeros(self.shape, np.float32)

    def shape_of(self, field, curved=False):
        """A shape of the original, where field is above 0.5, at full size with smooth outlines."""
        n = 6
        soft = blur(pad_source(np.asarray(field, np.float32), self.wraps, n), 0.45)
        return self.crop(texture_outlines.redraw(soft, 0.5, self.scale, smallest=2, curved=curved), n)

    def mean(self, rect):
        """Average, dark and light color of a slab."""
        w, h = self.size
        x0, y0, x1, y1 = (int(round(v)) for v in rect)
        ys = np.arange(y0 + 1, max(y1 - 1, y0 + 2)) % h
        xs = np.arange(x0 + 1, max(x1 - 1, x0 + 2)) % w
        c = self.rgba[np.ix_(ys, xs)][..., :3].reshape(-1, 3)
        order = np.argsort(luma(c))
        n = max(len(c) // 8, 1)
        return c.mean(0), c[order[:n]].mean(0), c[order[-n:]].mean(0)


def finish_joints(color, height, rough, edge, joint, bevel, depth, dirt):
    """Slabs with worn edges, and dirt between them. Sizes in pixels."""
    top = smooth(-joint * 0.3, bevel, edge)
    gap = 1 - smooth(-joint * 0.2, joint * 0.8, edge)
    rim = np.exp(-np.maximum(edge, 0) / (bevel * 1.5))
    color = color * (1 - 0.10 * rim)[..., None]
    color = mix(color, color * 0.25 + np.asarray(dirt, np.float32) * 0.5, (gap * 0.85)[..., None])
    return color, height * top + top * depth, mix(mix(rough, rough + 0.25, rim), 0.95, gap)


def slabs(s, rects, seed=0, polish=0.14, vein=0.5, keep=0.35, joint=1.0, bevel=2.5, tilt=0.6, contrast=1.0,
          white_veins=False, dirt=(0.33, 0.30, 0.25)):
    """Polished marble slabs. keep is how much of the original's clouds stays."""
    seed += s.seed
    shape, count = s.shape, len(rects)
    px = s.shape[1] / 1024
    which, edge = boxes(shape, s.scale, rects, seed, 2.0 * px, s.size)
    unit = np.median([min(r[2] - r[0], r[3] - r[1]) for r in rects]) * s.scale
    unit = float(np.clip(unit, 150 * px, 560 * px))
    clouds, bold, fine = (shuffled(f, which, count, seed + 5) for f in marble(shape, seed, unit))
    colors = [s.mean(r) for r in rects]
    mean, dark, light = (per_slab(which, [c[i] for c in colors]) for i in range(3))
    old = s.enlarged(2.0)
    spread = np.maximum(luma(light) - luma(dark), 0.05)
    old_tone = np.clip((luma(old) - luma(mean)) / spread * 2, -1, 1)
    tone = clouds * (1 - keep) + old_tone * keep
    tone = (tone * 0.95 * contrast)[..., None]
    color = np.where(tone > 0, mix(mean, light, tone), mix(mean, dark, -tone))
    vein_color = light * 1.12 if white_veins else dark * np.float32([0.66, 0.63, 0.60])
    color = mix(color, vein_color, np.clip(bold * vein, 0, 0.9)[..., None])
    thin = mix(light, 1, 0.3) if not white_veins else dark * 0.75
    color = mix(color, thin, (fine * vein * 0.55)[..., None])
    color = color * (1 + 0.012 * noise(shape, seed + 50, 6, 1.2, 0.0))[..., None]
    # No two slabs lie quite level: that is what breaks up their reflections.
    rng = np.random.default_rng(seed + 7)
    x, y = grid(shape)
    lean = tilt / 100
    height = x * per_slab(which, rng.normal(0, lean, count)) + y * per_slab(which, rng.normal(0, lean, count))
    height = height - per_slab(which, np.bincount(which.ravel(), height.ravel(), count) /
                               np.maximum(np.bincount(which.ravel(), minlength=count), 1))
    height = height + noise(shape, seed + 51, unit * 0.5, unit / 8, 1.0) * 0.5 * px
    scuffs = smooth(0.4, 2.2, noise(shape, seed + 52, unit * 0.5, 3, 0.45))
    rough = polish + 0.10 * scuffs + 0.05 * bold + 0.02 * clouds
    color, height, rough = finish_joints(color, height, rough, edge, joint * 2 * px, bevel * 2 * px, 4 * px, dirt)
    return Result(color, height, rough)


def blocks(s, rects, seed=0, relief=1.0, joint=2.0, bevel=5.0, rough=0.78, dirt=(0.26, 0.26, 0.26), keep=0.5, cracks=0.0):
    """Hewn stone blocks."""
    seed += s.seed
    shape, count = s.shape, len(rects)
    px = s.shape[1] / 1024
    which, edge = boxes(shape, s.scale, rects, seed, 6.0 * px, s.size)
    unit = float(np.median([r[3] - r[1] for r in rects])) * s.scale
    face, pits = (shuffled(f, which, count, seed + 5) for f in rock(shape, seed, unit))
    clouds = shuffled(marble(shape, seed + 60, unit)[0], which, count, seed + 6)
    colors = [s.mean(r) for r in rects]
    mean, dark, light = (per_slab(which, [c[i] for c in colors]) for i in range(3))
    old = s.enlarged(1.6)
    spread = np.maximum(luma(light) - luma(dark), 0.05)
    old_tone = np.clip((luma(old) - luma(mean)) / spread * 2, -1, 1)
    tone = (np.clip(clouds * (1 - keep) + old_tone * keep + face * 0.2, -1, 1) * 0.95)[..., None]
    color = np.where(tone > 0, mix(mean, light, tone), mix(mean, dark, -tone))
    color = color * (1 - 0.15 * pits)[..., None]
    color = color * (1 + 0.022 * noise(shape, seed + 50, 7, 1.2, 0.2))[..., None]
    color = color * (1 + 0.05 * np.random.default_rng(seed + 8).normal(0, 1, count).astype(np.float32)[which])[..., None]
    out = np.random.default_rng(seed + 9).normal(0, 2.0 * px, count).astype(np.float32)[which]
    height = face * 6.0 * px * relief + out
    roughness = rough - 0.08 * smooth(0.3, 1.2, face) + 0.1 * pits
    if cracks:
        split = cracks * shuffled(np.maximum(veins(shape, seed + 70, unit * 1.3, 1.6 * px, unit * 0.05, 0.3),
                                             0.7 * veins(shape, seed + 80, unit * 0.8, 1.0 * px, unit * 0.04, 1.2)), which, count, seed + 5)
        color = color * (1 - 0.6 * split)[..., None]
        height = height - 7 * px * split
    color, height, roughness = finish_joints(color, height, roughness, edge, joint * 2 * px, bevel * 2 * px, 14 * px, dirt)
    return Result(color, height, roughness)


def rubble(s, rough=0.88, cells=11):
    """Broken masonry: lumps of stone in layers, light and dark where the original is."""
    shape, px = s.shape, s.px
    x, y = grid(shape)
    rng = np.random.default_rng(s.seed)
    old = s.enlarged(1.0)
    base = s.enlarged(6.0)
    spread = np.clip((luma(old) - luma(base)) / np.maximum(luma(base), 0.1), -0.6, 0.6)
    height, tone, gaps = np.zeros(shape, np.float32), np.zeros(shape, np.float32), np.ones(shape, np.float32)
    # Big lumps with smaller ones on them. Each is the cell around a scattered point, flat and wide, cut by straight breaks.
    for layer, (count, high) in enumerate(((cells, 1.0), (cells * 2, 0.5), (cells * 5, 0.2))):
        rows = int(count * 1.6)
        jitter = rng.random((rows, count, 2)) * 0.9
        lean = rng.normal(0, 1, (rows, count, 2))
        level = rng.random((rows, count))
        step = shape[0] / rows, shape[1] / count
        bend = step[0] * 0.10
        wx = x + noise(shape, s.seed + 1 + layer * 9, step[0] * 1.5, step[0] / 5, 1.3) * bend
        wy = y + noise(shape, s.seed + 2 + layer * 9, step[0] * 1.5, step[0] / 5, 1.3) * bend
        cx, cy = np.floor(wx / step[1]).astype(int), np.floor(wy / step[0]).astype(int)
        first, second = np.full(shape, 1e9, np.float32), np.full(shape, 1e9, np.float32)
        face, own = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                at = (cy + oy) % rows, (cx + ox) % count
                dx = (wx - (cx + ox + jitter[at][..., 0]) * step[1]) / step[1]
                dy = (wy - (cy + oy + jitter[at][..., 1]) * step[0]) / step[0]
                d = np.hypot(dx, dy).astype(np.float32)
                closer = d < first
                second = np.where(closer, first, np.minimum(second, d))
                first = np.where(closer, d, first)
                face = np.where(closer, lean[at][..., 0] * dx + lean[at][..., 1] * dy, face)
                own = np.where(closer, level[at], own)
        top = smooth(0.0, (0.5, 0.45, 0.4)[layer], second - first)
        height += (own * 0.9 + face * 0.35 + 0.35) * top * high * step[0] * 0.28
        tone += (own - 0.5 + face * 0.15) * high
        gaps *= mix(1, 1 - 0.38 * high, (1 - top) ** 2)
    grain = noise(shape, s.seed + 50, 14 * px, 1.2, 0.4)
    color = base * (1 + 0.75 * spread + 0.26 * tone + 0.05 * grain)[..., None] * gaps[..., None]
    color = color * (base.mean() / color.mean())
    return Result(color, blur(height, 1.2 * px) + 0.5 * px * grain + spread * 10 * px, mix(0.97, rough, gaps))


def metal_mask(color):
    """Where a picture shows gold or brass: yellow, and not pale."""
    yellow = color[..., 0] - color[..., 2]
    return smooth(0.16, 0.30, yellow / np.maximum(color[..., 0], 0.15) * np.minimum(color[..., 0] * 2, 1))


def carving(s, kind="stone", depth=1.0, seed=0, rough=0.55, flatten=0.4, metal=None, polish=0.0, soft=0.0,
            smallest=2.5, faint=1.0, drawn=None, glass=None):
    """Ornaments: shapes traced from the original, with new material on them. drawn: gives shapes drawn by hand, from
    -1 deep and dark to 1 high and light, and where they replace the traced ones. glass: gives where that is, 0 to 1."""
    seed += s.seed
    shape = s.shape
    px = max(shape) / 1024
    k = s.scale
    inlay = callable(metal)
    color, gold = s.exact(metal if inlay or metal == "mixed" else None, smallest, faint)
    color = blur(color, 0.7)
    n = 16
    wide = pad_source(s.rgba[..., :3], s.wraps, n)
    base = s.crop(enlarge(blur(wide, max(min(s.size) / 9, 5)), k), n)
    l, lb = luma(color), np.maximum(luma(base), 0.03)
    detail = np.clip((l - lb) / np.maximum(lb, 0.15), -0.9, 0.9)
    tint = color / np.maximum(l, 0.04)[..., None]
    if drawn:
        by_hand, where = drawn(s)
        detail = mix(detail, by_hand, where)
    carved = detail
    if kind == "marble":
        # Veins and clouds are color in polished stone, not relief.
        carved = np.sign(detail) * np.maximum(np.abs(detail) - 0.16, 0) * 1.2
    if metal not in (None, "mixed") and not inlay:
        gold = np.full(shape, np.float32(metal))

    # Painted light goes, as light is traced now. Some of the dark in deep places stays, which is dirt.
    keep = 1 - flatten
    if inlay:
        # Dark strokes inside gold letters are part of them.
        keep = mix(keep, 0.8, gold)
    flat = np.where(detail < 0, detail * mix(keep, 0.9, smooth(0.25, 0.8, -detail)), detail * keep)
    out = np.clip(tint, 0, 3) * (lb * (1 + flat))[..., None]

    for mask, paint in s.inlays:
        out = mix(out, np.float32(paint) * (1 + 0.1 * np.clip(detail, -0.5, 0.5))[..., None], mask[..., None])
        carved = carved * (1 - mask)

    # Around what is cut out, bars and leaves are painted round. Their real shape is enough for that.
    if s.cut_out:
        clear = pad_source((s.rgba[..., 3] < 0.5).astype(np.float32), s.wraps, n)
        near = s.crop(enlarge(smooth(0.02, 0.12, blur(clear, 5)), k), n)
        carved = carved * (1 - 0.85 * near)
        soft_paint = np.clip(blur(tint, 3 * k), 0, 3) * (lb * (1 + 0.45 * blur(flat, 0.8 * k)))[..., None]
        out = mix(out, soft_paint, 0.7 * near[..., None])
    pane = glass(s) if glass else 0
    if glass:
        out = mix(out, s.enlarged(0.8), pane[..., None])
        carved = carved * (1 - pane)
    # The steps from one painted shade to the next are no steps in the stone.
    height = blur(np.tanh(carved * 2.2), max(1.2 * px, 0.24 * k)) * 9 * px * depth
    if inlay:
        # The gold is one raised piece, whatever light was painted on it.
        height = height * mix(1, 0.45, gold) + 11 * px * smooth(0.1, 0.9, blur(gold, 1.6 * px))
    if soft > 0:
        height = blur(height, soft * px)
    sharp_edge = np.clip((height - blur(height, 5 * px)) / (4 * px), -1, 1)
    hollow = smooth(0.15, 0.75, -detail)

    dust = noise(shape, seed + 1, 7, 1.2, 0.1)
    face, pits = rock(shape, seed + 2, 220 * px)
    stone = (1 - gold) * (1 - pane)
    if kind == "marble":
        clouds, bold, fine = marble(shape, seed + 3, 420 * px)
        out = out * (1 + stone * (0.07 * clouds - 0.16 * bold + 0.08 * fine))[..., None]
        height = height + stone * face * 0.15 * px
        roughness = rough + 0.08 * clouds + 0.3 * hollow
    elif kind == "wood":
        height = height + noise(shape, seed + 4, 90 * px, 1.5, 0.3, 0.0, 0.06) * 0.8 * px
        out = out * (1 + 0.05 * noise(shape, seed + 4, 90 * px, 1.5, 0.3, 0.0, 0.06))[..., None]
        roughness = rough + 0.1 * hollow
    else:
        out = out * (1 + stone * (0.06 * np.clip(face, -1, 1) + 0.03 * dust - 0.2 * pits))[..., None]
        height = height + stone * (face * 0.9 + dust * 0.10) * px
        roughness = rough + 0.06 * np.clip(-face, -1, 1) + 0.2 * hollow
    # Edges are where hands and time rub the stone light and the metal bright.
    wear = np.maximum(sharp_edge, 0) * (0.6 + 0.4 * np.clip(noise(shape, seed + 5, 120 * px, 4, 0.7), -1, 1))
    out = out * (1 + 0.16 * wear - 0.12 * np.maximum(-sharp_edge, 0))[..., None]

    if np.any(gold > 0.01):
        g = gold[..., None]
        patina = smooth(-0.2, 2.6, noise(shape, seed + 6, 260 * px, 3, 0.8) * 0.6 + hollow * 2.5)
        scratches = noise(shape, seed + 7, 130 * px, 1.1, 0.0, 0.5, 0.03) + noise(shape, seed + 8, 130 * px, 1.1, 0.0, -0.8, 0.03)
        # Gold gets warmer where it is rubbed, iron stays gray.
        warm = smooth(0.03, 0.12, float(np.mean(s.rgba[..., 0] - s.rgba[..., 2])))
        worn = out * mix(np.float32([1.06, 1.06, 1.06]), np.float32([1.12, 1.06, 0.96]), warm)
        old = out * mix(np.float32([0.70, 0.70, 0.70]), np.float32([0.74, 0.70, 0.66]), warm)
        out = mix(out, mix(worn, old, (patina * 0.75)[..., None]), g)
        height = height + gold * (noise(shape, seed + 9, 160 * px, 20 * px, 1.0) * 0.9 + scratches * 0.06) * px
        metal_rough = 0.26 + 0.28 * patina + 0.02 * scratches - 0.06 * wear
        roughness = mix(roughness, metal_rough, gold)
    roughness = mix(roughness, 0.07, pane)
    r = Result(out, height, np.clip(roughness - polish, 0.05, 1), gold * (1 - 0.5 * hollow) * (1 - pane))
    r.drawn = True
    r.by_hand = drawn is not None
    return r


# ---- recipes -------------------------------------------------------------------------------------

def grid_of(n, size):
    step = size / n
    return [(x * step, y * step, (x + 1) * step, (y + 1) * step) for y in range(n) for x in range(n)]


def rows_of(rows, width):
    """rows: (top, bottom, [joints])"""
    rects = []
    for top, bottom, joints in rows:
        for a, b in zip(joints, joints[1:] + [joints[0] + width]):
            rects.append((a, top, b, bottom))
    return rects


def paste(a, b, mask):
    """b over a where mask is 1."""
    for field in ("color", "height", "rough", "metal"):
        x, y = getattr(a, field), getattr(b, field)
        setattr(a, field, mix(x, y, mask[..., None] if x.ndim == 3 else mask))
    return a


def inside(s, rect, soft=1.0):
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale
    d = np.minimum(np.minimum(x - rect[0], rect[2] - x), np.minimum(y - rect[1], rect[3] - y)) * s.scale
    return smooth(-soft, soft, d)


def church_wall(s):
    return blocks(s, relief=0.45, rects=rows_of([(0, 51, [126.5, 252.5]), (51, 101, [62.5, 189]), (101, 153, [3.5, 125.5]),
                              (153, 203, [64.5, 166.5, 226.5]), (203, 256, [89.5, 179, 253.5])], 256))


def old_wall(s):
    return blocks(s, rows_of([(0, 50, [125.5, 254]), (50, 102, [62.5, 189]), (102, 153, [3, 126.5]),
                              (153, 203.5, [64, 168.5, 227]), (203.5, 256, [88.5, 179, 255])], 256),
                  cracks=1.0, relief=0.55, joint=2.5, bevel=6, dirt=(0.20, 0.19, 0.17), keep=0.55)


def broken_wall(s):
    """Blocks, and holes in them where yellowish rubble shows."""
    r = blocks(s, rows_of([(0, 25.5, [62]), (25.5, 51, [31, 94]), (51, 76.5, [0.5, 63.5]), (76.5, 101.5, [31.5, 84]),
                           (101.5, 128, [44, 89.5, 126.5])], 128), relief=0.5, joint=2.5)
    n = 8
    hole = np.maximum(smooth(0.035, 0.08, warmth(s)), smooth(0.42, 0.30, luma(s.rgba)) * (warmth(s) > 0.02))
    hole = s.crop(enlarge(blur(pad_source(hole, s.wraps, n), 1.6), s.scale), n)
    px = s.shape[1] / 1024
    hole = smooth(0.24, 0.36, hole + 0.05 * noise(s.shape, s.seed + 90, 60 * px, 5 * px, 1.0))
    filling = rubble(s, cells=12)
    filling.height = filling.height - 26 * px
    return paste(r, filling, hole)


def framed(x, y):
    """The small floor pattern in one cell of the big floor."""
    b = 6.5
    return [(x + b, y + b, x + 64 - b, y + 64 - b), (x + b, y, x + 64 - b, y + b), (x + b, y + 64 - b, x + 64 - b, y + 64),
            (x, y + b, x + b, y + 64 - b), (x + 64 - b, y + b, x + 64, y + 64 - b), (x, y, x + b, y + b),
            (x + 64 - b, y, x + 64, y + b), (x, y + 64 - b, x + b, y + 64), (x + 64 - b, y + 64 - b, x + 64, y + 64)]


def medal(s):
    """The sign cut into one of the floor slabs: in a ring, three discs and three triangles that point at its middle."""
    k = s.scale
    x, y = grid(s.shape)
    x, y = (x + 0.5) / k, (y + 0.5) / k

    def disc(cx, cy, r):
        return smooth(-0.6, 0.6, (r - np.hypot(x - cx, y - cy)) * k)

    cut = disc(224.9, 94.4, 21.4) - disc(224.9, 94.4, 18.8)
    for cx, cy in ((224.9, 83.6), (215.5, 99.9), (234.3, 99.9)):
        cut = np.maximum(cut, disc(cx, cy, 4.6))
    for i in range(3):
        a = np.pi / 2 + i * np.pi * 2 / 3 + np.float64([0, -0.32, 0.32])
        r = np.float64([3.4, 16.2, 16.2])
        cut = np.maximum(cut, texture_outlines.fill([np.stack([224.9 + np.cos(a) * r, 94.4 + np.sin(a) * r], 1) * k], s.shape))
    return cut


def main_floor(s):
    rects = []
    for cy in range(4):
        for cx in range(4):
            if (cx, cy) in ((2, 0), (0, 3), (3, 1)):
                rects += framed(cx * 64, cy * 64)
            else:
                rects.append((cx * 64, cy * 64, cx * 64 + 64, cy * 64 + 64))
    r = slabs(s, rects, polish=0.10, vein=0.6, keep=0.45)
    # Small light squares stand on their corners where four slabs meet.
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale
    d = np.abs((x + 32) % 64 - 32) + np.abs((y + 32) % 64 - 32)
    plain = np.ones(s.shape, np.float32)
    for cx, cy in ((2, 0), (0, 3), (3, 1)):
        plain *= 1 - inside(s, (cx * 64, cy * 64, cx * 64 + 64, cy * 64 + 64), 0.5)
    edge = (10.5 - d) * s.scale * 0.7
    top = smooth(0, 4, edge)
    clouds, bold, _ = marble(s.shape, s.seed + 77, 200)
    color = np.float32([0.90, 0.87, 0.79]) * (1 + 0.05 * clouds - 0.15 * bold)[..., None]
    color = mix(np.float32([0.42, 0.39, 0.33]) * np.ones_like(color), color, smooth(-1.5, 1.5, edge)[..., None])
    inlay = Result(color, top * 4, mix(0.6, 0.12, top))
    r = paste(r, inlay, smooth(-3, -2, edge) * plain)
    cut = medal(s)
    px = s.px
    # Dirt gathers along its edges.
    edges = np.clip(blur(cut, 2.5 * px) * (1 - blur(cut, 2.5 * px)) * 4, 0, 1) * cut
    r.color = r.color * (1 - 0.24 * cut - 0.22 * edges)[..., None]
    r.height = r.height - 7 * px * blur(cut, px)
    r.rough = mix(r.rough, 0.55, cut)
    r.emblem = (198, 70, 250, 122)
    return r


def floor_pattern(s):
    a, b, c, d = 12, 24.5, 103.5, 116
    rects = [(a - 128 + 128, 0, d, a), (a, d, d, 128), (0, a, a, d), (d, a, 128, d),
             (0, 0, a, a), (d, 0, 128, a), (0, d, a, 128), (d, d, 128, 128),
             (a, a, b, b), (c, a, d, b), (a, c, b, d), (c, c, d, d),
             (b, a, 56, b), (56, a, c, b), (b, c, 72, d), (72, c, c, d),
             (a, b, b, 55.5), (a, 55.5, b, c), (c, b, d, 71.5), (c, 71.5, d, c),
             (b, b, 64, 64), (64, b, c, 64), (b, 64, 64, c), (64, 64, c, c)]
    r = slabs(s, rects, polish=0.10, vein=0.6, keep=0.3, joint=0.9)
    # A faint sign lies under the scratches: a circle for certain. What is in it can't be read, so its shades stay as they are.
    k, px = s.scale, s.shape[1] / 1024
    x, y = grid(s.shape)
    far = np.hypot((x + 0.5) / k - 64.5, (y + 0.5) / k - 64)
    old, base = luma(s.enlarged(1.0)), luma(s.enlarged(6.0))
    shade = np.clip((old - base) / base, -0.25, 0.25) * inside(s, (b, b, c, c), 2)
    line = np.exp(-((far - 28.2) / 0.55) ** 2)
    r.color = r.color * (1 + 0.9 * shade - 0.30 * line)[..., None]
    r.height = r.height - 3 * px * line
    r.rough = r.rough + 0.3 * line
    return r


def steps(s):
    rects = rows_of([(8.5, 63, [27, 102.5]), (72, 127, [64.5])], 128)
    r = slabs(s, rects, polish=0.22, vein=0.5, keep=0.4, joint=0.8)
    band = np.maximum(inside(s, (-1, 0, 129, 9.5), 2), inside(s, (-1, 63, 129, 73), 2))
    x, y = grid(s.shape)
    y = ((y + 0.5) / s.scale) % 64
    mold = carving(s, "marble", depth=0.2, rough=0.3, flatten=0.8)
    # A rounded ledge.
    mold.height = mold.height + 12 * np.sqrt(np.clip(1 - ((y - 4) / 5.5) ** 2, 0, 1)) * (s.px)
    return paste(r, mold, band)


def even(s, line, where):
    """Straight moldings: one color all along each line. The steps in them are only from the compression."""
    lines = np.where(where, np.floor(line).astype(int), -1)
    for i in np.unique(lines[where]):
        s.rgba[lines == i] = s.rgba[lines == i].mean(0)


def warmth(s):
    c = s.rgba
    return c[..., 0] - c[..., 2]


def crest(s):
    """Half of the Hyrule crest, by hand: feathers and Triforce with straight edges. Its feet and the frame below come
    from the original."""
    wing = [(60.2, 28.3), (103.4, 43.8), (105.4, 37.4), (107.9, 35.6), (106.6, 40.2), (105.4, 46.5), (105.5, 52.9),
            (107.5, 57.8), (111.6, 61.9), (118, 64.3), (119.8, 66), (120, 68.6), (118.6, 71), (116, 72), (112.8, 72),
            (110, 87.4), (101.8, 86.8), (107.8, 70.4), (107.2, 68), (105.4, 67.6), (91.6, 83.4), (83.2, 76.2),
            (102.6, 61.2), (102.4, 59.2), (100.8, 58.6), (73.8, 67.4), (67.9, 56.4), (100.8, 52.5), (100.8, 47),
            (64.4, 42.2)]
    triforce = [[(117.8, 39), (127.3, 53.4), (108.3, 53.4)], [(119, 37.3), (130, 20.5), (130, 37.3)]]
    body = [(130, 60), (127, 63), (120.6, 76.5), (124.4, 84), (125, 92), (126.6, 99.5), (130, 102)]
    drawn = np.zeros(s.shape, np.float32)
    for shape in [wing, body] + triforce:
        drawn = np.maximum(drawn, texture_outlines.fill([np.array(shape, np.float64) * s.scale], s.shape))
    rest = warmth(s) > 0.08
    y, x = np.mgrid[0:s.size[1], 0:s.size[0]]
    even(s, y, ((y >= 104) & (y < 110)) | (y >= 119))
    rest = np.where(y >= 104, (y < 110) | (y >= 119), rest)
    rest = rest * ((y >= 104) | ((y > 86) & (x > 100) & (x < 122) & ~((y < 89) & (x < 112))))
    return np.maximum(np.maximum(drawn, vine(s, 109, 128)), s.shape_of(rest))


def turned(s, middle, rings, skip, joints=()):
    """Stone moldings that run in circles: one profile all around, measured from the original. skip: pixels of it that
    show something else. joints: angles of the cuts between its stones, in degrees, in the outermost ring."""
    n = 16
    l = luma(pad_source(s.rgba[..., :3], s.wraps, n))
    base = np.maximum(blur(l, max(min(s.size) / 9, 5)), 0.03)
    detail = ((l - base) / np.maximum(base, 0.15))[n:-n, n:-n]
    y, x = np.mgrid[0:s.size[1], 0:s.size[0]] + 0.5
    r = np.hypot(x - middle[0], y - middle[1])
    fx, fy = grid(s.shape)
    fx, fy = (fx + 0.5) / s.scale - middle[0], (fy + 0.5) / s.scale - middle[1]
    fr = np.hypot(fx, fy)
    field, where = np.zeros(s.shape, np.float32), np.zeros(s.shape, np.float32)
    for inner, outer in rings:
        at = np.arange(inner - 1, outer + 1.1, 0.5)
        profile = [np.median(detail[(np.abs(r - a) < 0.6) & ~skip]) for a in at]
        ring = smooth(inner - 0.5, inner + 1, fr) * smooth(outer + 0.5, outer - 1, fr)
        field = mix(field, np.interp(fr, at, profile).astype(np.float32), ring)
        where = np.maximum(where, ring)
    inner, outer = rings[-1]
    for angle in joints:
        a = np.radians(angle)
        off = fx * np.sin(a) - fy * np.cos(a)
        ahead = fx * np.cos(a) + fy * np.sin(a) > 0
        field = field - 0.22 * np.exp(-(off / 0.5) ** 2) * ahead * where * smooth(0.35, 0.5, (fr - inner) / (outer - inner))
    near = pad_source(skip.astype(np.float32), s.wraps, 4)
    return field, where * (1 - smooth(0.15, 0.6, s.crop(enlarge(blur(near, 1.2), s.scale), 4)))


def crest_ground(s):
    y, x = np.mgrid[0:s.size[1], 0:s.size[0]]
    skip = spread_out((warmth(s) > 0.08).astype(np.float32)) > 0
    return turned(s, (128, 107.7), [(66, 81), (89, 107)], skip | (y > 102),
                  [260, 253, 240.5, 233, 214, 207.5, 200, 191])


def lunette(s):
    """The round arches on a capital."""
    y = np.mgrid[0:s.size[1], 0:s.size[0]][0]
    return turned(s, (32, 101.5), [(9, 22.5), (28.5, 33)], (y > 100) | (y < 60))


def bumps(s, shapes, soft=0.5):
    """Hand-drawn relief from full-size masks and their heights, later ones on top."""
    field = np.zeros(s.shape, np.float32)
    for mask, high in shapes:
        field = mix(field, high, np.clip(mask, 0, 1))
    return blur(field, soft * s.scale * 0.5)


def rose(s):
    """The round window on the pillars: twelve petals in a ring."""
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale - 22.5
    r, k = np.hypot(x, y), s.scale

    def up_to(a):
        return smooth(-0.35, 0.35, a - r)

    shapes = [(up_to(17.6), -0.4), (up_to(16.1), 0.25), (up_to(13.4), -0.5), (up_to(12.2), -0.3)]
    for i in range(12):
        a = np.radians(i * 30)
        u, v = x * np.cos(a) + y * np.sin(a) - 8.2, -x * np.sin(a) + y * np.cos(a)
        # Pointed towards the middle.
        wide = 2.0 * np.clip(1 + u * 0.13, 0.2, 1.4)
        shapes.append((smooth(-0.3, 0.3, (1 - np.hypot(u / 3.7, v / wide)) * 2), 0.28))
    shapes += [(up_to(3.9), -0.4), (up_to(2.9), 0.25)]
    return bumps(s, shapes), smooth(17.6, 16.9, r)


def pierced(s):
    """Wall with round hollows and crosses of four leaves."""
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale
    deep = np.zeros(s.shape, np.float32)
    # Distance to the nearest of each, which repeat every 32 pixels.
    cx, cy = (x - 31.3 + 16) % 32 - 16, (y - 32 + 16) % 32 - 16
    deep = smooth(-0.4, 0.4, 10.1 - np.hypot(cx, cy))
    px, py = (x - 15.3 + 16) % 32 - 16, (y - 15.8 + 16) % 32 - 16
    deep = np.maximum(deep, smooth(-0.4, 0.4, 4.3 - np.hypot(px, py)))
    for ux, uy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        along_it, across = px * ux + py * uy - 6.3, px * uy - py * ux
        # Leaves with a blunt tip.
        deep = np.maximum(deep, smooth(-0.1, 0.1, 1 - np.hypot(along_it / 5.6, across / 3.8)))
    # Darkest where floor and sides meet.
    corner = np.clip(blur(deep, 0.9 * s.scale) * (1 - blur(deep, 0.9 * s.scale)) * 4, 0, 1) * deep
    return 0.06 - 0.28 * blur(deep, 0.25 * s.scale) - 0.16 * corner, np.ones(s.shape, np.float32)


def ball(s):
    """The glass ball in the gate."""
    c = s.enlarged(0.5)
    x, y = grid(s.shape)
    # Its highlight is white.
    shine = smooth(0.55, 0.65, luma(c)) * (x < 0.42 * s.shape[1]) * (y > 0.6 * s.shape[0]) * (y < 0.8 * s.shape[0])
    return np.maximum(smooth(0.10, 0.20, c[..., 2] - c[..., 0]), shine)


# The vine on the gilded borders, in pixels of the original: points a brush goes through, and its width from start to end.
# It repeats every 64 pixels. The original is ten pixels high, so this is what its steps stand for.
VINE = [
    ([(5.6, 9.8), (5.1, 8.5), (3, 8.2), (1.1, 6.6), (1, 4.2), (2.6, 2.5), (5, 2.2), (7.3, 3.5), (8.5, 5.6), (9.6, 7.6), (11.6, 8.3),
      (14, 7.8), (16.6, 7.6)], (0.5, 1.3, 1.5, 1.6, 1.5, 1.2, 0.9)),
    ([(3.5, 0.6), (4, 2.3)], (0.6, 1.5)),
    ([(16.8, 7.7), (15.3, 6.3), (14.4, 4.5), (13, 3.3), (11.6, 4), (11.3, 5.6), (12.5, 6.4)], (1.0, 1.7, 1.4, 0.9, 0.5)),
    ([(20.6, 10.4), (19.5, 8.9), (18.1, 7.7), (19.7, 6.1), (21.8, 4.5), (24.3, 3.3), (26.6, 3.3), (28.8, 4.8), (31.2, 6.4),
      (33.3, 8), (35.3, 9.2)], (0.4, 0.9, 1.5, 1.7, 1.5, 1.2, 0.8)),
    ([(25, 1.6), (25.6, 3.2)], (0.6, 1.4)),
    ([(29.6, 5.6), (28, 7), (25.4, 7.4), (23.4, 8.7)], (1.1, 1.1, 0.5)),
    ([(34.3, 1.6), (35.2, 3.6), (35.5, 6.2), (35.3, 8.8), (37, 10.3), (39.6, 10.2)], (0.6, 1.2, 1.4, 1.1, 0.5)),
    ([(35.5, 4.6), (37.8, 5), (40.2, 5), (42.2, 4), (44.8, 2.9)], (1.0, 1.3, 1.9, 2.1, 0.5)),
    ([(41.4, 5), (42.2, 7.2), (43.5, 9.3), (45.6, 9.3), (46.8, 7.6), (47.3, 5.5), (48.8, 3.8), (51.2, 3.3), (53.2, 4.5), (54.6, 6.6),
      (56.2, 8.3), (58.3, 8.4), (60.5, 7.5), (63, 7.4), (65.2, 7.2)], (1.2, 1.2, 1.3, 1.5, 1.6, 1.3, 1.1, 1.3)),
    ([(47.2, 6), (48.8, 7.4), (51.2, 7.4), (53.2, 6.2)], (0.8, 1.1, 0.5)),
    ([(58.3, 3.7), (60, 2.9), (61.8, 2.6), (63.2, 3.3), (65.2, 4)], (0.5, 1.4, 1.6, 1.3)),
    ([(61.5, 0.9), (61.8, 2.6)], (0.5, 1.3)),
]


def vine(s, top, width):
    """The ornament of the gilded borders drawn anew, with the old one taken out of the ground below it."""
    drawn = np.zeros(s.shape, np.float32)
    for left in range(-64, width, 64):
        for points, widths in VINE:
            line = (np.float64(points) + [left, top]) * s.scale
            drawn = np.maximum(drawn, texture_outlines.stroke(line, np.float64(widths) * s.scale, s.shape))
    drawn[:, width * s.scale:] = 0
    y, x = np.mgrid[0:s.size[1], 0:s.size[0]]
    band = (y > top) & (y <= top + 10) & (x < width)
    light = luma(s.rgba)
    ground = s.rgba.copy()
    fill_in(ground, ~(band & (light > np.percentile(light[band], 45))))
    s.rgba[band] = ground[band]
    s.inlays.append((drawn, (0.60, 0.48, 0.22)))
    return drawn


def scroll(s):
    """The gilded border: an ornament between gold moldings."""
    y, x = np.mgrid[0:s.size[1], 0:s.size[0]]
    molding = (y < 6) | ((y >= 16) & (y < 24))
    even(s, y, molding)
    return np.maximum(vine(s, 5, s.size[0]), s.shape_of(molding))


def elevator(s):
    """Stone with a piece of the gilded border in its corner."""
    y, x = np.mgrid[0:s.size[1], 0:s.size[0]]
    corner = (x < 64) & (y < 24)
    molding = corner & ((y < 6) | (y >= 16))
    even(s, y, molding)
    return np.maximum(vine(s, 5, 64), s.shape_of(np.where(corner, molding, metal_mask(s.rgba))))


def plaque(s):
    """The alphabet in gold on marble, A to V starting with M, and A to Q over and over on the frame around it. Both are
    too small in the original to trace, so they are read and written anew where they stood."""
    y, x = np.mgrid[0:s.size[1], 0:s.size[0]] + 0.5
    w, h = s.size
    k = s.scale
    edge = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y))
    # Light falls on the frame from one side, so each side has its own colors.
    side = np.argmin(np.stack([x, w - x, y, h - y]), 0)
    even(s, edge + side * 1000, (edge < 5) | ((edge > 15) & (edge < 20)))
    # The bricks around the marble: their joints go straight through.
    even(s, np.where(side < 2, y, x) + side * 1000, (edge > 20.9) & (edge < 27))
    band = (edge > 5) & (edge < 15)
    warm = spread_out((warmth(s) > 0.03).astype(np.float32)) > 0
    written = (x > 55) & (x < 202) & (y > 38) & (y < 92)
    fill_in(s.rgba, written & warm)
    ground = s.rgba.copy()
    fill_in(ground, ~(band & (luma(ground) > 0.82) & (warmth(s) < 0.06)))
    s.rgba[band] = ground[band]

    gold = np.zeros(s.shape, np.float32)
    rows = (("MNOPQABCDEF", 59.6, (63.5, 79, 95, 108.5, 120.5, 134, 147.5, 160, 171.5, 183.5, 196.5)),
            ("GHIJKLRSTUV", 83.6, (65, 79, 90, 100, 112.5, 123.5, 137.5, 152, 163.5, 175, 188)))
    for text, line, centers in rows:
        for letter, center in zip(text, centers):
            left = center - hylian_letters.width(letter) * 0.097 / 2
            gold = np.maximum(gold, hylian_letters.draw(letter, s.shape, lambda p: np.stack(
                [p[:, 0] * 0.097 + left, line + (p[:, 1] - hylian_letters.LINE) * 0.12], 1) * k))

    # One round of the text is 139 pixels long. Where each letter starts, and how far along each side begins.
    starts = (-1, 8, 17.3, 23.6, 32, 40, 47, 57, 66, 71, 78.5, 86.5, 94, 104.5, 114, 123, 131)
    # For each side how far the round has come, the first and last pixel for letters, and the way back to the picture.
    sides = ((0, 0, w - 10, lambda a, b: (a + 5, b + 5)), (25, 0, w - 10, lambda a, b: (a + 5, b + h - 15)),
             (7, 11, h - 21, lambda a, b: (w - 5 - b, a + 5)), (-3, 11, h - 21, lambda a, b: (b + 5, h - 5 - a)))
    frame = np.zeros(s.shape, np.float32)
    for phase, first, last, place in sides:
        for n in range(-1, 3):
            for letter, start in zip("ABCDEFGHIJKLMNOPQ", starts):
                left = start + n * 139 - phase
                # Nothing hangs down far enough to touch the molding.
                hang = 0.25 if letter == "J" else 1
                right = left + hylian_letters.width(letter) * 0.0645
                if left < first - 1 or right > last + 1:
                    continue
                frame = np.maximum(frame, hylian_letters.draw(letter, s.shape, lambda p: np.stack(place(
                    p[:, 0] * 0.0645 + left,
                    9.3 + (p[:, 1] - hylian_letters.LINE) * np.where(p[:, 1] > hylian_letters.LINE, hang, 1) * 0.064), 1) * k))
    s.inlays = [(gold, (0.80, 0.65, 0.33)), (frame, (0.50, 0.37, 0.13))]
    rims = s.shape_of((edge < 5) | ((edge > 15) & (edge < 20)))
    return np.maximum(np.maximum(gold, frame), rims)


# ---- creatures and moving things -------------------------------------------------------------------

def area(s, outlines, soft=1.5):
    """Mask of the insides of outlines, given in pixels of the original. soft: width of the border, in the same."""
    n = 8
    x, y = grid((s.size[1], s.size[0]))
    found = np.zeros(x.shape, bool)
    for points in outlines:
        within = np.zeros(x.shape, bool)
        for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1]):
            if ay != by:
                within ^= ((ay > y + 0.5) != (by > y + 0.5)) & (x + 0.5 < (bx - ax) * (y + 0.5 - ay) / (by - ay) + ax)
        found |= within
    return np.clip(s.crop(enlarge(blur(pad_source(found.astype(np.float32), s.wraps, n), soft / 2.5), s.scale), n), 0, 1)


def fur(s, rough=0.5):
    """Hair: the strands of the original without their steps, and finer ones that run the same way."""
    k, px, n = s.scale, s.px, 16
    source = pad_source(s.rgba[..., :3], s.wraps, n)
    tx, ty, _, _ = flow(source, 0.6, 2.0)
    color = s.crop(enlarge(along(source, tx, ty, 4, 0.7), k), n)
    # Directions have no sign, so they are averaged at twice the angle.
    level, slope = (s.crop(enlarge(blur(a, 0.8), k), n) for a in (tx * tx - ty * ty, 2 * tx * ty))
    angle = 0.5 * np.arctan2(slope, level)
    fx, fy = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    both = [noise(s.shape, s.seed + 1, 7, 1.3, 0.0), noise(s.shape, s.seed + 2, 16, 3.5, 0.0)]
    combed = along(np.concatenate([color] + [b[..., None] for b in both], -1), fx, fy, 22, 1.6)
    # The original's strands get half the way, or they would lose their ends.
    color = mix(color, combed[..., :3], 0.6)
    fine, tufts = (np.clip(b / b.std(), -2.5, 2.5) for b in (combed[..., 3], combed[..., 4]))
    l = luma(color)
    relief = np.clip((l - blur(l, 3 * k)) / np.maximum(blur(l, 3 * k), 0.06), -1, 1.5)
    color = color * np.clip(1 + 0.26 * fine + 0.16 * tufts, 0.2, 2)[..., None]
    return Result(color, (fine * 0.7 + tufts * 1.1 + relief * 4) * px, rough - 0.05 * fine)


def flesh(s, rough=0.4):
    """Skin and soft parts: round, with pores."""
    px = s.px
    color = s.enlarged(0.9)
    l, far = luma(color), luma(s.enlarged(5))
    pores = noise(s.shape, s.seed + 7, 9, 2, 0.2)
    bulge = np.tanh((l - far) / np.maximum(far, 0.08))
    return Result(color * (1 + 0.05 * pores - 0.10 * bulge)[..., None], (blur(bulge, 2 * px) * 10 + pores * 0.35) * px,
                  rough + 0.08 * pores)


ARMOGOHMA_FUR = [
    # around the shell
    [(8, 31), (36, 18), (60, 8), (85, 10), (105, 14), (118, 28), (128, 42), (141, 62), (143, 85), (142, 130), (135, 150),
     (118, 168), (95, 195), (60, 230), (35, 252), (20, 262), (18, 278), (0, 280), (0, 232), (16, 232), (22, 212), (40, 216),
     (60, 205), (75, 185), (88, 160), (94, 145), (95, 130), (98, 118), (95, 100), (92, 80), (82, 62), (78, 52), (65, 45),
     (58, 35), (50, 28), (38, 22)],
    # around its belly
    [(220, 11), (191, 32), (171, 51), (159, 83), (152, 113), (147, 129), (152, 195), (163, 205), (183, 220), (191, 240),
     (192, 257), (196, 253), (186, 224), (175, 200), (163, 180), (162, 147), (166, 120), (170, 85), (178, 60), (199, 40), (220, 24)],
    # the abdomen
    [(108, 204), (148, 204), (170, 222), (188, 240), (197, 256), (206, 280), (213, 310), (214, 322), (207, 345), (195, 375),
     (180, 392), (163, 402), (140, 410), (115, 415), (93, 404), (67, 397), (50, 385), (38, 372), (27, 350), (20, 320), (24, 300),
     (33, 275), (45, 256), (60, 238), (80, 222)],
    # the legs
    [(13, 401), (40, 401), (60, 417), (48, 433), (13, 433)],
    [(28, 440), (40, 439), (70, 453), (72, 460), (62, 470), (58, 478), (38, 478), (35, 462)],
    [(111, 452), (130, 447), (183, 444), (182, 480), (130, 479), (113, 476)],
    [(195, 384), (212, 384), (228, 395), (231, 405), (220, 428), (205, 436), (192, 434), (190, 415), (200, 400)],
]


def armogohma(s):
    """Carved shell, soft belly, fur, and small eyes, all in one picture."""
    r = carving(s, "stone", depth=1.1, rough=0.5, smallest=8, flatten=0.3)
    source = s.enlarged(1.2)
    red = smooth(0.10, 0.22, source[..., 0] - 1.6 * source[..., 1])
    belly = area(s, [[(199, 40), (256, 36), (256, 216), (218, 214), (206, 190), (204, 150), (212, 90), (216, 62)]], 2)
    r = paste(r, flesh(s), np.maximum(red, belly))
    hair = area(s, ARMOGOHMA_FUR, 4) + 0.12 * noise(s.shape, s.seed + 20, 24, 3, 0.3)
    r = paste(r, fur(s), smooth(0.35, 0.65, hair))
    x, y = grid(s.shape)
    ball = smooth(13.5, 12.5, np.hypot((x + 0.5) / s.scale - 160.5, (y + 0.5) / s.scale - 425.5))
    return paste(r, Result(s.enlarged(0.9), 0, 0.06), ball)


def iris(s, rough=0.06):
    """A large eye from its middle outwards: the original's rings and rays, with fine fibers between them."""
    w, h = s.size
    l = blur(luma(s.rgba), 1)
    y, x = np.mgrid[0:h, 0:w]
    # The pupil is the black in the middle.
    pupil = (l < 0.02) & (np.hypot(x - w / 2, y - h / 2) < w * 0.12)
    cy, cx = (y[pupil].mean(), x[pupil].mean()) if pupil.any() else (h / 2 - 0.5, w / 2 - 0.5)
    turns, steps, reach = 512, 192, w * 0.5
    a = np.arange(turns) * 2 * np.pi / turns
    far = (np.arange(steps) + 0.5) / steps * reach
    ring = sample(np.pad(s.rgba[..., :3], ((16, 16), (16, 16), (0, 0)), "edge"),
                  16 + cx + np.outer(far, np.cos(a)), 16 + cy + np.outer(far, np.sin(a)))
    # Rings get sharp as averages all the way around, rays by taking the steps out of what is left.
    rings = ring.mean(1, keepdims=True)
    rays = blur(np.pad(ring - rings, ((32, 32), (32, 32), (0, 0)), "wrap"), 2.2)[32:-32, 32:-32]
    table = np.pad(rings + rays, ((0, 64), (0, 0), (0, 0)), "edge")
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale - 0.5 - cx, (y + 0.5) / s.scale - 0.5 - cy
    r, angle = np.hypot(x, y) / reach, np.arctan2(y, x) % (2 * np.pi)
    color = sample(table, angle / (2 * np.pi) * turns, np.clip(r * steps - 0.5, 0, steps + 62))
    # Fibers run outwards and bend a little.
    threads = along(noise((512, 2048), s.seed + 3, 24, 1.3, 0.0), np.zeros((512, 2048), np.float32),
                    np.ones((512, 2048), np.float32), 40, 1.5)
    fine = sample(np.clip(threads / threads.std(), -2, 2), (angle + 0.008 * np.sin(r * 9 + angle * 7)) / (2 * np.pi) * 2048,
                  np.clip(r, 0, 1.3) * 380)
    band = smooth(0.17, 0.25, r)
    color = color * (1 + 0.16 * fine * band)[..., None]
    color = mix(color, s.enlarged(1.2), smooth(0.90, 1.0, r)[..., None])
    return Result(color, fine * band * 0.8 * s.px, rough)


def blue_pot(s):
    """A glazed pot with a row of yellow chevrons."""
    rows = s.rgba[35:52, :, :3]
    blue = rows[:, :, 2] - rows[:, :, 0]
    plain = np.stack([row[np.argsort(-b)[:8]].mean(0) for row, b in zip(rows, blue)])
    rows[:] = plain[:, None]
    r = carving(s, "marble", depth=0.3, rough=0.3, smallest=6)
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale - 43.3
    across = (x - 2.2 - np.abs(y) * 0.72) % 8
    paint = smooth(-0.15, 0.15, 1.9 - np.abs(across - 1.9)) * smooth(7.0, 6.7, np.abs(y))
    worn = smooth(-1.9, -1.2, noise(s.shape, s.seed + 5, 120, 3, 0.8))
    grain = 1 + 0.06 * noise(s.shape, s.seed + 6, 60, 2, 0.5)
    return paste(r, Result(np.float32([0.47, 0.45, 0.30]) * grain[..., None], r.height + 1, 0.4), paint * worn * 0.9)


def glowing_lines(s):
    """Masks in white that light up over other textures: only their outlines matter."""
    shape = blur(s.shape_of(luma(s.rgba)), 0.8)
    return Result(np.repeat(shape[..., None], 3, -1), 0, 0.6)


def hair(s, rough=0.42, dark_gaps=True):
    """Hair as it was painted: soft locks with their light and shade. The steps of the pixels are combed out along the
    locks, and on top are only very fine, faint hairs. Lines that are carved in look like the grain of wood."""
    k, px, n = s.scale, s.px, 16
    # The gaps between the locks are black and would darken their tips, so the color goes on a little past them.
    filled = s.rgba.copy()
    gap = luma(filled) < 0.10 if dark_gaps else np.zeros(filled.shape[:2], bool)
    if gap.any():
        fill_in(filled, gap)
    source = pad_source(filled[..., :3], s.wraps, n)
    solid = np.float32(~pad_source(gap[..., None], s.wraps, n)[..., 0].astype(bool))
    # Only the thinnest lines are strands; wide light and dark bands run across them. Where there are none, the strands
    # go on the way they do around there, or noise turns into whorls.
    l = luma(source)
    thin = blur(l, 0.5) - blur(l, 1.4)
    gy, gx = np.gradient(thin)
    inner = smooth(0.75, 1.0, blur(solid, 0.8))
    level = slope = 0.0
    for wide, part in ((3.5, 1.0), (9.0, 0.35), (22.0, 0.06)):
        jxx, jyy, jxy = (blur(a * inner, wide) for a in (gx * gx, gy * gy, gx * gy))
        level, slope = level - part * (jxx - jyy), slope - part * 2 * jxy
    length = np.hypot(level, slope) + 1e-12
    level, slope = (s.crop(enlarge(blur(a / length, 2.0), k), n) for a in (level, slope))
    angle = 0.5 * np.arctan2(slope, level)
    fx, fy = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    # The painted strands lose their pixels and some of their contrast, the locks keep all of theirs.
    locks = s.crop(enlarge(blur(source, 1.5), k), n)
    strands = s.crop(enlarge(blur(source, 0.75), k), n)
    both = [noise(s.shape, s.seed + 1, 5, 1.2, 0.0), noise(s.shape, s.seed + 2, 40, 7, 0.0)]
    combed = along(np.concatenate([strands] + [b[..., None] for b in both], -1), fx, fy, 20, 1.7)
    fine, tufts = (np.clip(b / b.std(), -2, 2) for b in (combed[..., 3], combed[..., 4]))
    color = locks + 1.25 * (combed[..., :3] - blur(combed[..., :3], 1.5 * k))
    color = np.maximum(color, 0.35 * locks) * (1 + 0.05 * fine + 0.045 * tufts)[..., None]
    near = s.crop(enlarge(blur(solid, 1.2), k), n)
    color = color * smooth(0.03, 0.15, near)[..., None]
    return Result(color, (fine * 0.12 + tufts * 0.25) * px, rough - 0.03 * fine)


def worn(s, smallest=5, faint=1.2, lines=0.5):
    """What people wear: exact lines where the original has seams and borders, soft shades where it has folds, and thin
    lines such as stitches and laces smoothed along their own direction."""
    n, k = 16, s.scale
    source = pad_source(s.rgba[..., :3], s.wraps, n)
    tx, ty, _, _ = flow(source, 0.6, 1.3)
    thin = mix(source, along(source, tx, ty, 3, 0.7), 0.7)
    thin = s.crop(enlarge(thin, k), n)
    thin = np.clip(thin + 0.9 * (thin - blur(thin, 0.9 * k)), 0, 1.2)
    exact = blur(s.exact(None, smallest, faint)[0], 0.8)
    l = luma(s.enlarged(0.6))
    edge = np.hypot(np.gradient(l, axis=0), np.gradient(l, axis=1)) * k / np.maximum(blur(l, 2 * k), 0.05)
    color = mix(thin, exact, lines * smooth(0.14, 0.34, blur(edge, 0.6 * k))[..., None])
    # Blotches of color are leftovers of the compression. Real changes of color are stronger.
    l, far = luma(color)[..., None], s.enlarged(2.2)
    tint, calm_tint = color / np.maximum(l, 0.03), far / np.maximum(luma(far)[..., None], 0.03)
    apart = np.abs(tint - calm_tint).max(-1, keepdims=True) * smooth(0.02, 0.12, l)
    return mix(calm_tint, tint, smooth(0.14, 0.32, apart)) * l


def folds(s, color, depth):
    """Relief out of the painted light, and the color with half of that light taken out."""
    px = s.px
    l = luma(color)
    far = np.maximum(blur(l, max(s.shape) / 16), 0.03)
    detail = np.clip((l - far) / np.maximum(far, 0.07), -0.9, 1.4)
    height = (blur(np.tanh(detail * 1.5), 5 * px) * 14 + blur(np.tanh(detail * 2), 1.2 * px) * 6) * px * depth
    return height, color * ((far * (1 + 0.85 * detail)) / np.maximum(l, 0.03))[..., None], detail


def cloth(s, depth=1.0, thread=5.0, rough=0.88):
    """Woven cloth: threads over and under each other, a little uneven."""
    color = worn(s)
    height, color, detail = folds(s, color, 0.55 * depth)
    px = s.px
    x, y = grid(s.shape)
    bend = [noise(s.shape, s.seed + i, 90 * px, 12 * px, 1.0) * 1.1 * px for i in (1, 2)]
    a, b = (x + bend[0]) * np.pi / (thread * px), (y + bend[1]) * np.pi / (thread * px)
    over = np.cos(a) * np.cos(b)
    threads = np.where(over > 0, np.abs(np.sin(a)), np.abs(np.sin(b)))
    slubs = noise(s.shape, s.seed + 3, 60 * px, 2, 0.4, 0.0, 0.08) + noise(s.shape, s.seed + 4, 60 * px, 2, 0.4, np.pi / 2, 0.08)
    fuzz = noise(s.shape, s.seed + 5, 70 * px, 8 * px, 0.8)
    color = color * (1 + 0.10 * (threads - 0.6) + 0.035 * slubs + 0.04 * fuzz)[..., None]
    return Result(color, height + (threads * 1.1 + slubs * 0.25) * px, rough + 0.05 * fuzz - 0.04 * np.clip(detail, 0, 1))


def leather(s, depth=1.0, rough=0.52):
    """Leather: fine wrinkles, pores, rubbed light at its edges."""
    color = worn(s, 4, 1.0)
    height, color, _ = folds(s, color, depth)
    px = s.px
    wrinkles = np.minimum(np.abs(noise(s.shape, s.seed + 1, 26 * px, 5 * px, 0.6)),
                          np.abs(noise(s.shape, s.seed + 2, 18 * px, 4 * px, 0.6)))
    grain = smooth(0.0, 0.5, wrinkles)
    stains = noise(s.shape, s.seed + 3, 260 * px, 14 * px, 1.0)
    edge = np.clip((height - blur(height, 7 * px)) / (4 * px), -1, 1)
    color = color * (0.90 + 0.13 * grain + 0.07 * stains + 0.20 * np.maximum(edge, 0))[..., None]
    return Result(color, height + grain * 1.3 * px,
                  rough + 0.10 * (1 - grain) + 0.07 * stains - 0.08 * np.maximum(edge, 0))


def skin(s, rough=0.5, sharp=0.35, pore=1.0):
    """Skin: what is painted stays as it is, without steps; pores and slight redness are new."""
    px = s.px
    soft = s.enlarged(0.9)
    color = np.clip(soft + sharp * (soft - blur(soft, 1.5 * s.scale)), 0, 1)
    l, far = luma(color)[..., None], s.enlarged(3)
    tint, calm_tint = color / np.maximum(l, 0.03), far / np.maximum(luma(far)[..., None], 0.03)
    color = mix(calm_tint, tint, smooth(0.08, 0.2, np.abs(tint - calm_tint).max(-1, keepdims=True))) * l
    pores = noise(s.shape, s.seed + 1, 8 * px, 2.5 * px, 0.2) * pore
    mottle = noise(s.shape, s.seed + 2, 120 * px, 20 * px, 0.8)
    color = color * (1 + 0.012 * pores)[..., None] * (1 + np.float32([0.014, -0.005, -0.007]) * mottle[..., None])
    # Brows and shadows lie deeper, but hardly.
    l = luma(color)
    height = blur(l / np.maximum(blur(l, 24 * px), 0.05) - 1, 2 * px) * 4 * px
    return Result(color, height + pores * 0.14 * px, rough + 0.05 * pores)


def eyelid(s, pore=1.0):
    """Lashes and folds are thin lines; they are smoothed along themselves and kept dark and sharp."""
    r = skin(s, pore=pore)
    k, n = s.scale, 16
    source = pad_source(s.rgba[..., :3], s.wraps, n)
    tx, ty, _, _ = flow(source, 0.7, 2.0)
    lines = s.crop(enlarge(along(source, tx, ty, 7, 0.7), k), n)
    lines = np.clip(lines + 0.9 * (lines - blur(lines, 1.2 * k)), 0, 1)
    l = luma(lines)
    far = np.abs(blur(l, 3 * k) - l)
    r.color = mix(r.color, lines, smooth(0.01, 0.06, far)[..., None])
    if s.cut_out:
        # The row of lashes right at the opening, where the original only has steps.
        solid = s.crop(enlarge(blur(pad_source(s.rgba[..., 3:4], s.wraps, n), 1.2), k), n)[..., 0]
        calm = s.enlarged(1.6)
        calm = calm * mix(0.45, 1.0, smooth(0.10, 0.45, luma(calm)))[..., None]
        r.color = mix(r.color, calm, smooth(1.0, 0.86, solid)[..., None])
        for (pattern, width), row in LASHES.items():
            if width == s.size[0] and fnmatch.fnmatchcase(s.name.lower(), pattern):
                lashes(s, r, solid, *row)
    return r


# Rows of lashes too thin for the pixels of the original: from and to which angle around the opening, clockwise from the
# right in degrees, how long in pixels of the original, and how many.
LASHES = {
    ("kolin_eye.*", 64): (5, 88, 5.0, 17), ("kolin_eye.*", 32): (5, 88, 2.5, 17),
    ("hzelda_eye.*", 64): (-12, 95, 5.0, 20), ("uri_eye.*", 32): (10, 75, 2.6, 15),
}


def lashes(s, r, solid, start, end, length, count):
    """Single hairs from the edge of the opening outwards, bent a little, thin at their tips."""
    k = s.scale
    hole = solid < 0.5
    if np.mean(hole) < 0.02:
        return  # closed
    y, x = np.mgrid[0:s.shape[0], 0:s.shape[1]].astype(np.float32)
    cx, cy = float(x[hole].mean()), float(y[hole].mean())
    rng = np.random.default_rng(s.seed + 9)
    ink = np.zeros(s.shape, np.float32)
    reach = np.arange(0, max(s.shape), 0.5)
    for i in range(count):
        part = (i + 0.5 + rng.uniform(-0.3, 0.3)) / count
        a = np.radians(start + (end - start) * part)
        px, py = cx + np.cos(a) * reach, cy + np.sin(a) * reach
        inside = (px >= 0) & (py >= 0) & (px < s.shape[1] - 1) & (py < s.shape[0] - 1)
        open_here = hole[py[inside].astype(int), px[inside].astype(int)]
        if not open_here.any():
            continue
        rim = reach[inside][np.nonzero(open_here)[0][-1]]
        # Short at both ends of the row.
        long = length * k * rng.uniform(0.7, 1.1) * (0.45 + 0.55 * np.sin(np.pi * min(max(part, 0.0), 1.0)) ** 0.6)
        side = rng.uniform(-0.15, 0.1) - 0.25
        along_ = np.linspace(0, 1, 24)
        qx = cx + np.cos(a) * (rim - 0.3 * k + long * along_) - np.sin(a) * long * side * along_ ** 2
        qy = cy + np.sin(a) * (rim - 0.3 * k + long * along_) + np.cos(a) * long * side * along_ ** 2
        x0, x1 = int(max(qx.min() - k, 0)), int(min(qx.max() + k, s.shape[1]))
        y0, y1 = int(max(qy.min() - k, 0)), int(min(qy.max() + k, s.shape[0]))
        if x1 <= x0 or y1 <= y0:
            continue
        gx, gy = x[y0:y1, x0:x1, None], y[y0:y1, x0:x1, None]
        wide = k * 0.20 * (1 - 0.85 * along_)
        near = np.hypot(gx - qx, gy - qy) - wide
        ink[y0:y1, x0:x1] = np.maximum(ink[y0:y1, x0:x1], smooth(0.06 * k, -0.06 * k, near.min(-1)) * 0.85)
    dark = np.float32([0.10, 0.075, 0.06])
    r.color = mix(r.color, dark, ink[..., None])


def face(s):
    """A face with its brow and hairline made of hairs."""
    r = eyelid(s)
    soft = s.enlarged(1.0)
    hairy = smooth(0.46, 0.38, luma(soft)) * polygons(s, [
        [(6, 42), (32, 27), (51, 30), (51, 37), (34, 38), (9, 47)], box(-2, -2, 66, 8),
        [(44, 4), (66, 4), (66, 66), (57, 66), (56, 22)]], 1.5)
    strands = fur(s, 0.4)
    light = luma(strands.color) / np.maximum(blur(luma(strands.color), 1.5 * s.scale), 0.03)
    r.color = r.color * mix(1, np.clip(0.35 + 0.62 * light, 0.5, 1.5), hairy)[..., None]
    r.height = r.height + strands.height * 0.25 * hairy
    r.rough = mix(r.rough, 0.45, hairy)
    return r


def triforce_hand(s):
    """The mark on the back of the hand: three exact triangles that touch at their corners."""
    source = s.rgba[..., :3]
    x, y = np.meshgrid(np.arange(source.shape[1]), np.arange(source.shape[0]))
    out = (np.hypot(x - 23.5, (y - 47) * 1.1) > 14) | ((luma(source) > 0.46) & ((y < 37) | (y > 55)))
    # The skin below the mark comes from around it.
    near = blur(source * out[..., None], 3) / np.maximum(blur(out.astype(np.float32), 3), 1e-3)[..., None]
    hide = blur(np.float32((luma(source) < luma(near) * 0.94) & ~out), 0.8)
    plain = Source.__new__(Source)
    plain.__dict__.update(s.__dict__)
    plain.rgba = s.rgba.copy()
    plain.rgba[..., :3] = mix(source, near, np.clip(hide * 3, 0, 1)[..., None])
    r = skin(plain)
    mark = polygons(s, [[(23.5, 37.8), (29.3, 45.9), (17.7, 45.9)], [(17.6, 46.2), (23.4, 54.3), (11.8, 54.3)],
                        [(29.4, 46.2), (35.2, 54.2), (23.6, 54.3)]], 0.10)
    r.color = mix(r.color, r.color * np.float32([0.67, 0.61, 0.53]), mark[..., None])
    return r


def worn_metal(s, rough=0.32, depth=1.0):
    """Small metal parts. Their painted shine is most of what tells their shape, so it stays."""
    color = worn(s, 4, 1.0, 0.35)
    height, color, detail = folds(s, color, depth)
    px = s.px
    stains = noise(s.shape, s.seed + 3, 200 * px, 10 * px, 1.0)
    scratches = noise(s.shape, s.seed + 4, 110 * px, 1.1, 0.0, 0.5, 0.03) + noise(s.shape, s.seed + 5, 110 * px, 1.1, 0.0, -0.8, 0.03)
    color = color * (1.12 + 0.05 * stains + 0.02 * scratches)[..., None]
    return Result(color, height + scratches * 0.08 * px, np.clip(rough + 0.08 * stains - 0.08 * np.tanh(detail) + 0.02 * scratches, 0.12, 0.8), 1.0)


def iron(s):
    """Plates, pipes and bars that have stood outside for long. Rust is a crust on the metal, and not metal itself."""
    r = worn_metal(s, 0.4, 1.1)
    px = s.px
    red = (r.color[..., 0] - r.color[..., 2]) / np.maximum(r.color[..., 0], 0.06)
    spots = noise(s.shape, s.seed + 11, 90 * px, 2 * px, 0.5)
    rust = smooth(0.35, 0.75, red + 0.16 * spots)
    grit = noise(s.shape, s.seed + 12, 9 * px, 1.1, 0.2)
    r.color = r.color * (1 + rust * 0.07 * grit)[..., None]
    r.height = r.height + rust * grit * 0.5 * px
    r.rough = np.clip(r.rough + rust * 0.42, 0.1, 0.95)
    r.metal = 1 - 0.9 * rust
    return r


def box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def light_parts(s, boxes_, lo, hi):
    """Buckles and studs: what is lighter than the leather around it inside these places of the original."""
    return area(s, [box(*b) for b in boxes_], 0.5) * smooth(lo, hi, luma(s.enlarged(0.45)))


def polygons(s, outlines, soft=0.0):
    """Mask of convex shapes with exact edges, in pixels of the original, corners clockwise as seen. soft: in the same."""
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale
    found = np.zeros(s.shape, np.float32)
    rim = max(soft, 0.6 / s.scale)
    for points in outlines:
        within = np.full(s.shape, 1e9, np.float32)
        for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1]):
            length = np.hypot(bx - ax, by - ay)
            within = np.minimum(within, ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / length)
        found = np.maximum(found, smooth(-rim, rim, within))
    return found


def dot(s, x, y, radius):
    gx, gy = grid(s.shape)
    return smooth(radius * 1.35, radius * 0.45, np.hypot((gx + 0.5) / s.scale - x, (gy + 0.5) / s.scale - y))


def stroke(s, ax, ay, bx, by, wide):
    """A straight bar with round ends."""
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale - ax, (y + 0.5) / s.scale - ay
    dx, dy = bx - ax, by - ay
    at = np.clip((x * dx + y * dy) / (dx * dx + dy * dy), 0, 1)
    return smooth(wide / 2 + 0.6 / s.scale, wide / 2 - 0.6 / s.scale, np.hypot(x - at * dx, y - at * dy))


def dome(s, cx, cy, size):
    """A rivet: how high it is, from 0 to 1."""
    x, y = grid(s.shape)
    far = np.hypot((x + 0.5) / s.scale - cx, (y + 0.5) / s.scale - cy) / size
    return np.sqrt(np.clip(1 - far * far, 0, 1)), smooth(1.05, 0.95, far)


def rosette(s, cx, cy, wide, high, petals=12):
    """A stud like a flower."""
    x, y = grid(s.shape)
    u, v = ((x + 0.5) / s.scale - cx) / wide, ((y + 0.5) / s.scale - cy) / high
    r, turn = np.hypot(u, v), np.arctan2(v, u)
    rim = 0.93 + 0.07 * np.abs(np.cos(turn * petals / 2)) ** 0.5
    petal = np.abs(np.cos(turn * petals / 2)) ** 0.6 * smooth(0.28, 0.36, r) * smooth(1.0, 0.8, r / rim)
    middle = np.sqrt(np.clip(1 - (r / 0.27) ** 2, 0, 1))
    return np.maximum(petal, middle), smooth(1.01, 0.97, r / rim)


def belts(s):
    r = paste(leather(s), cloth(s, 0.8), area(s, [box(65, 65, 128, 128)], 0.5))
    r = paste(r, worn_metal(s), light_parts(s, [(0, 0, 32, 32), (25, 86, 33, 112)], 0.25, 0.36))
    px = s.px
    high, where = rosette(s, 42.6, 16.4, 7.3, 8.2)
    stud = Result(np.float32([0.60, 0.57, 0.46]) * (0.25 + 0.75 * high)[..., None], high * 14 * px, 0.34, 1.0)
    return paste(r, stud, where)


def ridge(s, points, wide):
    """A raised line that bends smoothly through points, in pixels of the original: 1 on its top, 0 beside it."""
    p = np.float32([points[0]] + list(points) + [points[-1]])
    line = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        u = np.linspace(0, 1, 10, endpoint=False)[:, None]
        line.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3))
    line = np.concatenate(line + [p[-1:]])
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale
    far = np.full(s.shape, 1e9, np.float32)
    for (ax, ay), (bx, by) in zip(line, line[1:]):
        dx, dy = bx - ax, by - ay
        at = np.clip(((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
        far = np.minimum(far, (x - ax - at * dx) ** 2 + (y - ay - at * dy) ** 2)
    return np.sqrt(np.clip(1 - far / (wide / 2) ** 2, 0, 1)), np.sqrt(far)


# The lines on Link's gauntlets, one of them cut by the edge of the texture.
GAUNTLET = [
    [(2.5, 13.6), (2.5, 9.2), (3.4, 7.6), (9, 7.3), (12.9, 8.8), (14.7, 12), (14.4, 16), (12, 19.3), (8.6, 22), (5.4, 25.2)],
    [(2.5, 18), (2.5, 28), (3.6, 32.2), (6.2, 33.4), (9, 31.4), (12, 28), (14.8, 25.6), (16.8, 23.4)],
    [(8.8, 37), (8.3, 41.2), (5.8, 44), (3.4, 46.6), (2.6, 49.5), (2.7, 54), (3.8, 55.4), (8, 55.4), (9.6, 54), (9.7, 50.8), (8.6, 49.5), (6.4, 49.5)],
]
GAUNTLET_RIM = [
    [(-2, 2.6), (9, 2.6), (14.6, 3.9), (18.3, 7.4), (19.5, 12), (19.3, 18), (17.3, 23), (15.2, 28), (14, 33), (12.9, 38), (12.6, 45), (13.3, 50),
     (15, 55), (12.6, 57.4), (8, 59.2), (-2, 59.6)],
]


def stitches(s, lines, wide=0.85, length=1.9):
    """Thread sewn along smooth lines: where, and how high, from 0 to 1."""
    found = np.zeros(s.shape, np.float32)
    k = s.scale
    for points in lines:
        p = np.float32([points[0]] + list(points) + [points[-1]])
        line = []
        for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
            u = np.linspace(0, 1, 12, endpoint=False)[:, None]
            line.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3))
        line = np.concatenate(line + [p[-1:]])
        along_it = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        count = max(1, round(along_it[-1] / length))
        ends = np.linspace(0, along_it[-1], count + 1)
        gap = 0.19 * length
        for lo, hi in zip(ends[:-1] + gap, ends[1:] - gap):
            (ax, bx), (ay, by) = (np.interp([lo, hi], along_it, line[:, i]) for i in (0, 1))
            x0, x1 = int(max(0, (min(ax, bx) - wide) * k)), int(min(s.shape[1], (max(ax, bx) + wide) * k + 1))
            y0, y1 = int(max(0, (min(ay, by) - wide) * k)), int(min(s.shape[0], (max(ay, by) + wide) * k + 1))
            if x1 <= x0 or y1 <= y0:
                continue
            y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            x, y = (x + 0.5) / k - ax, (y + 0.5) / k - ay
            dx, dy = bx - ax, by - ay
            at = np.clip((x * dx + y * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
            far = np.hypot(x - at * dx, y - at * dy) / (wide / 2 * (0.75 + np.sin(at * np.pi) * 0.25))
            found[y0:y1, x0:x1] = np.maximum(found[y0:y1, x0:x1], np.sqrt(np.clip(1 - far * far, 0, 1)))
    return found


def sewn(s, r, high, tint, lift=7.0):
    """Puts thread on cloth: a shadow beside it, and its own color."""
    px = s.px
    where = smooth(0.0, 0.35, high)
    shadow = np.clip(blur(where, 0.45 * s.scale) * 1.2, 0, 1) * (1 - where)
    r.color = r.color * (1 - 0.30 * shadow)[..., None]
    r.color = mix(r.color, tint * (0.72 + 0.38 * high)[..., None], where[..., None])
    r.height = r.height + high * lift * px
    r.rough = mix(r.rough, 0.7, where)
    return r


def key(s, steps, lines):
    """The border of steps between two lines on the sash."""
    strokes = [stroke(s, *points, 0.95) for points in lines]
    k = s.scale
    found = np.maximum.reduce(strokes)
    for points in steps:
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            x0, x1 = int(max(0, (min(ax, bx) - 1) * k)), int((max(ax, bx) + 1) * k)
            y0, y1 = int(max(0, (min(ay, by) - 1) * k)), int((max(ay, by) + 1) * k)
            part = found[y0:y1, x0:x1]
            y, x = np.mgrid[y0:y0 + part.shape[0], x0:x0 + part.shape[1]].astype(np.float32)
            x, y = (x + 0.5) / k, (y + 0.5) / k
            far = np.maximum(np.maximum(min(ax, bx) - x, x - max(ax, bx)), np.maximum(min(ay, by) - y, y - max(ay, by)))
            np.maximum(part, smooth(0.45 + 0.6 / k, 0.45 - 0.6 / k, far), out=part)
    return found


def border(s, r, where, place):
    """Draws a border of light thread over what is left of the painted one."""
    light = s.enlarged(3.0)
    ground = light * 0.72
    grey = luma(light)[..., None]
    thread = mix(light, grey * np.float32([1.0, 1.02, 1.08]), 0.6) * 1.45
    r.color = mix(r.color, ground * (r.color / np.maximum(blur(r.color, 2 * s.scale), 0.03)).clip(0.8, 1.2), place[..., None])
    return sewn(s, r, where * (0.9 + 0.1 * place), thread, 4)


# The vine with its spirals and the flowers on the sleeves, in pixels of the original, followed line by line.
VINE = [
    [(250.4, 33.3), (245, 32.3), (242, 30.5), (236.5, 26.4), (232, 21.4), (228.2, 16.4), (223.2, 12.2), (216.5, 9.6), (212, 8.9), (206, 10.2),
     (202.7, 12.8), (201, 16), (200.5, 20), (201, 23.3), (202.7, 25.8), (205.4, 27.5), (209.9, 27.6), (213.6, 25.8), (215.2, 23.3), (215.4, 20),
     (214.3, 17.8), (212.1, 15.9), (209.3, 15.4), (207, 16.7)],
    [(250.4, 37.2), (247, 36), (242.7, 34.2), (238.8, 32.2), (233.8, 28.9), (231.5, 25.6), (227.7, 20.5), (222.7, 15.5), (219.9, 13.3),
     (216.5, 12), (212, 11.3), (207.1, 12.3), (204.4, 14), (203, 16.7), (202.8, 20), (203.8, 23), (206.3, 24.9), (209.3, 25.1), (212, 23.5),
     (212.8, 21), (211.8, 18.9), (209.6, 18.3)],
    [(230.4, 25.5), (226, 26.4), (223.8, 28.9), (221.9, 32.5), (221.4, 36), (222.4, 39.4), (224.9, 42.3), (227.6, 44), (231, 44.3),
     (234.2, 42.8), (236.4, 40), (237, 36.3), (235.7, 33.5), (232.6, 32.3), (229.5, 33)],
    [(230.6, 28.2), (227.4, 28.6), (225.4, 30.5), (224.3, 33.3), (224.4, 36.7), (226, 39.4), (228.3, 41.3), (231, 41.3), (233.4, 39),
     (233.8, 36.5), (232, 35), (229.8, 36)],
    [(178.2, 17.5), (177.5, 14), (177.6, 10.5), (178.6, 7.2), (181, 5.3), (184.3, 5.4), (187, 7.4), (188.8, 10), (189.3, 13), (188.7, 16.4), (185.4, 19.6)],
    [(181.2, 15), (180.4, 12.8), (181, 10.3), (183.2, 9), (185.6, 10), (186.6, 12.6), (186.3, 15.4)],
    [(178.2, 18.4), (180, 21), (181.8, 23.4), (183.8, 23), (184.6, 24.8), (183.6, 26.6), (180.8, 27.6), (177.9, 27), (176.6, 25)],
    [(228.2, 96.8), (224.3, 95.3), (221.3, 93.1), (219.5, 89.8), (219.3, 85.9), (220.2, 81.5), (222.6, 78.6), (226, 77.3), (229.4, 77.5), (232.2, 79.2),
     (234.2, 82), (234.6, 85), (233.6, 87.5), (231, 88.9), (228.2, 88.5), (226.2, 86.6), (226.3, 84.6)],
    [(227.7, 93.6), (224.9, 92.9), (222.9, 90.7), (221.9, 87.6), (221.9, 84.4), (223.2, 81.6), (225.4, 80), (228.3, 79.9), (230.6, 81.2), (231.6, 83.5),
     (231, 85.6), (228.9, 85.6)],
    [(212.1, 103), (212.7, 99.2), (211.4, 96), (208.8, 94.3), (204.9, 93.9), (202, 95), (200.6, 98), (200.4, 101.5), (200.8, 105), (202, 107.8), (204.5, 109.3),
     (207.7, 109.6), (211.6, 109.4)],
    [(198.6, 99.8), (197.7, 103.1), (198.4, 107), (200.4, 110.4), (203.2, 112.1), (207.1, 112.5), (210.6, 112.2), (213, 110.3), (215.6, 108.6)],
    [(209.6, 97.6), (209.6, 101.6), (208.4, 104.6), (206, 105.4), (204.6, 103.6), (205.6, 101.9)],
]
FLOWERS = [
    [(234.3, 8.3), (237.1, 12.5)], [(241.8, 8.4), (239.8, 12.3)], [(231.6, 14.5), (235.6, 14.5)], [(241, 14.5), (245.6, 14.5)],
    [(237.6, 15.9), (236.4, 19.4)], [(239.6, 16.5), (241.8, 20.6)],
    [(232.1, 101.1), (234.4, 104.8)], [(239.8, 101.5), (237.7, 104.8)], [(228.4, 107.4), (233, 107.4)], [(238, 107.4), (242.8, 107.4)],
    [(234.7, 109.6), (232.9, 113)], [(237.3, 110), (239.6, 113.8)],
    [(228.2, 97.4), (230.6, 99.7)],
]


def farm_top(s):
    r = cloth(s)
    # The painted embroidery goes, and the folds under it stay.
    traced = stitches(s, VINE + FLOWERS, 2.6, 99)
    r.color = mix(r.color, r.color / np.maximum(blur(r.color, 1.2 * s.scale), 0.03) * s.enlarged(3.0), (0.8 * smooth(0, 0.5, traced))[..., None])
    r.height = mix(r.height, blur(r.height, 2.5 * s.scale), 0.8 * smooth(0, 0.5, traced))
    thread = s.enlarged(3.0) * np.float32([0.66, 0.62, 0.50])
    r = sewn(s, r, stitches(s, VINE), thread)
    r = sewn(s, r, stitches(s, FLOWERS, 1.0, 99), thread * 0.85)
    steps = [[(5 * i + 1.5, 13.5), (5 * i + 1.5, 10.9), (5 * i - 1.5, 10.9), (5 * i - 1.5, 8.5)] for i in range(0, 28)]
    steps += [[(141.5, 5 * i + 13.5), (143.9, 5 * i + 13.5), (143.9, 5 * i + 15.5), (146.5, 5 * i + 15.5)] for i in range(1, 4)]
    lines = [(-5, 8.5, 146.5, 8.5), (-5, 13.5, 141.5, 13.5), (146.5, 8.5, 146.5, 30.5), (141.5, 13.5, 141.5, 30)]
    place = np.maximum(polygons(s, [box(-9, 7.6, 147.4, 14.4)], 0.4), polygons(s, [box(140.6, 7.6, 147.4, 31)], 0.4))
    return border(s, r, key(s, steps, lines), place)


def farm_lower(s):
    r = cloth(s)
    steps = [[(5 * i + 1.5, 55.5), (5 * i + 1.5, 52.9), (5 * i + 4.5, 52.9), (5 * i + 4.5, 50.5)] for i in range(1, 27)]
    steps += [[(6.5, 5 * i + 2.5), (9.3, 5 * i + 2.5), (9.3, 5 * i + 0.5), (11.5, 5 * i + 0.5)] for i in range(5, 9)]
    lines = [(6.5, 50.5, 137, 50.5), (6.5, 55.5, 137, 55.5), (6.5, 23, 6.5, 55.5), (11.5, 23, 11.5, 50.5)]
    place = np.maximum(polygons(s, [box(5.6, 49.6, 138, 56.4)], 0.4), polygons(s, [box(5.6, 21.5, 12.4, 56.4)], 0.4))
    r = border(s, r, key(s, steps, lines), place)
    # Rings woven into the belt.
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale
    rings = np.zeros(s.shape, np.float32)
    for cx in [9.25 * i + 9.2 for i in range(20)] + [211.5, 221, 231, 241.2]:
        far = np.abs(np.hypot((x - cx) / 2.55, (y - 7) / 2.75) - 1) * 2.6
        rings = np.maximum(rings, np.sqrt(np.clip(1 - (far / 0.55) ** 2, 0, 1)))
    ground = polygons(s, [box(3, 4.2, 245, 10.4)], 0.3)
    flat = s.enlarged(2.2)
    l = luma(blur(s.enlarged(0.9), 2.5 * s.scale))[..., None]
    yellow = l * np.float32([1.30, 1.02, 0.38])
    r.color = mix(r.color, mix(flat, yellow * luma(r.color)[..., None] / np.maximum(blur(luma(r.color), 2 * s.scale), 0.03)[..., None], 0.8), ground[..., None])
    r.height = mix(r.height, blur(r.height, 2 * s.scale), 0.7 * ground)
    return sewn(s, r, rings * ground, l * np.float32([1.35, 0.62, 0.30]), 4)


def gauntlet(s):
    px = s.px
    plate = polygons(s, [[(-9, -9), (20.5, -9), (20.5, 75), (-9, 75)]], 0.2)
    flat = s.enlarged(2.6)
    lines = [ridge(s, points, 1.5) for points in GAUNTLET] + [ridge(s, points, 2.0) for points in GAUNTLET_RIM]
    high = np.maximum.reduce([a for a, _ in lines])
    near = np.minimum.reduce([b for _, b in lines])
    base = leather(s, 1.0)
    grain = base.height - blur(base.height, 6 * px)
    # Inside the rim the surface is new: smooth leather, darker right beside the lines.
    within = smooth(0.02, 0.05, luma(s.enlarged(0.8))) * plate
    shade = 1.02 - 0.28 * np.exp(-((near - 1.1) / 0.5) ** 2) * (high <= 0) + 0.34 * high
    stains = noise(s.shape, s.seed + 9, 200 * px, 14 * px, 1.0)
    new = Result(flat * (shade * (1 + 0.06 * stains))[..., None], grain + high * 15 * px, 0.48 + 0.05 * stains - 0.08 * high)
    r = paste(base, new, within)
    return paste(r, worn_metal(s), light_parts(s, [(22, 27, 32, 35)], 0.24, 0.34))


def mail(s):
    """Chain mail: rows of rings, each half a ring beside the one above, as light and dark as the original."""
    px = s.px
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale
    high = np.zeros(s.shape, np.float32)
    for dx, dy, lean in ((0, 0, 0.35), (2, 2, -0.35)):
        u, v = (x + dx) % 4 - 2, (y + dy) % 4 - 2
        r = np.hypot(u, v)
        wire = np.sqrt(np.clip(1 - ((r - 1.55) / 0.48) ** 2, 0, 1))
        # Every ring goes over its neighbor on one side and under on the other.
        high = np.maximum(high, wire * (0.72 + 0.28 * np.sin(np.arctan2(v, u) + lean * 4)))
    light = s.enlarged(3)
    return Result(light * (0.22 + 1.5 * high)[..., None], high * 16 * px, 0.34, smooth(0.1, 0.4, high))


def glove(s):
    return paste(leather(s, 0.8), skin(s), area(s, [box(0, 0, 31, 17.5)], 0.5))


def grip(s):
    """The Master Sword's hilt: purple metal, and a green band crossing over the purple grip."""
    px = s.px
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale
    # Measured from the original, where the pattern is barely more than steps.
    across, down = 2 * np.pi * (x - 10.3) / 16.5, 2 * np.pi * (y - 4.9) / 9.75
    # The same as two families of lines: cos a + cos b = 2 cos((a + b) / 2) cos((a - b) / 2).
    one, two = np.cos((across + down) / 2), np.cos((across - down) / 2)
    first, second = smooth(0.50, 0.44, np.abs(one)), smooth(0.50, 0.44, np.abs(two))
    top, below = np.sqrt(np.clip(1 - (one / 0.5) ** 2, 0, 1)), np.sqrt(np.clip(1 - (two / 0.5) ** 2, 0, 1))
    band = np.maximum(first, second)
    height = np.maximum(top, below * 0.75 * (1 - first)) * 9 * px
    shade = luma(s.enlarged(4))
    shade = np.clip(shade / np.median(shade[:, : int(20 * s.scale)]), 0.6, 1.6)
    threads = noise(s.shape, s.seed + 11, 40 * px, 1.5, 0.3)
    gap = np.clip(1 - 0.45 * np.exp(-((np.minimum(np.abs(one), np.abs(two)) - 0.56) / 0.07) ** 2), 0, 1)
    purple = np.float32([0.22, 0.18, 0.345]) * (shade * gap * (1 + 0.04 * threads))[..., None]
    green = np.float32([0.11, 0.195, 0.145]) * (shade * (0.8 + 0.35 * height / (9 * px)) * (1 + 0.08 * threads))[..., None]
    wrap = Result(mix(purple, green, band[..., None]), height + threads * 0.3 * px, 0.55 - 0.05 * band)
    r = worn_metal(s, 0.28)
    return paste(r, wrap, polygons(s, [[(-9, 3.1), (20, 3.1), (20, 54.8), (-9, 54.8)]]))


def scabbard(s):
    source = s.enlarged(0.8)
    blue = smooth(0.0, 0.05, source[..., 2] - source[..., 0])
    strap = area(s, [box(27, 0, 52, 25)], 0.5) * smooth(0.45, 0.3, luma(source))
    return paste(paste(worn_metal(s, 0.28), leather(s), strap), cloth(s, 0.6), blue)


def shield(s):
    """Steel frame, painted field, and straps on the back."""
    r = carving(s, metal=1.0, depth=1.1, smallest=4, faint=0.9)
    r.rough = np.clip(r.rough + 0.06, 0.2, 0.8)
    source = s.enlarged(0.7)
    high, low = source.max(-1), source.min(-1)
    painted = smooth(0.30, 0.45, (high - low) / np.maximum(high, 0.05)) * area(s, [box(66, 10, 128, 100)], 0.5)
    exact = blur(s.exact(None, 3, 0.9)[0], 0.7)
    chips = noise(s.shape, s.seed + 31, 40 * s.px, 2, 0.5)
    enamel = Result(exact * (1 + 0.05 * chips)[..., None], r.height * 0.35, 0.34 + 0.06 * chips)
    straps = area(s, [box(18, 115, 82, 128), box(67, 89, 79, 116)], 0.5)
    r = paste(paste(r, enamel, painted), leather(s), straps)
    px = s.px
    plain = noise(s.shape, s.seed + 32, 200 * px, 8 * px, 1.0)
    steel = Result(np.float32([0.36, 0.37, 0.38]) * (1 + 0.06 * plain)[..., None], 0, 0.30 + 0.05 * plain, 1.0)
    # The ornament at the top is too small to tell what it is, so its lines are only smoothed.
    crest_lines = Result(worn(s), r.height, 0.34, 1.0)
    r = paste(r, crest_lines, area(s, [[(112, 13), (128, 3), (128, 28), (121, 28)]], 1))
    # Half of the Triforce; the other half of the shield is its mirror image. Its bed first, which also clears away
    # what was traced there.
    bed = polygons(s, [[(63.9, 84), (70, 84), (70, 106), (43, 106)]], 0.5) * (grid(s.shape)[0] < 64 * s.scale)
    sunk = Result(np.float32([0.17, 0.18, 0.18]) * (1 + 0.10 * plain)[..., None], -2 * px, 0.5, 1.0)
    r = paste(r, sunk, bed)
    left = grid(s.shape)[0] < 64 * s.scale
    frame = np.maximum.reduce([stroke(s, 62.6, 77, 62.6, 88, 1.2), stroke(s, 62.6, 86.5, 44, 105, 0.8), stroke(s, 44, 105.2, 70, 105.2, 0.8)]) * left
    r = paste(r, Result(steel.color, 5 * px, 0.28, 1.0), frame)
    # All three meet at their corners: the middle one stays open.
    parts = polygons(s, [[(64, 88.2), (71.2, 95.6), (56.8, 95.6)], [(56.2, 96.2), (63.4, 103.6), (49.0, 103.6)]]) * left
    r = paste(r, Result(steel.color * 1.35, 8 * px * smooth(0, 0.9, blur(parts, 2 * px)), 0.24, 1.0), parts)
    # Both triangles of the golden one that can be seen.
    gold = polygons(s, [[(87.6, 113.6), (94.8, 120.6), (87.6, 127.6)], [(95.4, 121.2), (109.4, 135.2), (95.4, 135.2)]])
    golden = Result(np.float32([0.62, 0.54, 0.26]) * (1 + 0.08 * plain)[..., None], 8 * px * smooth(0, 0.9, blur(gold, 2 * px)), 0.28, 1.0)
    r = paste(r, golden, gold)
    for cx, cy, size in ((78.0, 34.6, 2.7), (52.2, 34.0, 2.9), (1.2, 112.4, 2.4), (127, 112, 2.4), (62.2, 76.4, 1.9), (43.4, 105.4, 1.9)):
        high, where = dome(s, cx, cy, size)
        r = paste(r, Result(steel.color * (0.75 + 0.45 * high)[..., None], r.height + high * 12 * px, 0.28, 1.0), where)
    return r


def strap(s):
    """The belts that go with the other outfits, some with pieces of mail and sleeve in the same picture."""
    r = belts(s)
    if s.size[1] < 128:
        return r
    r = paste(r, mail(s), area(s, [box(0, 64, 64, 128)], 0.3))
    return paste(r, cloth(s, 0.8), area(s, [box(64, 64, 128, 128)], 0.3))


def magic_belts(s):
    px = s.px
    r = leather(s)
    high, where = rosette(s, 42.6, 16.4, 7.3, 8.2)
    stud = Result(np.float32([0.60, 0.57, 0.46]) * (0.25 + 0.75 * high)[..., None], high * 14 * px, 0.34, 1.0)
    return paste(paste(r, worn_metal(s), light_parts(s, [(0, 0, 32, 32), (22, 84, 33, 112)], 0.25, 0.36)), stud, where)


def magic_armor(s):
    """Engraved plates. The game colors them: gold with rupees, dark without."""
    r = worn_metal(s, 0.24, 1.25)
    gem = area(s, [box(84, 2, 112, 22)], 0.4) if s.size[0] == 128 and s.size[1] == 128 else 0 * r.height
    return paste(r, Result(s.enlarged(0.8), 0, 0.06), gem)


def magic_body(s):
    r = cloth(s, 1.0, 4)
    # Half of a Triforce in red: the other half is this one mirrored at the edge of the picture.
    near = polygons(s, [box(-2, 34.5, 11.5, 48.5)], 0.6)
    red = smooth(0.02, 0.08, r.color[..., 0] - 2.2 * r.color[..., 1]) * near
    r.color = mix(r.color, np.float32([0.20, 0.09, 0.10]) * (1 + 0.5 * (luma(r.color) / np.maximum(blur(luma(r.color), 4), 0.02) - 1))[..., None],
                  red[..., None])
    top, left, right = (polygons(s, [o], 0.1) for o in ([(0, 35.8), (5.2, 41), (-5.2, 41)], [(6.5, 41.8), (6.5, 47), (3, 47)],
                                                       [(6.5, 41.8), (10, 47), (6.5, 47)]))
    mark = np.maximum.reduce([top, left, right])
    tint = np.float32([0.50, 0.12, 0.10]) * (top + left * 0.95 + right * 0.72)[..., None]
    r = paste(r, Result(tint / np.maximum(top + left + right, 1e-3)[..., None], r.height + 5 * s.px, 0.4), mark)
    r = paste(r, leather(s, 0.7), area(s, [box(28, -2, 88, 55)], 0.3))
    return paste(r, mail(s), area(s, [box(89, -2, 130, 36.5), box(27.5, 57, 77, 130), box(77, 92, 130, 130)], 0.3))


def hide(s, rough=0.3, depth=0.9):
    """The Zora's: smooth and always a little wet, with raised rims and lines."""
    color = worn(s, 4, 1.0, 0.45)
    height, color, _ = folds(s, color, depth)
    px = s.px
    pores = np.abs(noise(s.shape, s.seed + 1, 12 * px, 3 * px, 0.4))
    stains = noise(s.shape, s.seed + 3, 220 * px, 16 * px, 1.0)
    return Result(color * (0.97 + 0.05 * pores + 0.06 * stains)[..., None], height + pores * 0.5 * px, rough + 0.06 * stains)


def shell(s):
    """The Zora helmet: carved and polished by use."""
    r = hide(s, 0.42, 1.3)
    px = s.px
    lines = noise(s.shape, s.seed + 7, 90 * px, 5 * px, 0.3, 0.6, 0.15)
    return Result(r.color * (1 + 0.05 * lines)[..., None], r.height + lines * 0.5 * px, r.rough)


def zora_body(s):
    """Scales in the lower half, leather, ornaments and bare arms above."""
    scales = area(s, [box(-2, 60, 236, 130)], 0.4) * smooth(0.05, -0.02, s.enlarged(1.2)[..., 0] - s.enlarged(1.2)[..., 2])
    r = paste(leather(s), hide(s, 0.26, 1.5), scales)
    r = paste(r, skin(s), area(s, [box(200.5, -2, 258, 33)], 0.3))
    return paste(r, worn_metal(s), area(s, [box(95, -2, 104, 60), box(236, 60, 258, 130)], 0.3))


def wooden_shield(s):
    """Boards with the grain along them, in a binding of hide."""
    r = leather(s, 1.0, 0.6)
    px = s.px
    grain = noise(s.shape, s.seed + 1, 7 * px, 300 * px, 0.0)
    grain = grain / max(grain.std(), 1e-3)
    source = s.enlarged(1.0)
    boards = area(s, [[(-2, 12), (44, 34), (57, 48), (50, 74), (38, 92), (-2, 118)],
                      [(130, 14), (100, 22), (82, 36), (78, 60), (88, 92), (130, 116)]], 0.8)
    boards *= smooth(0.12, 0.2, source[..., 0] - source[..., 2])
    wood = Result(r.color * (1 + 0.07 * np.clip(grain, -2, 2))[..., None], r.height + np.clip(grain, -2, 2) * 1.1 * px, 0.55)
    r = paste(r, wood, boards)
    return paste(r, worn_metal(s), area(s, [box(-2, 26, 10, 42), box(-2, 76, 10, 92)], 0.4))


def eyeball(s):
    """Link's eye: the same oval iris with its light below, without steps, with fibers, and wet."""
    x, y = grid(s.shape)
    x, y = (x + 0.5) / s.scale - 0.5, (y + 0.5) / s.scale - 0.5
    white = np.median(s.rgba[:4, :, :3].reshape(-1, 3), 0)
    ys, xs = np.nonzero(luma(s.rgba) < luma(white) * 0.8)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    rx, ry = (np.ptp(xs) + 1) / 2, (np.ptp(ys) + 1) / 2
    u, v = (x - cx) / rx, (y - cy) / ry
    r, angle = np.hypot(u, v), np.arctan2(v, u) % (2 * np.pi)
    # Colors from just inside, as the picture is blurry at the rim.
    shrink = np.minimum(1, 0.92 / np.maximum(r, 0.01))
    source = blur(np.pad(s.rgba[..., :3], ((8, 8), (8, 8), (0, 0)), "edge"), 0.9)
    inner = sample(source, 8 + cx + u * rx * shrink, 8 + cy + v * ry * shrink)
    threads = along(noise((256, 2048), s.seed + 3, 24, 1.3, 0.0), np.zeros((256, 2048), np.float32),
                    np.ones((256, 2048), np.float32), 30, 1.5)
    fine = sample(np.clip(threads / threads.std(), -2, 2), angle / (2 * np.pi) * 2048, np.clip(r, 0, 1.2) * 200)
    inner = inner * (1 + 0.20 * fine * smooth(0.42, 0.55, r) * smooth(1.0, 0.85, r))[..., None]
    inner = inner * mix(1, 0.72, smooth(0.86, 0.99, r))[..., None]
    ball = white * (1 - 0.06 * smooth(1.0, 1.9, r))[..., None]
    return Result(mix(inner, ball, smooth(0.975, 1.02, r)[..., None]), 0, 0.06)


def looks_like_skin(s):
    """Where the colors are those of skin, without much pattern, 0 to 1."""
    soft = blur(pad_source(s.rgba[..., :3], s.wraps, 8), 2.0)
    r, g, b = soft[..., 0], soft[..., 1], soft[..., 2]
    high, low = soft.max(-1), soft.min(-1)
    gray = (high - low) / np.maximum(high, 0.02)
    hue = (g - b) / np.maximum(high - low, 0.01)   # 0 is red, 1 is yellow
    found = smooth(0.16, 0.22, gray) * smooth(0.58, 0.50, gray) * smooth(0.05, 0.2, hue) * smooth(0.85, 0.72, hue)
    found *= smooth(0.34, 0.46, luma(soft)) * (r >= g) * (g >= b)
    fine = luma(pad_source(s.rgba[..., :3], s.wraps, 8)) - luma(soft)
    found *= smooth(0.10, 0.05, np.sqrt(blur(fine * fine, 2.5)) / np.maximum(luma(soft), 0.1))
    return np.clip(s.crop(enlarge(blur(np.float32(found > 0.3), 1.5), s.scale), 8) * 2 - 0.5, 0, 1)


def stitched(s):
    """Cloth with embroidery in nearly its own color: the yarn lies on top and stays as light as it was."""
    r = cloth(s)
    k, n, px = s.scale, 16, s.px
    source = pad_source(s.rgba[..., :3], s.wraps, n)
    tx, ty, _, _ = flow(source, 0.5, 1.2)
    l = luma(s.crop(enlarge(along(source, tx, ty, 2, 0.7), k), n))
    line = np.clip((l - blur(l, 1.8 * k)) / np.maximum(blur(l, 1.8 * k), 0.1), -0.5, 0.6)
    yarn = smooth(0.03, 0.14, line)
    return Result(r.color * (1 + 0.9 * line)[..., None], r.height + yarn * 7 * px, r.rough - 0.12 * yarn)


def carpet(s, fields, border=stitched):
    """Short, thick wool. The plain part (rectangles in pixels of the original) is one color there, with noise from
    shrinking the picture; only the rest has a pattern."""
    px, n = s.px, 16
    r = border(s)
    source = pad_source(s.rgba[..., :3], s.wraps, n)
    y, x = np.mgrid[0:source.shape[0], 0:source.shape[1]].astype(np.float32) - n + 0.5
    for left, top, right, bottom in fields:
        # Its color without that of the border: how worn it is in places.
        within = ((x > left) & (x < right) & (y > top) & (y < bottom)).astype(np.float32)
        near = blur(within, 5.0)
        color = s.crop(enlarge(blur(source * within[..., None], 5.0) / np.maximum(near, 0.02)[..., None], s.scale), n)
        tufts = np.clip(noise(s.shape, s.seed + 1, 9 * px, 2.2 * px, -0.4), -2.2, 2.2)
        pressed = noise(s.shape, s.seed + 2, 300 * px, 60 * px, 0.6)
        # Yarn is never dyed quite evenly.
        yarn = np.clip(noise(s.shape, s.seed + 3, 40 * px, 7 * px, 0.3), -2, 2)
        pile = Result(color * (1 + 0.085 * tufts + 0.045 * yarn + 0.03 * pressed)[..., None], tufts * 0.45 * px + pressed * 0.3 * px,
                      np.full(s.shape, 0.94, np.float32))
        r = paste(r, pile, inside(s, (left, top, right, bottom), 2 * px))
    return r


def coat(s, rough=0.5):
    """A short, smooth coat, like that of a horse: muscles and folds are soft, and only fine hairs run along them."""
    k, px, n = s.scale, s.px, 16
    source = pad_source(s.rgba[..., :3], s.wraps, n)
    tx, ty, _, _ = flow(source, 1.2, 5.0)
    level, slope = (s.crop(enlarge(blur(a, 3.0), k), n) for a in (tx * tx - ty * ty, 2 * tx * ty))
    angle = 0.5 * np.arctan2(slope, level)
    fx, fy = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    hairs = along(noise(s.shape, s.seed + 1, 6 * px, 1.3, 0.0), fx, fy, max(int(4 * px), 2), 1.2)
    hairs = np.clip(hairs / hairs.std(), -2.5, 2.5)
    color = s.enlarged(1.1)
    # Long light hair, above the hooves for one, keeps its strands.
    pale = smooth(0.46, 0.62, luma(s.enlarged(2.0)))
    long = hair(s, rough, False)
    short = Result(color * (1 + 0.022 * hairs)[..., None], hairs * 0.06 * px, rough - 0.02 * hairs)
    return paste(short, long, pale)


def silk(s, rough=0.58):
    """Fine cloth: the folds and the embroidery of the original, and threads too thin to see one by one."""
    color = worn(s)
    height, color, detail = folds(s, color, 0.4)
    weave = noise(s.shape, s.seed + 3, 40 * s.px, 1.2, 0.3, 0.0, 0.1) + noise(s.shape, s.seed + 4, 40 * s.px, 1.2, 0.3, np.pi / 2, 0.1)
    return Result(color * (1 + 0.008 * weave)[..., None], height + weave * 0.05 * s.px, rough + 0.02 * weave - 0.08 * np.clip(detail, 0, 1))


def plain(s, rough=0.45):
    """Only the shapes, with exact outlines and a little life in the surface."""
    px = s.px
    color = mix(blur(s.exact(None, 5, 1.0)[0], 0.9), s.enlarged(0.9), 0.25)
    pores = noise(s.shape, s.seed + 1, 9 * px, 2.5 * px, 0.2)
    return Result(color * (1 + 0.012 * pores)[..., None], pores * 0.14 * px, rough + 0.05 * pores)


def hand(s):
    """Small hands and hairy arms, where the lines between fingers are a pixel wide and all there is."""
    r = skin(s, pore=0.3)
    lines = s.exact(None, 1.5, 0.5)[0]
    fine = blur(lines, 0.35 * s.scale)
    wide = s.enlarged(1.5)
    r.color = np.clip(r.color + 0.9 * (fine - wide) - 0.5 * (r.color - wide), 0, 1)
    return r


def braids(s, rough=0.62, long=1.9):
    """Many thin braids close to the head: each is plaited along its way, the partings between them are deep, and the skin
    below begins at a clear hairline. long: from one crossing to the next, in pixels of the original."""
    k, px, n = s.scale, s.px, 16
    rgb = s.rgba[..., :3]
    # Hair is redder than skin.
    red = blur(pad_source(rgb, s.wraps, n), 0.5)
    red = red[..., 0] / np.maximum(red[..., 1], 0.02)
    dark = smooth(0.24, 0.16, blur(luma(pad_source(rgb, s.wraps, n)), 0.5))
    mine = np.clip(np.maximum(smooth(1.26, 1.40, red), dark), 0, 1)
    mine = np.maximum(mine, smooth(0.70, 0.80, blur(mine, 2.5)))[n:-n, n:-n]  # without holes
    line = s.shape_of(mine)
    # Skin must not bleed into the braids, nor the other way round.
    inner, outer = s.rgba.copy(), s.rgba.copy()
    fill_in(inner, mine < 0.6)
    fill_in(outer, mine > 0.1)
    source = pad_source(inner[..., :3], s.wraps, n)
    tx, ty, _, _ = flow(source, 0.8, 2.5)
    # From the parting to the tips, which is down and a little to the right on the picture.
    side = np.where(tx * 0.3 + ty < 0, -1, 1)
    tx, ty = tx * side, ty * side
    l = luma(along(source, tx, ty, 5, 0.8))
    ridge = blur(l, 0.6) - blur(l, 2.6)
    ridge = ridge / np.sqrt(blur(ridge * ridge, 7) + 1e-6)
    # How far along its braid each place is: what has the directions as its slope.
    way = np.zeros(l.shape, np.float32)
    gx, gy = np.pad(tx, 1, mode="edge"), np.pad(ty, 1, mode="edge")
    flux = (gx[1:-1, 2:] - gx[1:-1, :-2] + gy[2:, 1:-1] - gy[:-2, 1:-1]) / 2
    for _ in range(4000):
        p = np.pad(way, 1, mode="edge")
        # At the rim it goes on the way it does inside.
        p[0], p[-1] = p[0] - gy[0], p[-1] + gy[-1]
        p[:, 0], p[:, -1] = p[:, 0] - gx[:, 0], p[:, -1] + gx[:, -1]
        way = (p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] - flux) / 4

    def full(a):
        return s.crop(enlarge(a.astype(np.float32), k), n)
    ridge, fx, fy = full(ridge), full(tx), full(ty)
    top = smooth(-1.0, 0.9, ridge)
    # Across a braid: 0 in the middle, to one side and the other up to 1 in the partings.
    gy, gx = np.gradient(ridge)
    slope = gy * fx - gx * fy
    across = np.arctan2(-slope / np.sqrt(blur(slope * slope, 7 * k) + 1e-9), ridge) / np.pi
    # Strands come from both sides in turn, down to the middle, and dip under each other there.
    right = smooth(-0.06, 0.06, across)
    way = full(way) / long + 0.9 * np.abs(across)
    bulge = mix(np.abs(np.sin(np.pi * way)), np.abs(np.sin(np.pi * (way + 0.5))), right) ** 0.7
    fine = along(noise(s.shape, s.seed + 1, 5, 1.2, 0.0), fx, fy, 9, 1.5)
    fine = np.clip(fine / fine.std(), -2, 2)
    shade = (0.50 + 0.54 * top) * (0.58 + 0.50 * bulge) * (1 + 0.06 * fine)
    color = full(blur(source, 1.3)) * 1.08 * shade[..., None]
    # Single hairs at the hairline, and no step up to the braids there.
    hairy = smooth(0.25, 0.85, blur(line, 0.35 * k) + 0.16 * fine)
    top = top * smooth(0.5, 1.0, blur(line, 0.9 * k))
    r = Result(color, (top * 2.6 + bulge * top * 1.5 + fine * 0.1) * px, rough + 0.15 * (1 - top))
    below = s.part(0, 0, s.size[0], s.size[1])
    below.rgba = outer
    return paste(skin(below, pore=0.3), r, hairy)


# ---- nature and village ---------------------------------------------------------------------------

def scatter(shape, x, y, angle, length, width, bend, outline, seed):
    """Lays many small pieces over each other, the last on top, on something that repeats. All in pixels: where each
    begins, which way it points, its length, half its width, and how far its end is bent sideways. outline: half the
    width along the piece, from 0 to 1. Gives the number of the piece at each pixel or -1, how far along it, and how far
    across, -1 to 1."""
    h, w = shape
    who = np.full(h * w, -1, np.int32)
    far, side = np.zeros(h * w, np.float32), np.zeros(h * w, np.float32)
    # Pieces of about one size go together, or the largest one would set the steps of all.
    order = np.arange(len(x))
    block = 3000
    for start in range(0, len(x), block):
        i = order[start:start + block]
        steps = int(np.ceil(length[i].max() * 1.3)) + 2
        rows = int(np.ceil(width[i].max() * 2.6)) + 2
        t = ((np.arange(steps) + 0.5) / steps).astype(np.float32)[None, :, None]
        v = np.linspace(-1, 1, rows, dtype=np.float32)[None, None, :]
        half = outline(t) * width[i][:, None, None]
        along_, across = t * length[i][:, None, None], v * half + bend[i][:, None, None] * t * t
        c, d = np.cos(angle[i])[:, None, None], np.sin(angle[i])[:, None, None]
        px = np.floor(x[i][:, None, None] + along_ * c - across * d).astype(np.int64) % w
        py = np.floor(y[i][:, None, None] + along_ * d + across * c).astype(np.int64) % h
        at = (py * w + px).ravel()
        full = px.shape
        who[at] = np.broadcast_to(i[:, None, None], full).ravel()
        far[at] = np.broadcast_to(t, full).ravel()
        side[at] = np.broadcast_to(v, full).ravel()
    return who.reshape(shape), far.reshape(shape), side.reshape(shape)


def same_light(s, color, sigma=2.2):
    """From afar it keeps the colors of the original."""
    k = s.scale
    far = blur(color, sigma * k)
    return color * np.clip(s.enlarged(sigma) / np.maximum(far, 0.02), 0.3, 3)


def colors_at(s, x, y, soft=0.6):
    """Colors of the original at places given in pixels of the large picture."""
    n = 8
    a = pad_source(s.rgba[..., :3], s.wraps, n)
    return sample(blur(a, soft), x / s.scale - 0.5 + n, y / s.scale - 0.5 + n)


def green(s, soft=0.8):
    """Where grass and moss grow, 0 to 1."""
    c = s.enlarged(soft)
    r, g, b = (np.maximum(c[..., i], 0.02) for i in range(3))
    return smooth(0.74, 0.58, b / g) * smooth(0.93, 1.0, g / r)


def places(s, count, seed):
    rng = np.random.default_rng(s.seed + seed)
    return rng, (rng.random(count) * s.shape[1]).astype(np.float32), (rng.random(count) * s.shape[0]).astype(np.float32)


def grass(s, long=6.0, wide=0.34, rough=0.85):
    """Blades of grass over each other, each in the color the original has at its root. long, wide: of a blade, in
    pixels of the original."""
    k = s.scale
    unit = min(k, 8)
    size = long * unit
    count = int(s.shape[0] * s.shape[1] / (size * max(wide * unit, 1.0) * 2) * 3.4)
    rng, x, y = places(s, count, 1)
    angle = (rng.random(count) * 2 * np.pi).astype(np.float32)
    length = (size * (0.55 + 0.75 * rng.random(count))).astype(np.float32)
    width = np.maximum(wide * unit * (0.7 + 0.6 * rng.random(count)), 0.8).astype(np.float32)
    bend = (rng.normal(0, 0.28, count) * length).astype(np.float32)
    who, far, side = scatter(s.shape, x, y, angle, length, width, bend, lambda t: (1 - t) ** 0.6 * (0.55 + 0.45 * t), s.seed)
    roots = colors_at(s, x, y)
    tone = (0.72 + 0.5 * rng.random(count) ** 1.3).astype(np.float32)
    # Some are dry, some fresh.
    dry = rng.normal(0, 1, count).astype(np.float32)[:, None] * np.float32([0.05, 0.015, -0.03])
    colors = roots * tone[:, None] * (1 + dry)
    depth = (np.arange(count) / count).astype(np.float32)
    ground = s.enlarged(1.2) * 0.45
    hit = (who >= 0)[..., None]
    new = np.where(hit, colors[who] * ((0.50 + 0.62 * far) * (0.72 + 0.28 * depth[who]) * (1 - 0.16 * np.abs(side)))[..., None], ground)
    height = np.where(hit[..., 0], depth[who] * 0.6 + far * 0.7 + (1 - side * side) * 0.25, 0)
    new, height = blur(new, 0.45), blur(height, 0.6)
    tufts = noise(s.shape, s.seed + 5, 30 * unit, 5 * unit, 0.9)
    new = same_light(s, new * (1 + 0.07 * tufts)[..., None])
    return Result(new, (height * 0.75 * unit + tufts * 0.8 * unit) * 0.8, rough)


def meadow(s):
    """Grass on ground that is stretched far: smaller blades, so that they have the size of real ones there."""
    return grass(s, 2.4, 0.17)


def flowers(s):
    """A meadow in bloom. What is brighter than the ground and not of its color is a flower, and becomes one with petals
    and a middle, in its own colors and as large as it was."""
    c, k = s.rgba[..., :3].copy(), s.scale
    shown = s.rgba[..., 3] > 0.5 if s.cut_out else np.ones(c.shape[:2], bool)
    bright = c.max(-1)
    tint = c / np.maximum(c.sum(-1, keepdims=True), 0.05)
    around = blur(bright * shown, 7) / np.maximum(blur(np.float32(shown), 7), 0.1)
    unlike = np.abs(tint - np.median(tint[shown], 0)).sum(-1)
    marks = np.float32((unlike > 0.15) & (bright > around * 1.25) & (bright > 0.3) & shown)
    close = blur(marks, 0.95) + 0.02 * blur(marks * bright, 0.6)
    top = close.copy()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            top = np.maximum(top, np.roll(close, (dy, dx), (0, 1)))
    at = np.argwhere((close >= top) & (close > 0.16))
    if not len(at):
        return meadow(s)
    # How large each is, the color of its petals and of its middle.
    size = np.sqrt(2 * 2.2 ** 2 * blur(marks, 2.2))[at[:, 0], at[:, 1]].clip(0.9, 3.4)
    weight = marks + 1e-4
    ring, heart = (np.stack([blur(c[..., i] * weight, sigma) / blur(weight, sigma) for i in range(3)], -1)[at[:, 0], at[:, 1]]
                   for sigma in (1.3, 0.45))
    fill_in(s.rgba, (spread_out(marks) > 0) | ~shown)
    r = meadow(s)
    rng = np.random.default_rng(s.seed + 3)
    n = len(at)
    y, x = ((at[:, i] + 0.5) * k for i in (0, 1))
    petals = np.where(size > 1.9, 9, 5)
    each_ = np.repeat(np.arange(n), petals)
    nth = np.concatenate([np.arange(p) for p in petals])
    angle = rng.uniform(0, 6.3, n)[each_] + nth * 2 * np.pi / petals[each_] + rng.normal(0, 0.1, len(each_))
    long = size[each_] * k * 1.12 * rng.uniform(0.88, 1.1, len(each_))
    f = lambda a: a.astype(np.float32)
    who, far, side = scatter(s.shape, f(x[each_]), f(y[each_]), f(angle), f(long), f(long * 2.1 / petals[each_]), f(0 * angle),
                             lambda t: np.sin(np.pi * np.clip(t, 0, 1) ** 0.75) + 0.10, s.seed + 4)
    hit = np.float32(who >= 0)
    petal = ring[each_][who] * (0.80 + 0.32 * far - 0.14 * np.abs(side))[..., None]
    gold = np.where((np.abs(heart - ring).max(-1) > 0.12)[:, None], heart, np.float32([0.86, 0.66, 0.16]))
    petal = mix(petal, gold[each_][who], smooth(0.34, 0.24, far)[..., None])
    where = blur(hit, 0.45)
    r.color = mix(r.color, petal, where[..., None])
    r.height = r.height + where * (1.2 + 0.5 * far) * min(k, 8) * 0.5
    r.rough = mix(np.float32(r.rough), np.float32(0.6), where)
    return r


def snow(s):
    """Snow: soft waves that the wind left, and grains that glitter."""
    k = s.scale
    unit = min(k, 8)
    color = s.enlarged(0.9)
    waves = noise(s.shape, s.seed + 1, 30 * unit, 3 * unit, 1.1, 0.5, 0.45)
    grain = noise(s.shape, s.seed + 2, 1.0 * unit, 0.13 * unit, 0.0)
    l = luma(color)
    relief = np.tanh((l - blur(l, 4 * k)) * 8)
    color = np.clip(color * (1 + 0.025 * waves + 0.025 * grain)[..., None], 0, 1)
    return Result(same_light(s, color), (relief * 1.6 + waves * 0.5 + grain * 0.06) * unit, np.clip(0.62 - 0.08 * np.maximum(grain - 1.2, 0), 0.2, 1))


def ice(s):
    r = plain(s, 0.1)
    cracks = veins(s.shape, s.seed + 5, 40 * min(s.scale, 8), 0.2 * min(s.scale, 8), 3 * min(s.scale, 8), 0.8)
    r.color = np.clip(r.color * (1 + 0.12 * cracks)[..., None], 0, 1)
    return r


def pebbles(s, share, size, seed):
    """Small stones: where (0 to 1), their color, and height in pixels. size: the usual one, in pixels of the original."""
    unit = min(s.scale, 8)
    usual = size * unit
    count = int(s.shape[0] * s.shape[1] * share / (usual * usual * 3.4))
    rng, x, y = places(s, count, seed)
    # Large ones are rare and lie on top of the small ones.
    radius = np.sort(np.clip(usual * np.exp(rng.normal(0, 0.45, count)), 1.0, usual * 3.2)).astype(np.float32)
    angle = (rng.random(count) * np.pi).astype(np.float32)
    ratio = (0.62 + 0.38 * rng.random(count)).astype(np.float32)
    who, far, side = scatter(s.shape, x, y, angle, radius * 2, radius * ratio, np.zeros(count, np.float32),
                             lambda t: np.sqrt(np.maximum(1 - (2 * t - 1) ** 2, 0)) ** 0.8, s.seed)
    dome = np.maximum(1 - (2 * far - 1) ** 2, 0) * np.maximum(1 - side * side, 0)
    hit = who >= 0
    colors = colors_at(s, x, y, 0.5)
    gray = luma(colors)[:, None]
    colors = mix(colors, gray, 0.35) * (0.74 + 0.62 * rng.random(count)).astype(np.float32)[:, None]
    return np.where(hit, smooth(0.0, 0.25, dome), 0), colors[who] * (0.62 + 0.45 * np.sqrt(dome))[..., None], np.where(hit, np.sqrt(dome) * radius[who], 0)


def soil(s, stones=0.12, size=0.36, rough=0.95, soft=0.5):
    """Trodden earth: crumbs, grit and small stones, with the roots and tracks of the original."""
    k = s.scale
    unit = min(k, 8)
    base, relief = broken(s, soft)
    crumbs = noise(s.shape, s.seed + 1, 3.5 * unit, 0.16 * unit, 0.25)
    lumps = noise(s.shape, s.seed + 2, 16 * unit, 1.2 * unit, 0.8)
    color = base * (1 + 0.10 * np.clip(crumbs, -2, 2) + 0.05 * lumps)[..., None]
    height = (crumbs * 0.16 + lumps * 0.45) * unit + relief * 1.3 * unit
    where, tint, high = pebbles(s, stones, size, 3)
    patches = smooth(-0.9, 0.5, noise(s.shape, s.seed + 4, 30 * unit, 4 * unit, 0.8))
    where = where * smooth(0.35, 0.65, patches + 0.2 * where)
    color = mix(color * (1 - 0.35 * np.clip(blur(where, 0.35 * unit) - where, 0, 1))[..., None], tint, where[..., None] * 0.85)
    return Result(same_light(s, color), height + high * 0.55 * where, rough - 0.12 * where)


def streaks(a, tx, ty, sigma, spacing=1.8):
    """Soft blur along the lines, like `along`, but quick: each round reaches twice as far as the one before. Lines may
    bend only slowly."""
    rounds = 1
    while spacing * np.sqrt((4 ** rounds - 1) / 6) < sigma and rounds < 7:
        rounds += 1
    step = sigma / np.sqrt((4 ** rounds - 1) / 6)
    x, y = grid(a.shape[:2])
    for i in range(rounds):
        dx, dy = tx * step * 2 ** i, ty * step * 2 ** i
        a = 0.5 * a + 0.25 * (sample(a, x + dx, y + dy) + sample(a, x - dx, y - dy))
    return a


def ways(s, sigma=0.6, rho=2.0, axis=None):
    """Which way the lines of the original run, at full size. axis: the one way that counts where they run across it,
    as for planks; "main" finds it. Third, where they do run across it, 0 to 1."""
    n, k = 16, s.scale
    source = pad_source(s.rgba[..., :3], s.wraps, n)
    tx, ty, strength, _ = flow(source, sigma, rho)
    level, slope = (tx * tx - ty * ty), 2 * tx * ty
    off = np.zeros(level.shape, np.float32)
    if axis is not None:
        if axis == "main":
            axis = 0.0 if np.sum(level * strength) > 0 else np.pi / 2
        off = smooth(0.75, 0.2, level * np.cos(2 * axis) + slope * np.sin(2 * axis))
        # Boards are straight. Only around knots does the grain give way a little.
        level, slope = (mix(a, b, np.maximum(off, 0.8)) for a, b in ((level, np.cos(2 * axis)), (slope, np.sin(2 * axis))))
    level, slope, off = (s.crop(enlarge(blur(a.astype(np.float32), 0.8), k), n) for a in (level, slope, off))
    angle = 0.5 * np.arctan2(slope, level)
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32), off


def broken(s, rugged=0.8, across=1.0, smallest=3, faint=1.0):
    """The original with its edges broken up the way those of stone and earth are, instead of soft steps. Second, the
    relief out of its light and shade, about -1 to 1. across: more than 1 breaks up only what runs up and down."""
    k = s.scale
    exact = s.exact(None, smallest, faint, True)[0]
    x, y = grid(s.shape)
    jag = [noise(s.shape, s.seed + 21 + i, 3.0 * k, 0.07 * k, 0.35) * rugged * 0.34 * k for i in (0, 1)]
    wide, high = s.shape[1], s.shape[0]
    at = np.clip(x + jag[0], -wide, 2 * wide), np.clip(y + jag[1] * across, -high, 2 * high)
    # Pulled along the lines, steps turn into streaks and thin edges.
    fx, fy, _ = ways(s)
    color = streaks(sample(s.enlarged(0.35), *at), fx, fy, 0.8 * k)
    color = mix(color, sample(exact, *at), 0.4)
    color = np.clip(color + 0.9 * (color - blur(color, 0.7 * k)), 0.3 * color, 1.2)
    l = luma(color)
    far = np.maximum(blur(l, 7 * k), 0.03)
    near = np.maximum(blur(l, 1.6 * k), 0.03)
    relief = 0.7 * np.tanh(1.6 * (blur(l, 0.25 * k) - far) / far) + 0.5 * np.tanh(2.2 * (blur(l, 0.08 * k) - near) / near)
    # Some of the light that is painted on it goes, as light is traced.
    color = color * ((far * (np.maximum(l, 0) / far) ** 0.85) / np.maximum(l, 0.02))[..., None]
    return color, relief


def cliff(s, rough=0.88, depth=1.0, rugged=0.95):
    """Rock in the shapes of the original: layers that broke off, sharp edges, cracks and grain."""
    k = s.scale
    unit = min(k, 8)
    color, relief = broken(s, rugged)
    face, pits = rock(s.shape, s.seed + 2, 26 * unit)
    small, _ = rock(s.shape, s.seed + 9, 7 * unit)
    dust = noise(s.shape, s.seed + 1, 1.6 * unit, 0.14 * unit, 0.15)
    gaps = veins(s.shape, s.seed + 40, 30 * unit, 0.13 * unit, 2.4 * unit, 0.9)
    tone = 1 + 0.07 * np.clip(face, -1.5, 1.5) + 0.06 * np.clip(small, -1.5, 1.5) + 0.05 * dust - 0.22 * pits - 0.42 * gaps
    color = same_light(s, color * np.clip(tone, 0.3, 1.6)[..., None], 3)
    height = relief * 3.2 * unit * depth + (face * 0.55 + small * 0.22 + dust * 0.04 - gaps * 0.7) * unit
    return Result(color, blur(height, 0.5), rough + 0.05 * np.clip(-face, -1, 1))


def canyon(s):
    """Dry rock far away or stretched wide: broad faces and ledges. The specks of the original are grain here, not bumps."""
    return cliff(s, 0.9, 1.7, 2.4)


def dry_ground(s):
    """The bare ground of Kakariko and Death Mountain: packed earth with loose stones of many sizes."""
    unit = min(s.scale, 8)
    r = soil(s, 0.16, 0.30, 0.93, 1.8)
    for size, share, seed in ((0.8, 0.10, 11), (1.5, 0.05, 12)):
        where, tint, high = pebbles(s, share, size, seed)
        r.color = mix(r.color * (1 - 0.45 * np.clip(blur(where, 0.5 * size * unit) - where, 0, 1))[..., None], tint, where[..., None] * 0.9)
        r.height = r.height + high * size * 0.9 * where
    return r


def overgrown(s, base, blade=4.0, soft=0.8):
    """base, with grass where the original is green."""
    where = green(s, soft)
    if where.max() < 0.3:
        return base
    plants = grass(s, blade, 0.34 if blade > 3 else 0.17)
    unit = min(s.scale, 8)
    # Tufts end blade by blade, not in a soft line.
    edge = smooth(0.38, 0.62, where + 0.045 * (plants.height - blur(plants.height, 2 * unit)) + 0.06 * noise(s.shape, s.seed + 31, 5 * unit, 0.5 * unit, 0.5))
    plants.height = plants.height + 1.0 * unit + 0.35 * blur(base.height, 1.5 * unit)
    return paste(base, plants, edge)


def bark(s, rough=0.9, depth=1.0):
    """Bark and shingles: plates with deep gaps, and fibers that run up and down in them."""
    k = s.scale
    unit = min(k, 8)
    color, relief = broken(s, 0.55, 1.8, 3, 0.9)
    fiber = noise(s.shape, s.seed + 1, 12 * unit, 0.18 * unit, 0.2, 0.0, 0.10)
    flakes = noise(s.shape, s.seed + 2, 5 * unit, 0.4 * unit, 0.7, 0.0, 0.35)
    step = np.tanh(3 * flakes)
    color = color * (1 + 0.09 * np.clip(fiber, -2, 2) + 0.07 * step)[..., None]
    height = (relief * 3.6 * depth + 0.13 * fiber + 0.3 * step) * unit
    return Result(same_light(s, color, 3), blur(height, 0.5), rough - 0.04 * step)


def planks(s, rough=0.62, depth=1.0, fine=1.0):
    """Sawn and worn wood: the grain of the original combed along its own way, finer grain in between, deep gaps."""
    k = s.scale
    unit = min(k, 8)
    fx, fy, joint = ways(s, 0.6, 2.0, "main")
    grain = np.stack([noise(s.shape, s.seed + 1, 0.9 * unit, 0.13 * unit, 0.0), noise(s.shape, s.seed + 2, 3.5 * unit, 0.5 * unit, 0.2)], -1)
    grain = streaks(grain, fx, fy, 3.9 * unit, 3)
    thin, wide = (np.clip(grain[..., i] / grain[..., i].std(), -2.5, 2.5) for i in (0, 1))
    exact = blur(s.exact(None, 4, 0.9, True)[0], 0.10 * k)
    soft = streaks(s.enlarged(0.35), fx, fy, 1.4 * k)
    soft = np.clip(soft + 0.8 * (soft - blur(soft, 0.7 * k)), 0.3 * soft, 1.2)
    color = mix(soft, exact, np.maximum(0.35, joint)[..., None])
    l = luma(color)
    far = np.maximum(blur(l, 5 * k), 0.03)
    relief = np.tanh(1.8 * (blur(l, 0.25 * k) - far) / far)
    gaps = smooth(0.25, 0.65, 1 - l / far)
    color = color * (1 + fine * (0.075 * thin + 0.06 * wide))[..., None]
    height = (relief * 1.0 - gaps * 1.8 + fine * (0.035 * thin + 0.07 * wide)) * unit * depth
    return Result(same_light(s, color, 3), blur(height, 0.5), rough + 0.05 * thin * fine + 0.2 * gaps)


def plaster(s, rough=0.92):
    """Clay and plaster on walls: trowel marks, fine cracks, and the stains of the original."""
    unit = min(s.scale, 8)
    color = mix(s.enlarged(1.0), blur(s.exact(None, 8, 1.2, True)[0], 0.3 * s.scale), 0.35)
    trowel = noise(s.shape, s.seed + 1, 22 * unit, 1.6 * unit, 1.0, 0.3, 0.8)
    grain = noise(s.shape, s.seed + 2, 1.6 * unit, 0.16 * unit, 0.1)
    cracks = veins(s.shape, s.seed + 3, 34 * unit, 0.07 * unit, 2 * unit, 0.5) * 0.8
    l = luma(color)
    far = np.maximum(blur(l, 6 * s.scale), 0.03)
    relief = np.tanh(1.6 * (l - far) / far)
    color = color * (1 + 0.035 * trowel + 0.03 * grain - 0.25 * cracks)[..., None]
    return Result(same_light(s, color, 3), (trowel * 0.28 + grain * 0.05 + relief * 0.7 - cracks * 0.4) * unit, rough + 0.03 * trowel)


def leaves(s, size=1.9, rough=0.6, slim=0.5):
    """Foliage that is too small in the original to show its leaves: real ones, where and in the colors it has them."""
    k = s.scale
    unit = k
    alpha = s.rgba[..., 3]
    solid = np.argwhere(alpha > 0.5)
    rng = np.random.default_rng(s.seed + 1)
    count = int(len(solid) * 2.6)
    at = solid[rng.integers(0, len(solid), count)] + rng.random((count, 2))
    y, x = (at[:, i].astype(np.float32) * unit for i in (0, 1))
    angle = (rng.normal(0.5 * np.pi, 1.0, count)).astype(np.float32)
    length = (size * unit * (0.7 + 0.6 * rng.random(count))).astype(np.float32)
    # Around its middle, so that the outline stays where it is.
    x, y = x - np.cos(angle) * length * 0.5, y - np.sin(angle) * length * 0.5
    width = (length * slim * (0.75 + 0.4 * rng.random(count)) * 0.62).astype(np.float32)
    bend = (rng.normal(0, 0.10, count) * length).astype(np.float32)
    who, far, side = scatter(s.shape, x, y, angle, length, width, bend, lambda t: np.sin(np.pi * t ** 0.75) ** 0.8, s.seed)
    hit = who >= 0
    middle = colors_at(s, x + np.cos(angle) * length * 0.5, y + np.sin(angle) * length * 0.5, 0.4)
    colors = middle * (0.78 + 0.42 * rng.random(count)).astype(np.float32)[:, None]
    depth = (np.arange(count) / count).astype(np.float32)
    rib = np.exp(-(side / 0.16) ** 2)
    veins_ = np.sin((far * 7 + np.abs(side) * 1.6) * 2 * np.pi)
    shade = (0.66 + 0.34 * depth[who]) * (1 + 0.13 * rib + 0.04 * veins_ + 0.08 * np.sign(side) * (1 - rib))
    color = np.where(hit[..., None], colors[who] * shade[..., None], s.enlarged(1.0))
    height = np.where(hit, depth[who] * 2.0 + (1 - np.abs(side)) * 0.5 - 0.2 * rib, 0) * 0.35 * unit
    r = Result(blur(color, 0.4), blur(height, 0.5), rough)
    if s.cut_out:
        r.alpha = np.clip(blur(hit.astype(np.float32), 0.5), 0, 1)
        r.own_outline = True
    return r


def sheet(s, rough=0.7, quick=False):
    """Plants one by one on a sheet: every leaf as it was, with exact outlines."""
    unit = min(s.scale, 8)
    color = mix(blur(s.exact(None, 2, 0.7, quick)[0], 0.12 * s.scale), s.enlarged(0.45), 0.35)
    l = luma(color)
    far = np.maximum(blur(l, 2.5 * s.scale), 0.04)
    fiber = noise(s.shape, s.seed + 1, 1.5 * unit, 0.16 * unit, 0.2)
    return Result(color * (1 + 0.03 * fiber)[..., None], np.tanh(1.5 * (l - far) / far) * 1.3 * unit, rough)


def straw(s, rough=0.8, across=False, wide=0.45):
    """Straw and thatch: stalks over each other, along the lines of the original."""
    k, n = s.scale, 16
    unit = min(k, 8)
    source = pad_source(s.rgba[..., :3], s.wraps, n)
    tx, ty, _, _ = flow(source, 0.6, 2.5)
    count = int(s.shape[0] * s.shape[1] / (9 * unit * wide * unit * 2) * 3.2)
    rng, x, y = places(s, count, 1)
    double = np.stack([tx * tx - ty * ty, 2 * tx * ty], -1)
    here = sample(blur(double, 1.0), x / k - 0.5 + n, y / k - 0.5 + n)
    angle = 0.5 * np.arctan2(here[:, 1], here[:, 0]) + rng.normal(0, 0.10, count)
    angle = (angle + np.pi * rng.integers(0, 2, count)).astype(np.float32)
    length = (9 * unit * (0.6 + 0.8 * rng.random(count))).astype(np.float32)
    x, y = x - np.cos(angle) * length / 2, y - np.sin(angle) * length / 2
    width = np.maximum(wide * unit * (0.6 + 0.5 * rng.random(count)), 0.9).astype(np.float32)
    who, far, side = scatter(s.shape, x, y, angle, length, width, (rng.normal(0, 0.03, count) * length).astype(np.float32),
                             lambda t: np.ones_like(t), s.seed)
    colors = colors_at(s, x + np.cos(angle) * length / 2, y + np.sin(angle) * length / 2, 0.5) * \
        (0.75 + 0.5 * rng.random(count)).astype(np.float32)[:, None]
    depth = (np.arange(count) / count).astype(np.float32)
    hit = who >= 0
    new = np.where(hit[..., None], colors[who] * ((0.66 + 0.34 * depth[who]) * (1 - 0.3 * side * side))[..., None], s.enlarged(1) * 0.5)
    height = np.where(hit, depth[who] * 1.6 + np.sqrt(np.maximum(1 - side * side, 0)) * 0.6, 0) * wide * unit
    return Result(same_light(s, blur(new, 0.4)), blur(height, 0.5), rough)


def glazed(s, rough=0.28):
    """Pottery: smooth, with the specks of its clay and glaze."""
    r = plain(s, rough)
    unit = min(s.scale, 8)
    specks = noise(s.shape, s.seed + 1, 4 * unit, 0.25 * unit, 0.5, 0.0, 1.8) + 0.6 * noise(s.shape, s.seed + 2, 1.2 * unit, 0.15 * unit, 0.2)
    l = s.rgba[..., :3]
    lively = np.clip(float(np.abs(luma(l) - blur(luma(l), 1)).mean()) * 0.8, 0.008, 0.035)
    r.color = np.clip(r.color * (1 + lively * specks)[..., None], 0, 1)
    r.rough = np.clip(r.rough + 0.04 * specks, 0.1, 0.9)
    return r


def plants(s):
    """A sheet of plants. Crowns and bushes, where the original only has specks, get real leaves."""
    r = sheet(s, 0.65, True)
    alpha = np.float32(s.rgba[..., 3] > 0.5)
    if not s.cut_out:
        return r
    wide = pad_source(alpha, s.wraps, 16)
    specks = blur(np.abs(wide - blur(wide, 1.2)), 3.5) / np.maximum(blur(wide, 3.5), 0.15)
    color = s.rgba[..., :3]
    living = blur(pad_source(np.float32(color[..., 1] > color[..., 0] * 0.97) * alpha, s.wraps, 16), 3) / np.maximum(blur(wide, 3), 0.1)
    crown = s.crop(enlarge(smooth(0.16, 0.24, specks) * smooth(0.5, 0.75, living), s.scale), 16)
    full = leaves(s, 1.5)
    outline = s.shape_of(s.rgba[..., 3])
    r = paste(r, full, smooth(0.4, 0.6, crown))
    r.alpha = mix(outline, full.alpha, smooth(0.4, 0.6, crown))
    r.own_outline = True
    return r


# Bushes and crowns between plants whose leaves the original does show, in pixels.
CROWNS = {
    "e_plantset": [(0, 78, 128, 163), (0, 192, 65, 235), (129, 165, 228, 236), (0, 236, 256, 256)],
    "c_uri_green0": [(64, 64, 128, 128)],
    "v_ki_kanban": [(0, 0, 63, 128)], "z_leaf": [(0, 0, 165, 256)], "f_leaf_s": [(0, 0, 82, 128)],
}


def herbs(s):
    r = sheet(s, 0.65, True)
    if s.cut_out and s.name.lower() in CROWNS:
        r.alpha = s.shape_of(s.rgba[..., 3])
        r.own_outline = True
        full = leaves(s, 1.5)
        for box in CROWNS[s.name.lower()]:
            where = inside(s, box)
            r = paste(r, full, where)
            r.alpha = mix(r.alpha, full.alpha, where)
    return r


def carved_wood(s):
    """Ornaments cut into wood, with moss in the grooves."""
    return carving(s, "stone", depth=1.3, rough=0.78, smallest=4, faint=0.8)


def gilt(s):
    """Carved stone with brass and gold let into it."""
    return carving(s, "stone", metal="mixed", depth=1.2, rough=0.5, smallest=4)


def old_gilt(s, reach=None):
    """The same after centuries in the woods: the brass keeps its outlines, the rest is plain rock again, with moss where
    the original is green. reach: how far from the lower left corner there is brass, in pixels of the original."""
    r = carving(s, "stone", metal="mixed", depth=1.2, rough=0.65, smallest=4)
    k = s.scale
    unit = min(k, 8)
    stone = cliff(s, 0.85, 0.8, 1.2)
    bare = 1 - smooth(0.15, 0.5, blur(r.metal, 0.4 * k))
    if reach is not None:
        x, y = grid(s.shape)
        bare = np.maximum(bare, smooth(reach, reach + 1, np.hypot(x, s.shape[0] - y) / k))
    if reach == 0:
        bare = bare * inside(s, (0, 0, 64, 64))  # not on the letters
    stone.height = stone.height - blur(stone.height, 12 * k) + blur(r.height, 1.5 * k)
    r = paste(r, stone, 0.85 * bare)
    plain = soil(s, 0.02, 0.3, 0.95, 1.2)
    blades = grass(s, 1.6, 0.3)
    plain.color = mix(plain.color, blades.color, 0.7)
    plain.height = blur(r.height, 2 * k) + plain.height * 0.5 + blades.height * 0.6 + 0.8 * unit
    where = green(s, 0.9) * bare
    return paste(r, plain, smooth(0.35, 0.65, where + 0.12 * noise(s.shape, s.seed + 31, 3 * unit, 0.3 * unit, 0.4) * bare))


def fine_lines(s):
    """Glowing lines that lie only a pixel apart, which outlines would melt together."""
    color = s.enlarged(0.33)
    top = max(float(np.percentile(luma(s.rgba[..., :3]), 99)), 0.05)
    sharp = smooth(0.24, 0.58, luma(color) / top)
    tint = s.rgba[..., :3].reshape(-1, 3)[np.argsort(luma(s.rgba[..., :3]).ravel())[-20:]].mean(0)
    r = Result(sharp[..., None] * tint, np.zeros(s.shape, np.float32), 0.6)
    if s.cut_out:
        r.alpha = smooth(0.24, 0.58, s.crop(enlarge(blur(pad_source(s.rgba[..., 3], s.wraps, 8), 0.33), s.scale), 8))
        r.own_outline = True
    return r


def inscription(s):
    """Weathered stone with small writing or faint rings cut into it: every stroke stays, however small or faint."""
    r = carving(s, "stone", depth=0.9, rough=0.65, smallest=1.5, faint=0.45)
    k = s.scale
    near = s.enlarged(0.5)
    l = luma(near)
    strokes = np.clip(l / np.maximum(blur(l, 2.5 * k), 0.03) - 1, -0.6, 0.6)
    r.color = np.clip(r.color * (1 + 0.55 * strokes)[..., None], 0, 1)
    r.height = r.height + 1.2 * min(k, 8) * np.clip(strokes, -0.5, 0.3)
    return r


def network(marks, k, wide):
    """Distance, in pixels of the original, to lines drawn through the pixels in marks. A line that is only as wide as a
    pixel has steps wherever it slants or bends, so its points move until it runs smoothly, half a pixel at most."""
    h, w = marks.shape
    spots = {(x, y): n for n, (y, x) in enumerate(zip(*np.nonzero(marks)))}
    links = []
    for (x, y), n in spots.items():
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            m = spots.get((x + dx, y + dy))
            if m is not None and not (dx and dy and ((x + dx, y) in spots or (x, y + dy) in spots)):
                links.append((n, m))
    start = np.float32([(x + 0.5, y + 0.5) for x, y in spots])
    place, links = start.copy(), np.array(links)
    count = np.bincount(links.ravel(), minlength=len(start))
    for _ in range(12):
        total = np.zeros_like(place)
        np.add.at(total, links[:, 0], place[links[:, 1]])
        np.add.at(total, links[:, 1], place[links[:, 0]])
        # Ends and crossings stay where they are.
        moved = np.where((count == 2)[:, None], mix(place, total / np.maximum(count, 1)[:, None], 0.6), place)
        off = moved - start
        place = start + off * np.minimum(1, 0.55 / np.maximum(np.hypot(off[:, 0], off[:, 1]), 1e-4))[:, None]
    away = np.full((h * k, w * k), 9.0, np.float32)
    lone = [(n, n) for n in np.nonzero(count == 0)[0]]
    for n, m in [*links, *lone]:
        (ax, ay), (bx, by) = place[n], place[m]
        x0, x1 = (int(np.clip(v * k, 0, w * k)) for v in (min(ax, bx) - wide, max(ax, bx) + wide))
        y0, y1 = (int(np.clip(v * k, 0, h * k)) for v in (min(ay, by) - wide, max(ay, by) + wide))
        y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        x, y = (x + 0.5) / k, (y + 0.5) / k
        along = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / max((bx - ax) ** 2 + (by - ay) ** 2, 1e-6), 0, 1)
        d = np.hypot(x - ax - along * (bx - ax), y - ay - along * (by - ay))
        away[y0:y1, x0:x1] = np.minimum(away[y0:y1, x0:x1], d)
    return away


def without_specks(marks, least):
    """Only groups of at least so many pixels that touch."""
    label = np.where(marks, np.arange(1, marks.size + 1).reshape(marks.shape), 0)
    for _ in range(sum(marks.shape)):
        around = np.pad(label, 1)
        most = np.max([around[1 + y:around.shape[0] - 1 + y, 1 + x:around.shape[1] - 1 + x] for y in (-1, 0, 1) for x in (-1, 0, 1)], 0)
        label, before = np.where(marks, most, 0), label
        if (label == before).all():
            break
    return marks & (np.bincount(label.ravel())[label] >= least)


def cut_lines(s, circles=()):
    """Even stone with dark lines a pixel wide cut into it: every line is traced, and has clean edges.
    circles: x, y, radius of those that the lines make."""
    l = luma(s.rgba[..., :3])
    ground = blur(np.maximum(pad_source(l, s.wraps, 16), np.median(l)), 6)[16:-16, 16:-16]
    deep = np.clip(1 - l / np.maximum(ground, 0.02), 0, 1)
    full = max(float(np.percentile(deep, 97)), 0.05)
    marks = without_specks(deep > 0.36 * full, 4)
    y, x = np.mgrid[:l.shape[0], :l.shape[1]] + 0.5
    for cx, cy, radius in circles:
        marks &= abs(np.hypot(x - cx, y - cy) - radius) > 0.72
    away = network(marks, s.scale, 1.5)
    x, y = grid(s.shape)
    for cx, cy, radius in circles:
        away = np.minimum(away, abs(np.hypot(x / s.scale - cx, y / s.scale - cy) - radius))
    lines = 1 - smooth(0.3, 0.46, away)
    r = plaster(s, 0.6)
    even = mix(s.rgba[..., :3], np.median(s.rgba[..., :3], (0, 1)), smooth(0.25, 0.5, deep / full)[..., None])
    even = np.stack([s.crop(enlarge(blur(pad_source(even[..., c], s.wraps, 16), 1.5), s.scale), 16) for c in range(3)], -1)
    r.color = np.clip(even * (r.color / np.maximum(blur(r.color, 3 * s.scale), 0.02)), 0, 1)
    r.color = r.color * (1 - min(full * 1.2, 0.8) * lines)[..., None]
    r.height = r.height * 0.5 - 2.2 * min(s.scale, 8) * lines
    return r


def pale_marble(s):
    """Polished slabs whose joints and inlays differ only a little: those stay sharp, with clouds and thin veins between."""
    unit = max(s.shape) / 2
    near = s.enlarged(0.35)
    color = mix(s.exact(None, 1.5, 0.3)[0], near, 0.45)
    clouds = noise(s.shape, s.seed + 1, unit, unit / 90, 1.1)
    thin = veins(s.shape, s.seed + 2, unit * 0.8, unit / 400, unit * 0.03, 0.6)
    l = luma(near)
    joints = np.clip(l / np.maximum(blur(l, 2.5 * s.scale), 0.03) - 1, -0.3, 0.3)
    color = color * (1 + 0.022 * clouds - 0.10 * thin)[..., None]
    return Result(np.clip(color, 0, 1), joints * 1.5 * s.px, np.clip(0.24 + 0.03 * clouds, 0.15, 0.4))


def rings(s):
    """The end of a sawn trunk. Its rings are drawn as lines, and it is cut smooth."""
    return carving(s, "stone", depth=0.5, rough=0.75, smallest=8, faint=0.7)


def stump(s):
    """A sawn trunk with its middle in the middle of the picture: a fine line for every year, and the cracks of the original."""
    h, w = s.shape
    k = s.scale
    x, y = grid(s.shape)
    u, v = (x / w * 2 - 1).astype(np.float32), (y / h * 2 - 1).astype(np.float32)
    far = np.hypot(u, v) * (1 + 0.03 * noise(s.shape, s.seed + 1, max(s.shape), max(s.shape) / 5, 1.0))
    rng = np.random.default_rng(s.seed + 2)
    half = max(s.rgba.shape[:2]) / 2
    years = np.zeros(s.shape, np.float32)
    for wide, strong in ((0.45, 0.5), (1.0, 0.8), (2.6, 0.6)):  # in pixels of the original
        line_ = rng.standard_normal(int(1.5 * half / wide) + 8)
        years += strong * np.interp(far * half / wide, np.arange(len(line_)), line_).astype(np.float32)
    color = s.enlarged(0.45)
    l = luma(color)
    around = np.maximum(blur(l, 1.6 * k), 0.03)
    cracks = np.clip((around - blur(l, 0.5 * k)) / around * 3.2, 0, 1)
    wood = 1 - green(s)
    color = mix(color, s.enlarged(1.1), 0.5)
    l = luma(color)
    color = color * (1 + 0.09 * years * wood - 0.28 * smooth(0.25, 0.8, cracks))[..., None]
    unit = min(k, 8)
    r = Result(np.clip(color, 0, 1), (0.16 * years * wood - 1.6 * smooth(0.2, 0.8, cracks)) * unit, 0.8)
    return overgrown(s, r, 2.5)


def ivory(s):
    return plain(s, 0.5)


def natural(s, base=cliff, blade=4.0):
    return overgrown(s, base(s), blade)


def wall_of_stones(s, rough=0.85):
    """Stones laid by people: each with its exact outline, worn faces, and deep joints."""
    unit = min(s.scale, 8)
    color, relief = broken(s, 0.5, smallest=5)
    face, pits = rock(s.shape, s.seed + 2, 12 * unit)
    dust = noise(s.shape, s.seed + 1, 1.6 * unit, 0.14 * unit, 0.15)
    color = color * (1 + 0.10 * np.clip(face, -1.5, 1.5) + 0.05 * dust - 0.2 * pits)[..., None]
    height = (relief * 3.0 + face * 0.45 + dust * 0.06) * unit
    return Result(same_light(s, color, 3), blur(height, 0.5), rough)


def kept(recipe, much=0.9, relief=1.2):
    """The same, but what it lost of the original's shapes comes back: faint bands, thin bricks, worn carvings. Soft,
    because there is no more to go by, and smoothed along its own lines, so that no steps come back with it."""
    def whole(s):
        r = recipe(s)
        k, n = s.scale, 16
        source = pad_source(s.rgba[..., :3], s.wraps, n)
        tx, ty, _, _ = flow(source, 0.6, 1.3)
        near = s.crop(enlarge(mix(source, along(source, tx, ty, 3, 0.7), 0.75), k), n)
        then, now = (luma(a) / np.maximum(blur(luma(a), 3.5 * k), 0.03) for a in (near, blur(r.color, 0.45 * k)))
        lost = np.clip(then - now, -0.6, 0.6)
        r.color = np.clip(r.color * (1 + much * lost)[..., None], 0, 1)
        r.height = r.height + relief * min(k, 8) * np.clip(lost, -0.5, 0.35)
        return r
    return whole


def loyal(recipe):
    """The same with an outline that stays within half a pixel of the original, for what is too small for smooth curves."""
    def whole(s):
        r = recipe(s)
        r.alpha = smooth(0.38, 0.62, s.crop(enlarge(blur(pad_source(s.rgba[..., 3], s.wraps, 8), 0.42), s.scale), 8))
        r.own_outline = True
        return r
    return whole


def toothed(teeth, *middles):
    """Large leaves with teeth along their edge and ribs. middles: x, y and size of each leaf, in pixels of the original."""
    def whole(s):
        r = kept(herbs, 1.0, 0.8)(s)
        x, y = grid(s.shape)
        x, y = (x + 0.5) / s.scale, (y + 0.5) / s.scale
        far = np.stack([np.hypot(x - mx, y - my) / size for mx, my, size in middles])
        mine = far.argmin(0)
        mx, my, size = (np.float32([m[i] for m in middles])[mine] for i in range(3))
        turn = np.arctan2(y - my, x - mx) / (2 * np.pi) * np.rint(teeth * size / max(m[2] for m in middles))
        turn = turn + 0.25 * noise(s.shape, s.seed + 7, 14 * s.scale, 5 * s.scale, 1.0)
        part = turn - np.floor(turn)
        # Each tooth rises slowly and drops at once, as on a real leaf.
        tooth = np.where(part < 0.72, part / 0.72, (1 - part) / 0.28) - 0.5
        alpha = s.crop(enlarge(blur(pad_source(s.rgba[..., 3], s.wraps, 8), 1.0), s.scale), 8)
        near = smooth(0.35, 0.7, far.min(0))  # not on the stalks
        r.alpha = smooth(0.47, 0.53, alpha + 0.24 * tooth * near)
        stalks = smooth(0.38, 0.62, s.crop(enlarge(blur(pad_source(s.rgba[..., 3], s.wraps, 8), 0.42), s.scale), 8))
        r.alpha = mix(r.alpha, stalks, smooth(1.0, 1.15, far.min(0)))
        r.own_outline = True
        return r
    return whole


def blossoms(s):
    """A bunch of flowers with red middles, each with its frill of thin petals."""
    c, k = s.rgba[..., :3], s.scale
    red = blur(np.clip((c[..., 0] - c[..., 1] * 1.9) * s.rgba[..., 3], 0, 1), 0.7)
    top = red.copy()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            top = np.maximum(top, np.roll(red, (dy, dx), (0, 1)))
    at = np.argwhere((red >= top) & (red > 0.16))
    rng = np.random.default_rng(s.seed + 3)
    at = at[np.argsort(-at[:, 0] + rng.normal(0, 6, len(at)))]
    n, petals = len(at), 46
    each_ = np.repeat(np.arange(n), petals)
    angle = np.tile(np.arange(petals) * 2.39996, n) + rng.normal(0, 0.12, n * petals)
    far_out = 1 - np.tile(np.arange(petals) / petals, n) * 0.55
    long = 9.2 * k * far_out * rng.uniform(0.86, 1.1, n * petals)
    y, x = ((at[each_, i] + 0.5) * k for i in (0, 1))
    f = lambda a: a.astype(np.float32)
    who, far, side = scatter(s.shape, f(x), f(y), f(angle), f(long), f(long * 0.13), f(rng.normal(0, 0.06, len(long)) * long),
                             lambda t: np.sin(np.pi * np.clip(t, 0, 1) ** 1.25 * 0.93) ** 0.6 + 0.05, s.seed + 4)
    hit = who >= 0
    tip = colors_at(s, f(x + np.cos(angle) * long * 0.7), f(y + np.sin(angle) * long * 0.7), 1.2)
    color = tip[who] * (0.66 + 0.44 * far - 0.16 * np.abs(side) + 0.10 * (far_out[who] < 0.75))[..., None]
    heart = colors_at(s, f(x), f(y), 0.5)
    color = mix(color, heart[who], smooth(0.30, 0.16, far * f(long)[who] / (9.2 * k))[..., None])
    r = Result(blur(np.where(hit[..., None], color, s.enlarged(1.0)).astype(np.float32), 0.4),
               blur(np.where(hit, 2 - far_out[who] + 0.4 * far, 0).astype(np.float32), 0.6) * 0.5 * k, 0.6)
    r.alpha = np.clip(blur(hit.astype(np.float32), 0.5), 0, 1)
    r.own_outline = True
    return r


def coral(s):
    """Coral: its shapes, and the fine pores all over it."""
    r = kept(plain, 0.9, 1.0)(s)
    unit = min(s.scale, 8)
    pores = np.clip(noise(s.shape, s.seed + 1, 3.5 * unit, 0.7 * unit, 0.5), -2, 2)
    r.color = np.clip(r.color * (1 + 0.10 * pores)[..., None], 0, 1)
    r.height = r.height + 0.11 * unit * pores
    r.rough = np.clip(np.float32(r.rough) + 0.3, 0.05, 1)
    return r


def bars(recipe, lines=(), shapes=()):
    """The same, cut out along straight bars instead: ax, ay, bx, by, width, in pixels of the original."""
    def whole(s):
        r = recipe(s)
        r.alpha = np.maximum.reduce([stroke(s, *line_) for line_ in lines] + [polygons(s, [shape]) for shape in shapes])
        r.own_outline = True
        return r
    return whole


def both_sides(wide, lines):
    return [line_ for ax, ay, bx, by, w in lines for line_ in ((ax, ay, bx, by, w), (wide - ax, ay, wide - bx, by, w))]


# ---- Hylian writing --------------------------------------------------------------------------------

def each(word, *boxes_):
    """Letters where the original has them: left, top, right and bottom of each in its pixels."""
    return list(zip(word, boxes_))


def line(words, left, top, right, bottom, gap=40):
    """Letters that share a line as wide as the one in the original."""
    total = sum(gap if c == " " else hylian_letters.width(c) for c in words)
    k, x, found = (right - left) / total, left, []
    for c in words:
        wide = (gap if c == " " else hylian_letters.width(c)) * k
        if c != " ":
            found.append((c, (x, top, x + wide, bottom)))
        x += wide
    return found


# What the signs of the game say. Each text: where the old letters are cleared away, whether they are darker than what they
# are on, the new ones, and whether the text runs upwards. Read with the help of zeldawiki.wiki, Hylian Language Translations.
WRITING = {
    "h_kanban07": [((11, 12, 118, 53), True, each("SHOP", (12.8, 16.5, 34.5, 51), (34.8, 13.5, 62, 47.5), (63, 16, 91.5, 47.5),
                                                  (93, 16, 115, 50.5)), False)],
    "h_kanbanall02": [((10, 20, 60, 53), False, each("BOMB", (11.3, 28.7, 20.5, 51.5), (22, 26.5, 33, 47.5), (33.8, 23, 46.8, 46),
                                                     (48, 21.5, 58.3, 43)), False)],
    "h_kanbans_hotel": [
        ((22, 80, 106, 112), True, each("HOTEL", (23.5, 84, 40, 109), (41, 83.5, 59.5, 109), (61, 83.5, 76, 109),
                                        (77, 84, 89, 109), (91, 84, 104.5, 109)), False),
        ((8, 15, 92, 34), False, each("HOTEL", (9, 17.5, 20.5, 31), (21, 17, 30, 31), (31, 17, 39, 31), (39.5, 17, 45.5, 31),
                                      (46, 17, 52, 31))
         + each("ORUDE", (53, 17, 61.5, 31), (62, 17, 69, 31), (69.5, 17, 76, 31), (76.8, 17, 83.3, 31), (84, 17, 90.5, 31)), False)],
    "l_bill": [((5, 10, 60, 24), True, each("EXTINCT", (7, 11.5, 13, 22.5), (14, 11.5, 22.5, 22), (23, 11.5, 29, 22.5), (29.5, 12, 33.5, 22),
                                            (35.5, 11.5, 44, 22.5), (45, 11.5, 51, 22.5), (52, 11.5, 58.5, 22.5)), False)],
    "c_a_hm_kanban": [((51, 2, 68, 127), True, line("THE APPROACH", 1, 53, 124, 66), True),
                      ((72, 5, 90, 113), True, line("TO A SHRINE", 17, 74, 120.5, 87.5), True),
                      ((93, 12, 110, 112), True, line("OF FOREST", 18.5, 95, 113.5, 108), True)],
    # Castle town
    "v_r00texset": [((18, 22, 112, 43), True, each("CELEEB", (19.7, 26, 36, 40.5), (36.5, 26, 50, 40.5), (50.5, 26, 61.5, 40.5),
                                                   (63, 26, 78, 40.5), (79, 26, 95, 40.5), (96.5, 25.5, 110.5, 40.5)), False),
                    ((214, 142, 232, 239), True, each("CELEEB", (216, 144.5, 230, 157), (216, 158.5, 230, 174), (216, 176, 230, 191.5),
                                                      (216, 193, 230, 206), (216, 207, 230, 220), (216, 221, 230, 237.5)), False),
                    ((141, 35, 158, 115), False, each("CAFE", (143, 37, 156, 50.5), (143, 53, 156, 71), (143, 75, 156, 93.5),
                                                      (143, 96, 156, 113.5)), False),
                    ((38, 82, 117, 102), False, each("CAFE", (39.5, 84, 54, 100), (56, 84, 72, 100), (77, 84, 94, 100),
                                                     (100, 84, 115, 100)), False)],
    "v_ki_kanban": [((67, 3, 88, 14), True, line("BAR", 68, 4, 87, 12.8), False), ((85, 15, 124, 29), True, line("TERMA", 86, 16.5, 123, 27.4), False)],
    "v_circus00": [((39, 26, 143, 56), False, line("STAR", 41, 28, 142, 53.5), False),
                   ((28, 60, 155, 90), False, line("CIRCUS", 29, 62.5, 153.5, 87.5), False)],
    "l_tent00": [((185, 72, 246, 94), True, line("STAR", 187, 74, 244, 92.5), False),
                 ((178, 96, 252, 116), True, line("CIRCUS", 179, 98, 250, 114.5), False)],
    "c_sa_kanban0": [((117, 30, 238, 47), True, line("WELCOME", 119, 31.5, 236, 45), False)],
    "i_rakkakanban": [((28, 37, 59, 51), True, line("RAKKA", 29, 39, 58, 49.8), False)],
    "h_kanbans": [((65, 34, 127, 51), True, line("WANTED", 66.5, 36, 126.5, 49), False),
                  ((5, 74, 83, 89), True, line("WELCOME", 6, 76, 82, 87.5), False),
                  ((5, 89, 50, 100), True, line("TO OLD", 7, 90.5, 48, 98.5), False),
                  ((5, 102, 70, 116), True, line("KAKARICO", 7, 104, 69, 114.5), False)],
    # The Sacred Grove: letters of brass, cut out.
    "c_sm_r0?mozi": [((0, 0, 128, 64), "cut", line("STONE", 5, 2, 58.5, 14.5) + line("STATUE", 65.5, 2, 125, 14.5)
                      + line("SANCTUARY", 19, 18.5, 108, 32) + line("MASTERSWORD", 3, 35, 125, 48.5) + line("COPY ROD", 25.5, 50.5, 104, 62.5),
                      False)],
    "c_sm_r0?mastadaiza": [((64.5, 8, 128, 24.4), "cut", line("MASTER", 65.5, 10, 129, 22.8), False),
                           ((64.5, 40, 128, 56), "cut", line("SWORD", 67.5, 42, 121.5, 54.2), False)],
}


def without_writing(s):
    """Takes the old letters off, and gives where the new ones go with the color they had."""
    found = []
    x, y = grid(s.rgba.shape[:2])
    signs = next((v for n, v in WRITING.items() if fnmatch.fnmatchcase(s.name.lower(), n)), ())
    for box_, dark, letters, upwards in signs:
        l = luma(s.rgba[..., :3])
        where = (x >= box_[0]) & (x < box_[2]) & (y >= box_[1]) & (y < box_[3])
        cut = None
        if dark == "cut":  # the picture has a hole around the letters
            solid = where & (s.rgba[..., 3] > 0.6)
            ink = s.rgba[solid][:, :3].mean(0) * 1.15
            s.rgba[where, :3] = ink
            s.rgba[where, 3] = 0
            cut = np.repeat(np.repeat(where, s.scale, 0), s.scale, 1)
        if cut is None:
            off = (l - blur(l, 7)) * (-1 if dark else 1)
            old = where & (off > 0.035)
            strong = where & (off > max(np.percentile(off[where], 88), 0.05))
            ink = np.median(s.rgba[strong][:, :3], 0)
            fill_in(s.rgba, where & (spread_out(np.float32(old)) > 0))
        mask = np.zeros(s.shape, np.float32)
        high = s.rgba.shape[0]
        for letter, (left, top, right, bottom) in letters:
            wide = hylian_letters.width(letter)
            # Capitals are 137 units high, and the margins on both sides of a letter are about 10.
            def place(p):
                a = left + (p[:, 0] - 8) * (right - left) / (wide - 16)
                b = bottom + (p[:, 1] - hylian_letters.LINE) * (bottom - top) / 137
                return (np.stack([b, high - a], 1) if upwards else np.stack([a, b], 1)) * s.scale
            mask = np.maximum(mask, hylian_letters.draw(letter, s.shape, place))
        # Brushed on, so a little bolder than in print.
        found.append((smooth(0.1, 0.4, blur(mask, 0.3 * s.scale)), ink, cut))
    return found


def write(s, r, letters):
    for mask, ink, cut in letters:
        if cut is not None:
            dome = blur(mask, 0.35 * s.scale)
            across, down = slopes(dome * 0.9 * s.scale, s.wraps)
            glint = np.clip(1 - 0.45 * across - 0.45 * down, 0.45, 1.5)  # the light the original has painted on them
            r.color = np.where(cut[..., None], np.clip(r.color * glint[..., None], 0, 1), r.color)
            r.height = np.where(cut, 2.5 * s.px * dome, r.height)
            r.metal, r.rough = np.where(cut, 0.8, r.metal), np.where(cut, 0.4, r.rough)
            continue
        # Paint that has worn where its ground shows through.
        worn_off = smooth(0.9, 1.9, noise(s.shape, s.seed + 21, 60 * s.px, 2 * s.px, 0.6))
        mask = mask * (1 - 0.5 * worn_off)
        l = luma(r.color)
        grain = np.clip(l / np.maximum(blur(l, 12 * s.px), 0.02), 0.6, 1.5)
        r.color = mix(r.color, ink * grain[..., None], 0.94 * mask[..., None])
        r.height = r.height + mask * 0.6 * s.px
        r.metal = r.metal * (1 - mask)
    return r


KINDS = {
    "braids": braids, "hand": hand, "skin": lambda s: skin(s, pore=0.3), "face": lambda s: eyelid(s, 0.3), "coat": coat, "cloth": cloth, "silk": silk, "stitched": stitched, "fine": lambda s: cloth(s, 0.8, 3.5), "leather": leather, "fur": fur,
    "hair": lambda s: hair(s, dark_gaps=False), "metal": worn_metal, "plate": lambda s: worn_metal(s, 0.34, 1.3), "plain": plain,
    "stone": lambda s: carving(s, "stone", depth=1.2, rough=0.55, smallest=5, faint=0.8),
    "planks": planks, "bark": bark, "plaster": plaster, "straw": straw, "grass": grass, "sheet": sheet, "stones": wall_of_stones,
    "marble": pale_marble,
}

# What is where on pictures with several materials, in 256ths of their width and height: first what the rest is.
PARTS = {
    "c_tuchikabe": ("plaster", [("planks", [(0, 222), (256, 222), (256, 256), (0, 256)])]),
    "c_uri_tuchikabe": ("plaster", [("planks", [(0, 222), (256, 222), (256, 256), (0, 256)])]),
    "c_isikabe": ("plaster", [("stones", [(0, 198), (256, 198), (256, 256), (0, 256)])]),
    "c_uri_tuti00": ("plaster", [("planks", [(0, 139), (256, 139), (256, 256), (0, 256)])]),
    "c_tana": ("planks", [("sheet", [(128, 142), (256, 142), (256, 256), (128, 256)])]),
    "c_uri_tana": ("planks", [("sheet", [(128, 142), (256, 142), (256, 256), (128, 256)])]),
    "c_umawara": ("bark", [("sheet", box(128, 0, 192, 256)), ("sheet", box(0, 80, 128, 105)), ("sheet", box(190, 70, 256, 95)),
                          ("sheet", box(0, 0, 256, 44))]),
    "c_shopkanban": ("planks", [("sheet", box(37, 140, 64, 228)), ("sheet", box(66, 56, 105, 228)), ("sheet", box(150, 50, 218, 230))]),
    "c_nawahasigo": ("planks", [("sheet", box(0, 0, 63, 256)), ("sheet", box(126, 24, 192, 62)), ("sheet", box(64, 190, 192, 240))]),
    "i_hasigo": ("planks", [("sheet", box(0, 24, 128, 62)), ("sheet", box(0, 190, 128, 240))]),
    "hs_body": ("coat", [
        ("cloth", [(0, 90), (10, 90), (30, 110), (42, 132), (69, 136), (70, 240), (52, 256), (0, 256)]),
        ("metal", [(0, 96), (18, 102), (28, 120), (33, 151), (54, 152), (54, 177), (48, 178), (48, 204), (55, 208), (55, 230), (0, 230)]),
        ("leather", [(122, 0), (198, 0), (198, 11), (178, 14), (165, 26), (131, 28)]),
        ("leather", [(200, 0), (256, 0), (256, 76), (200, 76)]), ("metal", [(187, 14), (200, 14), (200, 45), (187, 45)]),
        ("leather", [(133, 76), (166, 76), (166, 92), (133, 92)]), ("metal", [(237, 74), (256, 74), (256, 98), (237, 98)]),
        ("skin", [(122, 96), (148, 96), (150, 148), (132, 148), (122, 120)]),
        ("leather", [(127, 198), (153, 180), (158, 205), (155, 240), (74, 240), (74, 256), (172, 256), (172, 203), (240, 203),
                     (240, 197), (256, 197), (256, 256), (127, 256)]),
        ("metal", [(155, 212), (172, 212), (172, 256), (160, 250), (155, 235)]),
        ("cloth", [(172, 203), (240, 203), (240, 256), (172, 256)])]),
    "hs_hair*": ("hair", [("metal", [(0, 0), (70, 0), (70, 74), (0, 74)])]),
    "hs_tail*": ("hair", [("leather", [(0, 232), (256, 232), (256, 256), (0, 256)])]),
    "yelia_body*": ("stitched", [
        ("face", [(0, 0), (153, 0), (157, 50), (157, 88), (135, 98), (112, 160), (96, 160), (96, 138), (80, 138), (78, 86), (19, 86),
                  (19, 110), (0, 110)]),
        ("skin", [(195, 110), (256, 110), (256, 256), (195, 256)]), ("skin", [(154, 0), (217, 0), (217, 15), (154, 15)]),
        ("leather", [(156, 15), (217, 15), (217, 0), (256, 0), (256, 110), (156, 110)]),
        ("leather", [(136, 95), (154, 95), (154, 127), (136, 127)]), ("leather", [(179, 110), (199, 110), (199, 161), (179, 161)])]),
    "midona_body": ("plain", [("leather", [(0, 124), (47, 124), (47, 172), (0, 172)]), ("face", [(0, 178), (100, 190), (100, 256), (0, 256)])]),
}
PARTS["*zelda"] = PARTS["hzelda_2"] = ("silk", [
    ("metal", [(72, 0), (171, 0), (171, 84), (116, 50), (100, 40)]), ("metal", [(165, 0), (197, 0), (197, 50), (168, 40)]),
    ("metal", [(26, 16), (51, 16), (51, 54), (26, 54)]), ("metal", [(172, 54), (188, 64), (222, 54), (234, 70), (232, 98), (206, 105), (176, 96)]),
    ("metal", [(188, 51), (212, 51), (212, 61), (188, 61)]), ("metal", [(0, 155), (19, 155), (19, 198), (0, 198)]),
    ("metal", [(24, 134), (37, 134), (37, 155), (24, 155)]), ("metal", [(208, 220), (245, 240), (245, 256), (208, 256)]),
    ("metal", [(243, 48), (256, 48), (256, 86), (250, 86)]),
    ("hair", [(86, 140), (154, 140), (154, 200), (128, 208), (116, 227), (92, 208)]),
    ("hair", [(128, 205), (170, 196), (198, 206), (212, 256), (130, 256)]), ("plain", [(0, 197), (27, 197), (27, 256), (0, 256)]),
    ("metal", [(98, 222), (123, 222), (123, 253), (98, 253)]), ("metal", [(123, 214), (134, 210), (141, 256), (123, 256)]),
    ("face", [(27, 168), (70, 168), (88, 190), (96, 225), (115, 256), (27, 256)]),
    ("skin", [(197, 0), (256, 0), (256, 33), (197, 33)]), ("skin", [(155, 88), (175, 86), (190, 106), (186, 118), (170, 132), (155, 132)]),
    ("skin", [(237, 70), (256, 86), (256, 160), (240, 145), (220, 112), (212, 100), (236, 96)]), ("skin", [(191, 107), (218, 107), (218, 135), (191, 135)]),
    ("stitched", [(28.5, 159.5), (72, 159.5), (72, 169), (28.5, 169)]), ("hair", [(72, 159.5), (91, 159.5), (91, 169), (72, 169)]),
    ("metal", [(18, 159.5), (28.5, 159.5), (28.5, 169), (18, 169)]),
    ("leather", [(27, 0), (68, 0), (68, 54), (40, 54), (40, 46), (51, 36), (51, 16), (27, 16)]),
])

# The people of Ordon.
PARTS.update({
    "kolin_body:2": ("stitched", [("hair", box(0, 17, 128, 126)), ("face", box(0, 129, 191, 256))]),
    "kolin_body": ("stitched", [
        ("skin", box(0, 22, 120, 77)), ("skin", box(0, 80, 70, 146)), ("skin", box(112, 128, 134, 175)),
        ("hair", box(120, 19, 256, 89)), ("hair", box(70, 77, 117, 146)), ("hair", box(232, 193, 256, 256))]),
    "besu_body": ("stitched", [("hair", [(0, 100), (90, 100), (90, 92), (186, 92), (186, 196), (0, 196)])]),
    "moi_body": ("stitched", [
        ("hand", box(125, 0, 190, 64)), ("hand", box(132, 63, 184, 118)), ("hair", box(36, 107, 94, 180)), ("hair", box(97, 120, 159, 168))]),
    "uri_body": ("stitched", [("hair", box(0, 0, 92, 171)), ("hair", box(85, 26, 128, 70)), ("skin", box(86, 113, 130, 171))]),
    "len_body": ("stitched", [
        ("hair", box(170, 0, 256, 128)), ("hair", box(79, 0, 173, 37)), ("hair", box(101, 80, 188, 128)), ("leather", box(0, 0, 70, 256))]),
    "maro_body": ("stitched", [
        ("hair", box(3, 107, 69, 167)), ("hair", box(158, 105, 214, 189)), ("skin", box(0, 51, 69, 107)), ("skin", box(212, 109, 256, 189))]),
    "taro_body": ("stitched", [("hair", box(0, 54, 168, 145))]),
    "jaga_body": ("stitched", [("hand", box(89, 0, 177, 138))]),
    "hanjo_body": ("stitched", [("hair", box(68, 0, 180, 167)), ("hand", box(0, 0, 60, 47))]),
    "sera_body": ("stitched", [
        ("hair", box(0, 0, 128, 92)), ("hair", box(138, 90, 183, 134)), ("hair", box(207, 184, 256, 256)), ("hand", box(0, 93, 80, 202))]),
    "bou_body": ("stitched", [
        ("hand", box(191, 63, 256, 125)), ("hand", box(56, 107, 95, 168)), ("skin", box(58, 222, 109, 256)),
        ("metal", box(151, 63, 191, 123)), ("metal", box(172, 12, 227, 32))]),
    "ash_body": ("metal", [("stitched", box(0, 157, 116, 256)), ("cloth", box(134, 190, 256, 256)), ("cloth", box(0, 0, 50, 60))]),
    "ash_face": ("face", [("hair", [(0, 30), (60, 0), (256, 0), (256, 256), (203, 256), (196, 168), (123, 168), (116, 117), (51, 96), (0, 60)])]),
    "jaga_face": ("face", [("hair", box(79, 0, 198, 87)), ("hair", box(83, 87, 114, 134)), ("hair", box(0, 167, 177, 256))]),
    "bou_face": ("face", [("hair", box(196, 0, 256, 104))]),
    "maro_face": ("face", [("hair", box(0, 0, 66, 73))]),
    "uri_face": ("face", [
        ("stitched", box(142, 12, 256, 133)), ("hand", box(154, 170, 256, 256)), ("hand", box(0, 190, 62, 256))]),
    "besu_face": ("face", [("hand", box(187, 204, 256, 256))]),
    "len_face": ("face", [("hand", box(165, 75, 256, 156))]),
})
ORDON = ("bou", "uri", "taro", "maro", "besu", "kolin", "jaga", "hanjo", "sera", "len", "ash", "moi", "bous", "moin", "moir")

# And elsewhere: Telma, Shad, Auru, Luda, Barnes, the doctor, Falbi, Iza, Agitha, Impaz, Ganondorf.
PARTS.update({
    "the_body": ("stitched", [
        ("skin", box(0, 95, 142, 132)), ("skin", box(100, 37, 142, 100)), ("skin", box(133, 216, 163, 256)),
        ("skin", [(166, 62), (215, 62), (175, 77), (166, 77)]), ("braids", box(0, 0, 142, 127)),
        ("plain", box(116, 0, 142, 38)), ("plain", box(142, 0, 166, 75)),
        ("leather", box(138, 94, 256, 216)), ("leather", box(163, 200, 256, 256)),
        ("metal", box(86, 113, 135, 128)), ("metal", box(108, 92, 118, 104)), ("metal", box(120, 97, 134, 122)),
        ("metal", box(99, 0, 117, 37))]),
    "shad_body": ("stitched", [
        ("hair", box(0, 0, 87, 136)), ("hair", box(75, 124, 143, 218)), ("leather", box(181, 200, 256, 256)),
        ("metal", box(211, 0, 256, 98)), ("metal", box(185, 90, 218, 136))]),
    "shad_face": ("face", [("hand", box(139, 19, 241, 64)), ("stitched", box(192, 158, 256, 256))]),
    "raf_body": ("stitched", [("hair", box(169, 0, 256, 102))]),
    "raf_face": ("face", [("hair", box(143, 71, 226, 158)), ("hair", box(181, 143, 256, 241)), ("hair", box(15, 71, 117, 109))]),
    "lud_body": ("stitched", [("hair", box(30, 79, 113, 154)), ("leather", box(181, 75, 256, 233)), ("leather", box(83, 143, 169, 256))]),
    "lud_face": ("face", [("hand", box(154, 158, 256, 237)), ("stitched", [(0, 235), (162, 190), (162, 256), (0, 256)])]),
    "bans_body": ("cloth", [
        ("leather", box(0, 0, 101, 150)), ("skin", box(0, 180, 83, 232)), ("skin", box(101, 177, 200, 248)),
        ("hand", box(200, 165, 256, 226))]),
    "bans_face": ("face", [
        ("plain", [(128, 75), (180, 45), (256, 75), (256, 177), (139, 181), (128, 143), (90, 136)]),
        ("plain", box(15, 158, 72, 241)), ("stitched", box(203, 181, 256, 256))]),
    "doc_body": ("stitched", [
        ("hair", box(15, 60, 87, 117)), ("hair", box(117, 177, 203, 256)),
        ("hair", [(0, 0), (50, 0), (46, 14), (28, 20), (18, 42), (0, 45)]), ("plain", box(20, 21, 49, 62)),
        ("metal", box(90, 124, 155, 177))]),
    "doc_face": ("face", [("hand", box(169, 188, 256, 256))]),
    "raca_body": ("stitched", [
        ("skin", box(0, 0, 98, 75)), ("hand", box(0, 72, 101, 132)), ("skin", box(0, 128, 27, 150)), ("skin", box(56, 130, 110, 172)),
        ("skin", box(152, 0, 236, 70)), ("hand", box(155, 66, 210, 150))]),
    "raca_face": ("face", [("stitched", box(26, 0, 256, 68)), ("plain", box(26, 66, 256, 112))]),
    "hoz_body": ("stitched", [
        ("plain", box(0, 68, 109, 173)), ("plain", box(109, 64, 162, 256)), ("plain", box(26, 170, 94, 214)),
        ("leather", box(166, 86, 256, 256))]),
    "hoz_face": ("face", [("hand", box(181, 0, 256, 256))]),
    "ins_body": ("stitched", [("hair", box(0, 0, 150, 113)), ("plain", box(190, 0, 256, 143))]),
    "ins_face": ("face", [("stitched", box(109, 117, 256, 256))]),
    "impal_body": ("stitched", [("hand", box(135, 0, 256, 49))]),
    "impal_face": ("face", [("hair", [(83, 11), (188, 0), (256, 68), (256, 200), (173, 185), (139, 177), (113, 98)])]),
    "gnd_face": ("face", [
        ("hair", [(0, 38), (40, 38), (80, 46), (117, 66), (122, 80), (122, 145), (117, 165), (130, 190), (131, 228), (112, 238),
                 (60, 256), (0, 256), (0, 241), (45, 236), (80, 222), (92, 200), (86, 186), (96, 172), (95, 135), (93, 112), (100, 97),
                 (84, 84), (58, 76), (30, 68), (0, 68)]),
        ("hair", [(7, 132), (32, 124), (48, 100), (70, 90), (104, 84), (100, 97), (70, 108), (58, 124), (40, 138), (12, 143)]),
        ("hair", [(160, 118), (182, 116), (222, 138), (240, 145), (228, 160), (234, 175), (244, 190), (240, 205), (256, 215),
                 (256, 256), (136, 256), (134, 200), (136, 165), (144, 135)]),
        ("hair", [(113, 0), (145, 0), (165, 22), (225, 28), (250, 50), (240, 65), (165, 68), (128, 55)]),
        ("metal", box(0, 0, 47, 38)), ("metal", box(71, 26, 124, 68)), ("metal", box(120, 56, 151, 83)),
        ("metal", [(146, 0), (256, 0), (256, 34), (225, 28), (200, 38), (165, 22)]), ("metal", box(245, 122, 256, 212)),
        ("metal", box(102, 241, 133, 256))]),
    "gnd_body": ("metal", [("cloth", box(60, 207, 196, 256))]),
})
PEOPLE = ORDON + ("the", "shad", "raf", "lud", "bans", "doc", "raca", "hoz", "ins", "impal", "gnd")


def figure(s):
    """Characters, with their skin, clothes, leather and metal side by side on one picture."""
    for pattern, (rest, parts) in list(PARTS.items()) + [("*_face*", ("face", []))]:
        # Some come in two shapes. A number tells how many times as wide as high.
        pattern, _, wide = pattern.partition(":")
        if fnmatch.fnmatchcase(s.name.lower(), pattern) and (not wide or s.size[0] == int(wide) * s.size[1]):
            break
    else:
        # Nobody has looked at this one: skin is found by its color, and everything else is worn.
        r, where = cloth(s, 0.9, 4), looks_like_skin(s)
        return paste(r, eyelid(s, 0.3), where) if where.max() > 0.5 else r
    wide, high = s.size[0] / 256, s.size[1] / 256
    r = KINDS[rest](s)
    r.height, r.rough, r.metal = (a.copy() for a in (r.height, r.rough, r.metal))
    for kind, outline in parts:
        outline = [(x * wide, y * high) for x, y in outline]
        # Each material only where it is, or pictures with many of them take minutes.
        (x0, y0), (x1, y1) = (f(np.array(outline), 0) for f in (np.min, np.max))
        x0, y0 = max(int(x0) - 12, 0), max(int(y0) - 12, 0)
        x1, y1 = min(int(x1) + 13, s.size[0]), min(int(y1) + 13, s.size[1])
        small = KINDS[kind](s.part(x0, y0, x1, y1))
        where = area(s, [outline], 0.5)
        at = np.s_[y0 * s.scale:y1 * s.scale, x0 * s.scale:x1 * s.scale]
        under = Result(r.color[at], r.height[at], r.rough[at], r.metal[at])
        both = paste(under, small, where[at])
        r.color[at], r.height[at], r.rough[at], r.metal[at] = both.color, both.height, both.rough, both.metal
    for x, y, left in s.dots:
        r.color = r.color * (1 - (1 - left) * 0.8 * np.float32([0.75, 1.0, 1.1]) * dot(s, x, y, 0.62)[..., None])
    return r


# Cut out of sheets of metal and bent, so without sharp corners. And hair.
BENT = ("R_lv6stoppal*", "E_lv6_obj_swgate*", "l6_gold*", "R_goldami*", "Q_MaruMado*", "R_sindenwind*", "Q_saku*", "goma2_hair*",
        "al_hair*", "bl_hair*", "al_eye.*", "hs_hair*", "hs_tail*", "*_eye.*", "*zelda_eye*", "zelda", "hzelda*", "ml_tiara*", "ml_accessory*")
# Seen from close by for the size of the original.
LARGE = ("zelda", "hzelda", "hzelda_2", "midona_mask*", "al_upbody*", "bl_upbody*", "bl_lowbody*", "cs_boss*", "cs_obj_body*", "cs_body_line", "goma2_body*",
         # Ground and cliffs, stretched so far in the game that one pixel of the original is as wide as a hand.
         "M_kusa", "I_kusa", "I_Kusa2", "I_kusakabe*", "C_IwaKabe_*", "I_TuchiMichi", "C_tuchi*", "C_TuchiMichi*", "E_tuchi*",
         "F_BH_zimen01", "F_siba_s", "F_Turi_Kusa_mip6_256", "F_ho_kusa01", "H_Kusa", "F_z_kusa01", "I_Kusa_A", "I_Kusa_B", "F_h_hanayuka",
         "F_iz_kabe1[23]", "F_zo_kabeturu", "I_iwayama", "F_iz_kabe07", "F_zb_kabe06", "M_riverwall0*", "I_IwaKabe_A*", "I_tuchi",
         "F_Turi_Tuti_mip6_256", "A_Turi_Tuti_mip6_256", "H_field*", "H_TuchiKusa", "H_wall0*", "H_kake", "H_rock_wall03", "H_waterwall03", "H_road*")
TILES = {"vein": 0.42, "polish": 0.10, "keep": 0.45, "contrast": 1.15}

# First match wins. None leaves a texture alone: glows, masks, characters and what moves.
RECIPES = [
    # Link
    ("al_face*", face), ("al_ear*", skin), ("bl_skin*", skin), ("al_eyeball*", eyeball), ("al_eye.*", eyelid),
    ("al_hair*", hair), ("bl_hair*", hair),
    ("al_belt", strap), ("al_SHB*", wooden_shield),
    ("ml_belts*", magic_belts), ("ml_armor*", magic_armor), ("ml_boots*", magic_armor), ("ml_gauntlet*", magic_armor),
    ("ml_tiara*", magic_armor), ("ml_accessory*", magic_armor), ("ml_cap*", lambda s: cloth(s, 1.0)), ("ml_body*", magic_body),
    ("zl_face*", face), ("zl_helmet*", shell), ("zl_body*", zora_body), ("zl_*", hide),
    # Who else matters most
    ("hs_hair*", figure), ("hs_tail*", figure), ("yelia_hair", hair), ("*zelda_hair", KINDS["hair"]),
    ("*_hair_sp*", None), ("yelia_haira", None), ("*_eye_*", None), ("hs_eye", None), ("hs_eye.*", plain), ("midona_eye*", None),
    ("yelia_eyeball*", eyeball), ("*zelda_eyeball*", eyeball), ("yelia_eye.*", eyelid), ("*zelda_eye*", eyelid),
    ("hs_body", figure), ("yelia_body*", figure), ("zelda", figure), ("hzelda", figure), ("hzelda_2", figure),
    ("hz_sword*", worn_metal), ("midona_body", figure), ("midona_mask*", lambda s: KINDS["stone"](s)),
    ("midona_hair_ring*", lambda s: KINDS["stone"](s)), ("midona_hair", KINDS["hair"]),
    ("midona_hair_hand", KINDS["hair"]), ("midona_*", None),
    ("al_cap*", lambda s: cloth(s, 1.2)), ("al_upbody*", cloth), ("al_lowbody*", cloth),
    ("al_pants*", lambda s: cloth(s, 1.0, 4)), ("al_arm*", lambda s: cloth(s, 1.0, 4)), ("al_inner*", mail),
    ("al_boots*", leather), ("al_belts*", belts), ("al_gauntlet*", gauntlet), ("al_hand*", glove),
    ("al_SWgrip*", grip), ("al_pod*", scabbard), ("al_SHA*", shield),
    ("bl_upbody*", farm_top), ("bl_lowbody*", farm_lower), ("bl_handL*", triforce_hand), ("bl_hand*", skin),
    ("goma2_body*", armogohma),
    ("goma_eye*", iris),
    ("goma2_hair*", lambda s: fur(s, 0.4)),
    ("cs_boss_line", glowing_lines), ("cs_body_line", glowing_lines), ("cs_b_body_line", glowing_lines),
    ("cs_*mask*", None),
    ("cs_b_body", lambda s: carving(s, "stone", depth=1.2, rough=0.6, smallest=14, faint=1.3)),
    ("cs_*", lambda s: carving(s, "stone", depth=1.2, rough=0.6, smallest=40, faint=1.5)),
    ("bm6_body*", lambda s: carving(s, "stone", depth=1.2, rough=0.6, smallest=6)),
    ("tubo00*", blue_pot),
    ("tubo0*", lambda s: carving(s, "marble", depth=0.3, rough=0.3, smallest=6)),
    ("D_aotubo*", lambda s: carving(s, "marble", depth=0.4, rough=0.3, smallest=5)),
    ("Lv9_candl*", lambda s: carving(s, metal=1.0)),
    ("kusari*", None), ("T_lock*", lambda s: carving(s, metal=1.0, smallest=8)),
    ("D_bkey_lock*", lambda s: carving(s, "stone", metal="mixed", rough=0.45, smallest=8)),
    ("Q_saku*", lambda s: carving(s, metal=1.0)), ("R_sindenwind*", lambda s: carving(s, metal=1.0)),
    ("Q_MaruMado*", lambda s: carving(s, "stone", rough=0.6)),
    ("R_corrido*", lambda s: slabs(s, grid_of(2, 128), **TILES)),
    ("R_maintile*", main_floor),
    ("E_floorpatern*", floor_pattern),
    ("R_whitesquea*", lambda s: slabs(s, grid_of(2, 128), polish=0.34, vein=0.45, keep=0.5, tilt=0.3)),
    ("R_planewall*", lambda s: slabs(s, grid_of(2, 128), polish=0.45, vein=0.4, keep=0.5, tilt=0.3, joint=1.4, bevel=4,
                                     white_veins=True, dirt=(0.25, 0.26, 0.28))),
    ("R_churchwall*", church_wall),
    ("R_steps*", steps),
    ("Q_RengaWall*", old_wall),
    ("Q_BukimiTile*", lambda s: blocks(s, grid_of(2, 128), relief=0.25, rough=0.42, joint=3, bevel=5, keep=0.5,
                                       cracks=0.5, dirt=(0.17, 0.16, 0.14))),
    ("Q_RengaBroken*", rubble),
    ("R_cercle*", lambda s: carving(s, metal=1.0)),
    ("R_mableblack*", lambda s: carving(s, "marble", rough=0.18, flatten=0.35, smallest=14)),
    ("E_mable3*", lambda s: slabs(s, [(-s.size[0], -s.size[1], s.size[0] * 2, s.size[1] * 2)], polish=0.2, keep=0.6)),
    ("E_mable*", lambda s: carving(s, "marble", rough=0.2)),
    ("E_hsma*", None), ("L_hsma*", None),
    ("*line_mask*", None), ("*kira*", None), ("*glow*", None), ("light_*", None), ("moya_*", None), ("*_eye*", None),
    ("lv6_siro*", None), ("test*", None), ("noise*", None), ("R_warpbaseline", None), ("R_warpbellline", None),
    ("R_sekizoGeteline", None), ("P_white", None), ("Skz*", None), ("R_windoshadowal*", None), ("zl2*", None), ("doku*", None),
    ("R_goldline*", lambda s: carving(s, "marble", metal=scroll, rough=0.3)),
    ("R_sindenzelda*", lambda s: carving(s, "stone", metal=crest, smallest=60, drawn=crest_ground)),
    ("E_block03*", lambda s: slabs(s, [(0.5, 0.5, 63.5, 63), (0.5, 64, 63.5, 127.5)], polish=0.25, vein=0.9, keep=0.45, contrast=1.2,
                                   white_veins=True, joint=1.2, dirt=(0.12, 0.16, 0.15))),
    ("E_BrokenRengaWall*", broken_wall),
    ("Q_RengaShimi*", lambda s: carving(s, "stone", depth=0.1, rough=0.8, flatten=0.1)),
    ("E_lv6_kazari*", lambda s: carving(s, "stone", smallest=16)),
    ("R_linepole*", lambda s: carving(s, "stone", depth=1.2, drawn=rose)),
    ("R_releafwall2*", lambda s: carving(s, "stone", depth=3.0, drawn=pierced)),
    ("R_poledeco3*", lambda s: carving(s, "stone", depth=1.2, drawn=lunette)),
    ("R_kinbutigaku*", lambda s: carving(s, "marble", metal=plaque, depth=0.5, rough=0.3, flatten=0.12)),
    ("R_lv6door*", lambda s: carving(s, "stone", metal="mixed", rough=0.5)),
    ("R_lv6bossdoor*", lambda s: carving(s, "stone", metal="mixed", rough=0.5, smallest=14, faint=1.2)),
    ("R_sekizoGete*", lambda s: carving(s, "stone", metal="mixed", rough=0.5, glass=ball)),
    ("E_lv6r02_ramp*", lambda s: carving(s, metal=1.0)),
    ("R_warpb*", lambda s: carving(s, metal=1.0, depth=1.2)),
    ("R_lv6bota*", lambda s: carving(s, metal=1.0)),
    ("j_l7Gold*", lambda s: carving(s, metal=1.0, depth=0.1)),
    ("R_kinbuti*", lambda s: carving(s, metal="mixed")), ("R_tenbin*", lambda s: carving(s, metal="mixed")),
    ("R_lv6stop*", lambda s: carving(s, metal=1.0)), ("R_goldami*", lambda s: carving(s, metal=1.0)),
    ("l6_gold*", lambda s: carving(s, metal=1.0)), ("R_shatterhasira*", lambda s: carving(s, metal="mixed")),
    ("E_lv6_obj_swgate*", lambda s: carving(s, metal="mixed")), ("R_lv6lamp*", lambda s: carving(s, metal="mixed")),
    ("R_elevA00*", lambda s: carving(s, metal=elevator)), ("R_elev*", lambda s: carving(s, metal="mixed")), ("R_kirikae*", lambda s: carving(s, metal="mixed")),
    ("R_spinerline*", lambda s: carving(s, metal="mixed")), ("E_spinerline*", lambda s: carving(s, metal="mixed")),
    ("Q_Furiko*", lambda s: carving(s, metal=1.0)), ("Q_IronChain*", lambda s: carving(s, metal=1.0, smallest=40, faint=1.3)),
    ("R_releafwall", lambda s: carving(s, "stone", depth=1.5)),
    ("R_flowermar*", lambda s: carving(s, "marble", depth=1.4, rough=0.45)),
    ("R_*", lambda s: carving(s, "stone", depth=1.2)),
    ("E_*", lambda s: carving(s, "stone")),
    ("Q_*", lambda s: carving(s, "stone", depth=1.2, rough=0.72)),
]


# Ordon and what else is made of the same things.
NATURE = [
    # The ranch has a few textures whose names say little.
    ("M_kusa", meadow), ("I_kusa", meadow), ("I_Kusa2", meadow),
    ("I_Tuchi2", lambda s: natural(s, soil)), ("C_tuchi", lambda s: natural(s, soil, 2.2)), ("C_tuchi2", lambda s: natural(s, soil, 2.2)),
    ("C_tuchiwood", lambda s: natural(s, soil)), ("C_TuchiMichi*", lambda s: natural(s, soil, 2.2)), ("E_tuchi*", lambda s: natural(s, soil, 2.2)),
    ("C_GroundMoriWood", lambda s: natural(s, soil)), ("I_TuchiMichi", lambda s: natural(s, soil, 2.2)), ("I_hatake2", soil),
    ("I_mizusoko", lambda s: soil(s, 0.3, 0.6)), ("E_IzumiJimen", lambda s: soil(s, 0.06, 0.3)), ("V_suna_*", lambda s: soil(s, 0.02)),
    ("I_IwaKabe", natural), ("C_IwaKabe_*", lambda s: natural(s, cliff, 2.2)), ("I_iwaObj2", natural), ("I_kusakabe*", lambda s: natural(s, cliff, 2.2)), ("Z_kusakabe2", natural),
    ("E_iwa", natural), ("E_Rock", natural), ("I_rock128", natural), ("I_IshiKabe2", natural), ("E_Ishikabe", natural),
    ("E_MountainMiddle", natural), ("Z_MountainTop", natural), ("C_Zeppeki", lambda s: natural(s, lambda s: cliff(s, rugged=3.0))), ("M_WoodMoriWood_*", lambda s: natural(s, cliff, 2.5)),
    ("C_Ishiyuka", lambda s: natural(s, wall_of_stones, 2.5)), ("I_ishidatami2", lambda s: natural(s, wall_of_stones, 2.5)),
    ("C_Kichin", wall_of_stones), ("C_Uri_Kichin", wall_of_stones), ("H_fire", wall_of_stones), ("V_renga_*", wall_of_stones),
    ("I_KawaraYane*", wall_of_stones), ("C_Tyana", planks),
    ("I_miki3", bark), ("I_KokeWood", lambda s: natural(s, bark, 2.5)), ("I_SugiMiki", bark), ("C_Hashira", bark), ("C_kihasira", bark),
    ("C_umasaku", bark), ("C_dooruekazari", bark), ("C_koyasaku", bark), ("H_wood_hari_gara*", bark), ("H_wood_hibi", bark), ("H_fire_front", bark),
    ("V_hasira_*", bark), ("I_kihasira*", bark), ("I_SakuWood*", bark),
    ("C_wara", straw), ("C_wara3", straw), ("C_umawara", figure), ("C_wara4", straw), ("H_wara01", straw),
    ("I_woodtile2", planks), ("C_Kiyuka", planks), ("C_Kikabe", planks), ("C_Kihashira", planks), ("C_Kibako", planks), ("kibako", planks),
    ("I_Kibako", planks), ("C_yane", planks), ("I_yaneki", planks), ("I_kiwaku", planks), ("I_SonDoor", planks), ("M_SonDoor", planks),
    ("M_TDoor", planks), ("H_woodenwall*", planks), ("H_wood0*", planks), ("H_wood_Link", planks), ("H_wood_yuka*", planks), ("H_hashira", planks),
    ("H_shelf", planks), ("H_tansu*", planks), ("H_redmetal_lv01", planks), ("H_mirror", planks), ("V_kinoyuka_*", planks), ("V_ita_01", planks),
    ("C_Tana", figure), ("C_Uri_Tana", figure), ("C_shopkanban", figure),
    ("C_Tuchikabe", figure), ("C_Uri_Tuchikabe", figure), ("C_Uri_Tuti00", figure), ("C_isikabe", figure), ("C_isikabe2", plaster),
    ("H_WoodWall", plaster), ("H_tuchiwall", plaster), ("H_tuti_wall", plaster), ("V_kabe_07", wall_of_stones), ("V_kabe_mip", wall_of_stones), ("V_kabe_*", plaster),
    ("H_curtain", cloth), ("H_cloth*", cloth), ("H_carpets02", stitched), ("V_tapestry_*", stitched), ("V_yuka04", stitched), ("H_lace", cloth),
    ("C_Nuno", stitched), ("C_Uri_Nuno*", stitched), ("H_books", leather), ("H_kitchen_small", worn_metal),
    ("H_photo_all", plain), ("H_Komono00", plain), ("H_Sara", glazed), ("H_Tsubo02", glazed),
    ("H_Ttsubo", glazed), ("H_lamp", lambda s: plain(s, 0.4)), ("H_toaruyagi", plain),
    ("V_iroio_00", sheet), ("V_maruta_00", sheet), ("V_kazari_00", sheet), ("V_hirahira_00", sheet), ("V_hon_0*", plain), ("V_houchou_00", worn_metal),
    ("V_tuna_*", sheet), ("C_Komono", sheet), ("C_Uri_Komono", sheet), ("H_komono*", sheet), ("H_Zakka", sheet), ("H_rope", sheet),
    ("C_nawahasigo", figure), ("I_hasigo", figure), ("C_simenawaset2", sheet), ("I_simenawaset2", sheet), ("I_SakuNenrin", sheet), ("C_koyaesa", sheet),
    ("M_LeafMOriWood*", leaves), ("H_Leaf", leaves), ("C_Leaf02", leaves),
    ("I_KusanukiSet*", plants), ("C_KusaNuki_Ranpu", herbs), ("E_Mon", sheet), ("E_PlantSet", herbs), ("E_Sugi", plants), ("C_Shinyoujyu", plants),
    ("C_CrossTree", plants), ("C_Uri_Green0", herbs), ("Q_Ivy", herbs),
    # Faron Woods
    ("C_HM_Kusa02*", lambda s: natural(s, soil)), ("C_Kusa_A", grass), ("C_KusaKabe_A", lambda s: natural(s, soil)), ("C_a_HM_Kusa00", grass),
    ("C_a_HM_Kusa01", lambda s: natural(s, soil)), ("C_a_HM_Miti", lambda s: natural(s, soil)), ("C_a_HM_Tuti00", soil),
    ("C_a_HM_Kabe0*", lambda s: natural(s, soil)), ("C_HM_Tuti01*", lambda s: cliff(s, 0.95)),
    ("C_HM_Rock01", natural), ("C_a_HM_Mountain", natural), ("C_a_HM_Rock00", natural), ("U_isi", natural), ("sita_iwa_*", wall_of_stones),
    ("C_a_HM_Wood0*", lambda s: natural(s, bark, 2.5)), ("C_woodskin", bark), ("Sjuhi00", bark), ("Skikoke", bark), ("Q_Eda_InnerSkin*", bark),
    ("C_HM_Eda00", bark), ("C_HM_Nenrin*", planks), ("Q_kirikabu256", planks), ("C_a_HM_Kiita*", planks), ("C_KKoyaDoor", planks),
    ("C_SM_Gake*", lambda s: straw(s, 0.85)), ("C_a_HM_Leaf000", leaves), ("C_a_HM_Kikabe", leaves), ("C_a_HM_Kilow", leaves),
    ("C_a_HM_Sida", herbs), ("C_a_HM_Iriguchi", herbs), ("C_koyojyu4", plants), ("Q_Leaf2", herbs), ("C_a_HM_Kanban", sheet),
    ("C_HM_Rupy", sheet), ("C_HM_Tubo", plain), ("C_a_HM_Cloth00", cloth), ("C_a_HM_Kidanmen00", plaster), ("C_a_chimney3", worn_metal),
    ("C_DunYuka", lambda s: carving(s, "stone", depth=1.3, rough=0.8, smallest=6)),
    ("Q_kibori_*", lambda s: carving(s, "stone", depth=1.3, rough=0.7, smallest=4)),
    ("cs_f_wall_field", lambda s: carving(s, "stone", depth=1.3, rough=0.7, smallest=6)),
    # Forest Temple
    *[(name, lambda s: natural(s, soil)) for name in """K_miti02 Kkoke02 S_minasoko00 R_Ground R_GroundMark R_koke03
      Skoke00 Q_koke_Lv1_r03 F_tuti F11_tuti S_kuasti00 R_ground_r22 Q_Moss_* R_deepground Z_Ground
      Z_GroundMark""".split()],
    *[(name, lambda s: natural(s, bark, 2.5)) for name in """K_wood_FI* F11_kabe0* F09_kabe01 Q_WallUnder_*
      Q_WoodSkin_* Q_ceil_crack R_WoodInWall R_WoodSkin02 R_woodskin R_kokeki02 Q_WoodnWal* Q_WoodnWall*
      S_WoodInWall_0422 S_WoodSkin_* F_wood_s01 F11_Skins F_ita02 F19_kabe01 F19_wood_s01 R_Bossw R_Bwoodnew12
      R_turuwood Q_Godtree_* Q_Wall_?T Q_Wall_?K Z_Hole Z_WoodInWall* Z_WoodSkin R_minipole12 Q_tenjou_Lv1_r03
      Q_WoodWaku_*""".split()],
    *[(name, lambda s: natural(s, planks, 2.0)) for name in """K_kabe00 Khasirat00 R_mart0* Q_plank_R01 S_Fita00*
      S_ita02 S_ita01_0422 F09_ita0* Q_WoodBaum_R05 F_ki0* Q_board_* r_rope02 Q_nenrinwaku""".split()],
    *[(name, carved_wood) for name in """K_tyuka00 Kkirik00 S_moyou0* Q_Gate01 Q_Gate_* Q_moyou01 Q_kibori R_moyoucha
      F_moyou0* F_obi01 Q_MotifWood_* F11_yuka01 khasi00""".split()],
    *[(name, rings) for name in """F_r14kabu02 R_kirikabusmall R_kinoko
      R_kosikakeurah12 F_r19_musi F_yane""".split()],
    *[(name, stump) for name in "R00_kabus Q_Wood_Danmen_E05 F11_kabu02 Q_Woodnenrin_R01 Q_Nenrin_*".split()],
    *[(name, natural) for name in """r_insidewall22 Q_rock00""".split()],
    *[(name, wall_of_stones) for name in """R_outsidewall22""".split()],
    *[(name, herbs) for name in """F_leaf_s Z_leaf F_r11leaf F19_ha F19_ha02 S_rootleaf Q_flower_mini_biolet
      R_deadtuta""".split()],
    *[(name, sheet) for name in """Krope01 Srope_al Q_Rope_* R_doorstop esyoku02 mori_door00""".split()],
    *[(name, plaster) for name in """F_19kino""".split()],
    *[(name, worn_metal) for name in """doorn00""".split()],
    # Kakariko, its graveyard, Death Mountain
        *[(name, KINDS["stone"]) for name in """D_Haka_back E_suimon02 Q_tegata R_doorbori_lv208 R_katiboshi L_bomb
      H_gara H_hasira""".split()],
        *[(name, plaster) for name in """D_stairs001 D_wall00* H_Church01 H_iou01 house_test03 H_hekiga
      H_kazari02""".split()],
        *[(name, sheet) for name in """D_stairs002 D_wood001 H_Kanbans_hotel H_church_entrance01 H_door0* H_etc
      H_etc_* H_kanban07 H_kanbanall02 H_rope I_sakuTessen L_RiderGate01 L_bill D_gomi2 U_gomi J_huti01
      D_wood004""".split()],
        *[(name, stitched) for name in """D_tapestry* U_cloth_* kolin_bed V_nuno*""".split()],
        *[(name, carved_wood) for name in """D_wood002 H_Kanban""".split()],
        *[(name, wall_of_stones) for name in """E_spkaidan03 H_GroundRenga H_house02 H_tsutikabe H_yane06 U_sita
      U_gata04 V_block_00""".split()],
        *[(name, lambda s: natural(s, soil)) for name in """H_Koke C_woodsita R_dohyofloor D_wood005""".split()],
        *[(name, leaves) for name in """H_Leaf M_KiKabeMori""".split()],
        *[(name, herbs) for name in """H_grass0* I_tuta""".split()],
        *[(name, plants) for name in """I_PlantSet I_TreeEdaLeaf*""".split()],
        *[(name, natural) for name in """D_floor001 H_Rock H_rock_ue01 H_yuka I_rengaKoware D_isi""".split()],
        *[(name, lambda s: natural(s, bark, 2.5)) for name in """H_hibi_mipmap I_Wood02""".split()],
        *[(name, planks) for name in """H_bomb H_bomb_2 H_itabari H_kikabe H_wood02 H_woodwithrope01 Q_Nuno
      R_hasira_01 Z_Lv2wood00 I_woodtile3 U_hariita_* H_wood V_ki_kabe_00 V_wood_0* wood_00_1 D_wood003""".split()],
        *[(name, worn_metal) for name in """D_Shokudai0* U_tetu_03 kanaami kusari sara""".split()],
        *[(name, iron) for name in """E_iron E_scoop H_Iron H_tetsugoshi Q_Kacchuu Q_chain_alpha R_iron
      R_planemetal_lv200 R_redmetal_* handle E_redmetal_* U_sabi01 D_sabi01 D_tetu_01 U_chimney H_tetsu Q_pipe_*
      V_tetu_01 U_tetu_01""".split()],
        *[(name, cloth) for name in """Q_fundosi R_goronsuitu tuna_01 U_rope V_asa_00 V_himo""".split()],
        ("U_book_0*", leather),
        *[(name, plain) for name in """U_maruta V_tizu_00 U_bom U_oil""".split()],
        *[(name, inscription) for name in """I_hakaJyokyuMoji I_hakaKakyu* I_hakaishi D_haka_shita""".split()],
        *[(name, canyon) for name in """H_kake H_rock_wall03 H_wall0* H_waterwall03 H_renga01""".split()],
        *[(name, dry_ground) for name in """H_TuchiKusa H_field0* H_road0*""".split()],
    # Goron Mines
        *[(name, iron) for name in """Q_PipeSilver Q_Pipecopper R_amiLv2R17 R_pipewaku Z_Lv2_IronPlate Z_Lv2_RedMetal
      Q_Maglift_Tekkotsu Q_Moyou Q_Wire0* E_pipe_* Z_iron Z_Wire01 E_bmshole E_kazari Z_ami L_doorstop""".split()],
        *[(name, KINDS["stone"]) for name in """Z_Lv2_aroundswith Z_Lv2_doorhori E_magnetome R_aroundswith
      R_floormizo_Lv250 Z_Boss_mark Z_Lv2gatepole Q_HandPrint""".split()],
        *[(name, natural) for name in """Q_RockWall* R_kezureiwa* Z_Lv2_funkawall Z_Lv2_rockwall Q_RockGround0*
      R_RockGround01 R_funkawall E_kezureiwahada Z_Lv2Ground00 Z_Lv2ground Z_Lv2tenjou Z_RockGround02 Z_RockWall01
      E_GroundGoron* Q_GroundGoron* E_RockGround* E_redwalll128 R_redwalllv200 R_floorlv200 Q_RockBig R_RockWall_lv250
      P_floor01 P_wall02""".split()],
        *[(name, wall_of_stones) for name in """Z_Lv2_gatestone Q_WhiteWall* E_RockWall03 E_RockWall128
      R_bossfloor_Lv250 R_whitewall_Lv250 P_magneFloor""".split()],
        *[(name, planks) for name in """E_Box E_plank_* S_plank_r03""".split()],
        *[(name, sheet) for name in """R_wallhori_Lv250 Q_Wallfigure Q_Wani R_wallkake_Lv250""".split()],
        ("Q_IroNuno", cloth),
        ("Q_MoyouHashira", stitched),
        ("F_magne03_02", plain),
        *[(name, None) for name in """R_lava* suisyou* cloud_32* BxWoodFall*""".split()],
        *[(name, inscription) for name in """Q_souti Z_souti""".split()],
        ("Q_ishimoyou", natural),
        ("R_Marb", lambda s: slabs(s, [(-s.size[0], -s.size[1], s.size[0] * 2, s.size[1] * 2)], polish=0.2, keep=0.6)),
    # Hyrule Field, Lake Hylia, the desert, the snow and the hidden village
        *[(name, leaves) for name in """A_Turi_Tree_Leaf C_BH_ha00 F_Turi_Enkei_Tree_Color* A_Turi_Enkei_Tree*
      I_KusaGrp""".split()],
        *[(name, plants) for name in """F_h_ki I_SnowKiPera I_TreeLeaf I_snowKikabe I_koyojyu4 I_Kareki""".split()],
        *[(name, lambda s: natural(s, soil)) for name in """A_Turi_Tuti_mip6_256 C_BH_zimen00 F_Turi_Tuti_mip6_256
      F_iz_kabe08 F_tuti01 F_lake_zimen01 H_field H_road I_H_road* I_tuchi I_tuchi128 douro1 I_TuchiMichi_*
      I_mizusoko_A I_Jari_B I_tuchikabe I_sabaku32 F_sabaku F_z_tuti02 F_z_fujitubo""".split()],
        *[(name, meadow) for name in """F_BH_zimen01 F_siba_s F_Turi_Kusa_mip6_256 F_ho_kusa01 H_Kusa F_z_kusa01
      I_Kusa_A I_Kusa_B""".split()],
        *[(name, flowers) for name in """F_h_hanayuka F_iz_kabe12 F_iz_kabe13 F_zo_kabeturu""".split()],
        *[(name, lambda s: natural(s, canyon)) for name in """C_HZ_kabe01 F_Turi_Gake F_turikabe01 F_h_gake0* F_iz_kabe07 F_iz_kabe10
      F_tu_gakeiwa01 F_z_kabe03 F_z_soko01 F_zb_kabe04 F_zb_kabe06 I_DethMtn* I_HookIwa* I_IwaKusa_B I_iwayama*
      V_Iwakabe F_iz_kabe03 F_iz_kabe09 F_iz_kabe11 M_z_kabe05 I_C_MitiRock* I_C_a_HM_Mountain I_far_KakarikoGake
      I_KusaRengaKoware I_BkIwaKoware I_F_iz_kabe07* I_IsekiKoware64 I_IwaKabe_A* I_iwakusa I_RengaMichi m_riverwall0*
      Z_kabe F_z_sirokabe01 F_z_sirokabe02 F_z_sirokabe03 F_z_sirokabe05 F_z_sagoiwa01 Map Z_Gareki""".split()],
        *[(name, KINDS["stone"]) for name in """F_IsekiRelieaf F_z_ana01 F_z_bou01 F_z_kabe05b F_z_moyou01 F_z_sango0*
      F_z_sirokabe04 F_zb_moyou Izumi_Gate00 F_hebi00 F_iz_kabe06 F_iz_ki_ F_z_kabe04 F_z_suji02 M_z_kaseki_*
      R_monsyou I_SekizoDai I_KaidanKabe64 I_Isibasi_Relief I_Rail I_IsekiRelieaf* I_IsekiParts* I_ArchRelief
      I_IshiSaku I_V_Kabe_04 L_door_shutter_00 S_BossDoor01 I_isekihasira I_IwaRail I_Z_jyoumon_01
      I_Suimon""".split()],
        *[(name, carved_wood) for name in """F_tu_ita02 F_iz_ki01 F_iz_dan01 I_F_iz_dan01 I_F_iz_ki01_32 F_tu_uo01*
      C_BH_Wood_0* F_ne_Wood_00 Z_Door04""".split()],
        *[(name, wall_of_stones) for name in """F_IsekiBlock F_L_Rakka_dummy F_h_yane01* H_yane I_Ishidatami
      I_Z_BajouBroken I_Z_GateWall02 L_Rakka01 L_rakka03 MJ_BlockGround M_IsekiRenga Z_BridgeBase kaidan Z_blackwall
      Z_isiblock0* Z_lv5Roof_sita I_Kaidan2 I_MachiRoad64 I_WhiteRenga128 I_Isibasi_Isidan I_Isibasi_Renga
      I_IsekiBlock64 I_IsekiRenga* I_M_L_Rakka_dummy* I_SiroYuka I_TileStone I_grayrenga M_biridgwall_a R_yasikiroof
      V_WallSet02 I_S_WallSet01_64 I_S_GateKawaraA R_gorstwall I_S_HasiraSet3""".split()],
        ("I_KusaRenga", lambda s: natural(s, wall_of_stones, 2.5)),
        *[(name, planks) for name in """C_HZ_ki00 F_iz_ita01 F_koya_ki01 C_BN_ki00 F_HZ_ki00 kakoi_white mokuzai3
      H_dai H_WesternDoor H_window_half I_Turibashi I_Saku_B I_r03_hasi I_Saku_tuchi I_machihanebasi S_HasiraSet
      S_HouseRoof01 C_HZ_door F_tu_doa01 L_DoorL0 I_TobyHouse""".split()],
        ("F_Turi_Ita*", lambda s: natural(s, planks, 2.0)),
        *[(name, lambda s: natural(s, bark, 2.5)) for name in """F_Turi_Tree_Miki F_hi_kihada01 F_tu_kihada01
      I_MikiWin Z_Umasaku01 F19_Skins*""".split()],
        *[(name, straw) for name in """C_HZ_yane0* F_turi_yane01""".split()],
        *[(name, sheet) for name in """C_BH_saku00 C_HZ_kazari00 F_BH_Nawa_s* F_hi_saku01 F_iz_himo01 I_F_iz_himo01
      F_turi_waku01 F_hozu_uo02 H_Kanbans H_Yogore H_nuke_etc H_window I_HookMato M_IsekiParts M_hasi_s01 I_rope
      Z_stendgrass Z_yasikiwindow I_Machi_* I_TetsugosiMoyoA L_castle_all LowCastle* castle_all I_Siromae
      I_RakkaKanban I_L_TakaraDai128 I_S_Rope I_V_ObjTexSet128 V_ObjTexSet I_JyomonSet2 I_Enkei S_goods02s Z_kousi
      I_snowMtnEnkei I_yukiyama F_z_ami01 H_kazari""".split()],
        *[(name, stitched) for name in """C_HZ_moyo00 C_BN_hasira00""".split()],
        *[(name, herbs) for name in """F_tu_leaf01 F11_ha F_iz_tuta_m V_Tuta I_kusaset I_sida I_SitaHana""".split()],
        ("tento", cloth),
        ("H_books01", leather),
        *[(name, plain) for name in """H_shouzouga_all Z_Umasaku02 F_etc_ha08""".split()],
        *[(name, snow) for name in """D_snow_low64 I_snow V_snow_00""".split()],
        *[(name, ice) for name in """V_Ice03b V_turara""".split()],
        *[(name, iron) for name in """I_chain I_ChainC Q_Iron_Decoflame L_RiderGate I_TetsugosiYari I_Saku_A V_iron
      ZR_yasikidoor Z_kousi3""".split()],
    # Castle town, the Sacred Grove, and the houses there
        *[(name, wall_of_stones) for name in """A_SuisoDai F_turi_yuka02 S_HouseFKawara02 V_IshiDatami0* V_Kabe05
      V_R00Ishidatami V_R00Wall V_R00road V_Roof00 V_Slat0* V_WallSet01 S_GateKawaraA S_Ishidatami02s V_R00Kabe00
      Z_Floor_0 I_WhiteRenga Z_GateWall02 Z_GFloor D_jimen V_Hunsui_00 V_20s V_Yuka V_Yuka00 Z_GWall01 V_KuzureWall
      Z_GRoad0* F_u_yuka01 S_WallSet01 Ok_tairu1 tairu_ware C_SM_R02kabe00""".split()],
        ("C_SM_R01kabe00", lambda s: natural(s, wall_of_stones, 2.5)),
        *[(name, meadow) for name in """F_Turi_Kusa_128 V_Kusa""".split()],
        *[(name, lambda s: natural(s, soil)) for name in """F_Turi_Tuti_128 V_R00Tuchi V_Tuchi2 C_SM_Tuti00 D_koke
      H_hokori Ok_jimenn_ware V_Kuzure V_Kusa_A Z_hedoro Z_GesuiSoko""".split()],
        *[(name, natural) for name in """F_Turi_Gake256 F_gake01 V_IwaKabe_A V_Kabekoke* C_SM_Iwa00 C_SM_R01koware
      V_yukiyama""".split()],
        *[(name, leaves) for name in """C_SM_Kabe00 C_SM_Kiyane00 C_SM_Zimen0* C_SM_Iwa01 Ok_jimenn_ochiba Ok_tuta
      V_Enkei""".split()],
        *[(name, plants) for name in """V_R00kiUekomi00 V_ki_Uekomi00 I_crosstree I_koyojyu2""".split()],
        *[(name, herbs) for name in """V_ki_Kanban F_etc_ha03 C_SM_Ha01 C_SM_Tuta00 V_Kusa00 Ok_happa*""".split()],
        *[(name, lambda s: natural(s, bark, 2.5)) for name in """F_hasira C_SM_Wood00 C_wood C_SM_Kabe01 Ok_ki3
      V_R00Miki""".split()],
        ("C_SM_Turu00", carved_wood),
        ("C_SM_Nenrin00", rings),
        *[(name, KINDS["stone"]) for name in """F_kabe_s3tc_128 F_se_kabe02 F_se_kabe04 F_se_kabe05 F_se_obi01
      F_Hashira05 V_Arch V_Arch00 V_WakuArch V_Hashira* C_SM_R01kabe01 C_SM_R0?line C_SM_R0?releafwall C_SM_R02kabe01
      V_TetuKazari cs_f_wall_LV6 Ok_hashira_pink Ok_kaidann Ok_mado_kubi D_GateWall02 D_kabeshita S_HasiraSet2
      D_TenboDOOR Z_GWaku Z_Ge_Fence00 Hunsui00 Hunsui_Low00 Ok_madoaku_hashira""".split()],
        ("C_SM_R01hiral", old_gilt), ("C_SM_R01flowe", lambda s: natural(s, inscription, 1.6)),
        ("C_SM_R01SekiTile", lambda s: old_gilt(s, 105)), ("C_SM_R01mastadaiza", lambda s: old_gilt(s, 0)),
        *[(name, gilt) for name in """C_SM_R0?SekiTile C_SM_R02TriTile C_SM_R0?hiral C_SM_R0?mastadaiza
      C_SM_R0?tesuri00 C_SM_R0?flowe""".split()],
        *[(name, lambda s: KINDS["marble"](s)) for name in """C_SM_R02yuka0* C_SM_R0?daiza
      Ok_mado_hashira3""".split()],
        *[(name, sheet) for name in """F_HashiraShita00 F_turi_e01 F_u__Tana01 H_kantera H_chair Hunsui01 Hunsui_Low01
      L_gaito R00Tent V_R00TexSet V_SakuRope V_castle0* F_u_buhin01 F_u_himo01 F_u_kazari01 F_u_kinoko01
      C_SM_R02mado0* C_SM_R02mado C_SM_R02mozi D_Simi D_objects L_tent00 S_Rope V_Circus00 V_JyomonSet C_kinoko
      Ok_hyouhonn Ok_sten_yane_mado02 S_goods D_iriguchi V_kanban00 V_R0?TexSet D_hashira D_kaiga D_komono D_nukimono
      D_tendon O_Box? PouBoxB table C_Sa_Nuno0 C_Sa_kanban0 C_Sa_zimen1 D_tukue D_Kabe Ok_mushikago2""".split()],
        *[(name, stitched) for name in """F_se_kabe03 F_se_yuka01 F_turi_yuka01 F_u_jyutan01 F_u_nuno0* D_jutan
      Ok_jyuutann* Ok_tennjyoununo V_Tapestry00 Ok_kabegami_midori D_isu""".split()],
        *[(name, cloth) for name in """D_Sheets D_karten D_sofa Ok_beddo V_Glass""".split()],
        *[(name, leather) for name in """F_tu_book01 F_u_book01 Ok_honn""".split()],
        *[(name, planks) for name in """F_tu_ita01 V_woodtile Ok_Tana00 D_tana V_Tana01 V_Taru00 V_table F_se_doa01
      V_door0* D_tenita V_dansa""".split()],
        *[(name, iron) for name in """V_Saku01 H_Tesuri C_Wire02 C_Sa_tetu* D_tuuro S_lv3door00 S_tetsu_dr64
      V_Tesuri00""".split()],
        *[(name, worn_metal) for name in """D_Coin* Ok_beddo_saku Ok_binn""".split()],
        *[(name, plaster) for name in """D_PouyaKabe* Ok_koruku""".split()],
    # Lakebed Temple
        *[(name, natural) for name in """E_cavefloor128 E_lv3oceanwall_128 E_wall_base R_lv3oceansoko* R_cavefloor*
      Z_cavewall2* Z_fujitubo01 Z_lv3shonyuseki2 Z_sango01 Z_wall_line E_lv3shonyuseki128 R_lv3oceanwall R_syonyuwall
      E_syonyuwall04 E_kuzure E_rockkuzu E_r50rockkuzu""".split()],
        *[(name, wall_of_stones) for name in """E_r10_tile E_tile01 E_lv3tileblue E_lv3tilered E_suimon01 Q_lv3tile*
      R_tilewhite Z_tile_ E_whitetileline2 E_lv3r10_mizo S_lv3tilewhite Q_Tile_Waku""".split()],
        *[(name, KINDS["stone"]) for name in """E_shell01 E_spkaidan01 R_lv3shellmark R_lv3tilemoyou Z_lv3_moyou*
      Q_Tile01 Q_Tile03 E_lv3r03_ami04 Z_lv3r03_ami03 E_tiles E_lv3r03_mizo* E_shellmark Z_fish* R_tilefloor
      E_lv3r50wall0* S_Yam_tile01 KnobDoor E_hashigo""".split()],
        *[(name, gilt) for name in """E_hsma00 E_lv3candlA00_2 D_bura_swi""".split()],
        *[(name, iron) for name in """E_tetsu2 E_tileware2 S_tetu_line* E_seido S_lv3door00_0127
      E_syandl_nuki0*""".split()],
        *[(name, lambda s: natural(s, soil)) for name in """S_seasand* S_sokosand S_oniyon""".split()],
        *[(name, plain) for name in """E_uni E_uniline R_kaigara01 Z_kaigara01 R_KobuSango R_SuribatiSango
      R_TableSangoWhite""".split()],
        *[(name, sheet) for name in """R_Hana Z_sango02 Z_Turara R_wakame* M_hijiki00 M_tengusa*""".split()],
        *[(name, None) for name in """E_highlight_mip E_mizugiwa E_Water_mip4_128_I4 R_lv3tilemoyou_alpha
      E_lv3r03_ami0?_mask Y_testwarp3 Q_WaterSurfaceMip Q_Water_ref""".split()],
    # Arbiter's Grounds
        *[(name, wall_of_stones) for name in """Z_Block Z_Lv4wall* TP_Lv4ceil_boss TZ_Lv4bosswall2 TZ_Lv4steps
      Z_Lv4steps Z_Lv4pall P_Lv4ceil_128 TP_Lv04floor4 Z_tile TZ_tile E_gate01 E_pole02 TE_pole* TE_gate01 E_floor01
      T_gate01 T_stopgate01""".split()],
        *[(name, KINDS["stone"]) for name in """TZ_Lv4wall_rel T_jyuzu5 T_tileLine* TW_picture3 T_Line01 T_lv4*
      T_R2_jyuzu snake_body* statue_body* TW_kabemoyou02 W_kabemoyou02 T_boss_hashira P_Spin_rale LZ_lv4mizo
      TW_midboss_maho TW_mahoujin0* Lv4_door_rbt z_relief Z_pole Z_simasima""".split()],
        *[(name, gilt) for name in """Z_Lv4moyou3 Z_lv4mizo T_lv4goldLine""".split()],
        *[(name, natural) for name in """E_rockkuzure zq_rengabroken00""".split()],
        *[(name, lambda s: natural(s, soil)) for name in """Sand Sand_s z_sandsizumu""".split()],
        *[(name, iron) for name in """j_tetu04 W_pole01 Z_neji bs_spear po_lamp""".split()],
        *[(name, None) for name in """Z_hibi T_yogoshi01 j_tetu05 sand_test2""".split()],
        ("T_hekiga", inscription),
    # Snowpeak Ruins
        *[(name, wall_of_stones) for name in """Q_Crash_00 W_Crash_00 W_smallCrash_00 Z_BreakAria_s ZQ_RengaFloor00
      W_anatilefloor* W_stone_ball W_isiblock0* W_kabe_low W_gorstwall2 W_isi_yuka* Z_Renga2 Z_yasikiroof2 R_dakuto
      W_Marble_Top00 R_kousimawari ___e___A__1_ E_shikiisi""".split()],
        *[(name, KINDS["stone"]) for name in """Q_Monshou_Snow W_RengaDeco00_s E_RengaDeco00_128 W_danro Z_madowaku
      Q_SwitchWakutga W_R50* W_pole T_moyou Z_tenyuki""".split()],
        *[(name, gilt) for name in """E_monsho* W_hsma00b E_clock""".split()],
        *[(name, carved_wood) for name in """W_WoodPillerSnow* W_WoodWall* W_Wood_DecoSnow00 W_ten W_WoodMon*
      W_door_waku00* W_Wood_Floor00 W_WoodTileSnow E_tana* Z_Door04S W_Lv5door W_door2 W_tree W_gakubuchi*
      BDoor""".split()],
        *[(name, planks) for name in """Q_Taimatsu00 W_tree_moyou ZU_hariita_d W_borogi W_kikabe W_taru W_tree_box01
      W_WoodFloorSnow Z_Piller_Wood00S W_hari00 W_Box W_kidana W_piller_wood00 W_Ori Z_yaneura_s""".split()],
        *[(name, iron) for name in """Q_Iron_Decoflame* E_tetsugosi R_dakuto2 W_tetsusaku Q_JailCeil Q_tetsugosi
      R_bukimado T_chein T_Wire01_128 G_iron_0* Z_teppen E_icecubeS R_yoroibody R_Ytaihou_iron ZQ_CeilBack_00
      Q_ceilback_00""".split()],
        *[(name, worn_metal) for name in """R_katana T_mirror01 T_tag""".split()],
        *[(name, sheet) for name in """Q_SnowmanTools_Snow window Q_Komono01_128 R_kichinstaff R_vegitable R_tuboobj
      W_kirimi W_sara01 ks_tex01 Z_mado3 Z_mado4 TZ_mado_sq Q_yasikiwindowHalf R_ax R_kenyari R_tatecombi W_Lv5setumei
      E_komono W_Komono01 R_Ytaihou_wood R_ropelv05 W_lv5picture0* Q_Picture_Man""".split()],
        *[(name, stitched) for name in """W_RedCarpet0* W_Carpet00 E_tapestry01 Z_seat""".split()],
        *[(name, plaster) for name in """W_kabe W_wall0* W_house_wall00 R_kichenfloor Q_Ceiltga""".split()],
        *[(name, snow) for name in """I_snow_s Z_snow_2 R_uraice 0228_outkabe03 Q_Crash_S""".split()],
        *[(name, ice) for name in """W_icecubeS W_iceice00 W_turara ZW_turara Z_ice3""".split()],
        *[(name, None) for name in """Z_highlight Z_white G_white""".split()],
    # The City in the Sky
        *[(name, wall_of_stones) for name in """ER_mekawall_out E_eggtile* E_lv7floor_* E_lv7step_* R_mekawall
      R_waretile R_warewhite R_wareme Q_RengaBroken00_br* J_lv7_yuka0* J_Lv7_kabe17 J_Lv7_kabe14 Ej_Lv7_kabe14
      E_lv7floortile_64 j_Lv7_kabe22""".split()],
        *[(name, lambda s: natural(s, wall_of_stones, 2.5)) for name in """E_lv7floor_BL_12832 E_tilefuchi
      E_fuchigreen128""".split()],
        *[(name, KINDS["stone"]) for name in """ER_dakuto ER_eggdoorwaku* ER_sffloor* E_eggtop E_lv7wall_moyo128*
      E_relief R_eggart ER_eggart_out R_cannongate* R_eggdoorwaku R_panel R_polepanels ER_polepanels J_R_polepanel
      E_panel* R_sffloor* R_yellowdakuto Z_yellowdakuto J_mon0* R_yellowline* R_lv7doorwaku3 E_rasenfuchi
      R_switchwall* J_R05_shat* R_conclfloor J_Lv7_kabe1[589] Ej_Lv7_kabe19_out J_yellowline3 E_lv7r13wall_moyo*
      R_redblock* R_bossdoorwaku ER_bossdoorwaku* E_pole_koke L_sk_koke_02 R_lv7doorstop egg_mizo dact""".split()],
        *[(name, gilt) for name in """E_goldline* E_lv7fuchi_gold* E_lv7gate E_lv7wall_goldmoyo* Z_lv7fuchi_gold
      J_Lv7_huti0* Z_Lv7_huti0* Ej_Lv7_huti01 R_sosyoku R_marumetalfloors L_hsma00 R_bossdoor R_eggdoors
      S_lv7Goldparts*""".split()],
        *[(name, plaster) for name in """E_lv7r00wall_2 E_lv7wall_white* E_outpole* R_eggwalls R_whitewall*
      E_lv7wall_sikkui E_wallInside* J_Lv7_kabe21*""".split()],
        *[(name, iron) for name in """R_metalami mado_waku2 R_hookwaku R_tenmados R_panetugdmix
      R_pinkmetal""".split()],
        *[(name, leaves) for name in """E_WoodMangLeaf01 Z_FarTree2_32""".split()],
        ("E_gaikanTree", plants),
        ("Q_Ivy64", herbs),
        ("E_WoodMang01", lambda s: natural(s, bark, 2.5)),
        *[(name, planks) for name in """Y_wood_D5 Q_stair_Lv1_r03""".split()],
    # Hyrule Castle and the Palace of Twilight's stone
        *[(name, wall_of_stones) for name in """Q_RengaWallWT ZET_Lv9floor2 Z_0817f Z_0817b Z_0817h Z_dairi_*
      EW_dairiseki02 Z_sffloor* Z_0727g Z_Lv9Break* Z_RengaBroken00 Z_dairiStep Z_Lv9RW Z_lv9bt Z_lv9tile* Z_lv9w
      Z_Lv9WallB_2 Z_Lv9line Z_kadan yane Z_FloorTile03 G_Colofloor1 T_isiblock02 T_pole Z_lv9Roof_sita""".split()],
        *[(name, KINDS["stone"]) for name in """EZ_DoorKazari E_RengaDeco00 Q_DoorWaku00 Q_Madowaku02 Q_RengaDecoWT*
      Z_0817* Z_hasira2 Z_kosiita W_panel Z_0727* W_Spin_rale* Z_floorTile2 Z_polemoyou ZQ_Step Z_Lv9HaiArm
      Z_Lv9Wall0* chair_* sekihi_* Z_chair_2_R51 Z_sekihi_* Z_gara1_2 Z_lv9gate Z_Lv9seimon Z_tri Z_Window01
      Q_Window01 L8_R50_* T_middlewall T_topwall ZQ_RengaDeco00 ZT_wall01S I_KaidanKabe tp_tex01""".split()],
        *[(name, gilt) for name in """T_Lv9_chan j_lv9_door11 j_lv9_door12 mori_boosdoor00""".split()],
        *[(name, iron) for name in """Q_Spear00 Q_Sword00 Z_shield00 Q_shield00 Z_Lv9tesuri l6Bshoter* Q_IronPlate
      E_doorbori""".split()],
        *[(name, carved_wood) for name in """Lv9Door00_512* Z_Lv9Door Z_kikabe""".split()],
        *[(name, planks) for name in """Z_Lv9Wood* u_crvki_a""".split()],
        *[(name, stitched) for name in """Z_BlueCarpet01 Z_RedCarpet01 Z_ClothNL*""".split()],
        *[(name, lambda s: KINDS["marble"](s)) for name in """Z_Lv9Dairi03 Z_floorfuchi01""".split()],
        *[(name, sheet) for name in """Z_Window00 W_mado_soto Z_Lv9Window Z_Lv9sidegate Z_lv9top0 I_castle_all
      I_JyomonSet yama2""".split()],
        *[(name, meadow) for name in """Z_Lv9Ground* Z_kusa""".split()],
        *[(name, lambda s: natural(s, soil)) for name in """Z_TuchiKusa Z_hori""".split()],
        ("Z_IwaKabe_A", natural),
        *[(name, leaves) for name in """Zj_lv9_tree05* j_lv9_tree14 E_WoodMangLeaf01""".split()],
        *[(name, plants) for name in """FarTree Z_lv9tree""".split()],
        ("Z_lv9_miki", lambda s: natural(s, bark, 2.5)),
        ("Z_Ice3S", ice),
        *[(name, None) for name in """R_sir06 engura01 yogan_indwp P_yogan_i4_2""".split()],
    # The castle's cellars and roofs, the Gerudo Desert, the Mirror Chamber, caves
        *[(name, wall_of_stones) for name in """E_BrokenRenga E_JailFloor E_JailWall E_Jailroof E_R00_G2 G_Road_1220
      F_h_yane02 I_IsekiBlock OK_hanenn Ok_hashira_kiwa Ok_hashira8 Ok_iwahada_tugime Ok_tennjyou Ok_yuka1 R_Lv04floor
      U_closseo* U_gata04_64p U_toby_yane02 ZE_Gesui_Waku Z_Deppari Z_GBroken Z_GHasira Z_GWall02 Z_Wall0629
      Z_WallBottom* I_Jyomon Z_BrokenWall* Z_Hasira Z_Road_1220 Z_Roof_Blue Z_Tesuri_0629 Z_WallKazari_0629 brck
      E_Ceiling060616 E_DanroRenga E_Danroblocks060616 E_Floor03 E_KaidanStep0902 E_KaidanWall_128 E_Wall E_floorblock
      M_Danro04 R_Lv4ceil R_Lv4wall Z_Dandan""".split()],
        *[(name, KINDS["stone"]) for name in """6symbol J_Akari_R00 Ok_hashira_white Q_Sikku_DecoWall02 R_hole_R08
      U_SandWall* U_hasira_* Z_Deppari3_0629 E_Danro01_060616 E_Floor01_060616 E_floorbl_moyo E_wallfuchi A_Rokkenja
      Z_towertop_HCastle2 m_subdanfuchi""".split()],
        *[(name, gilt) for name in """Ok_monnsyou_tetu Ok_moyou OK_hahenn_Pink Ok_hashira_kiwa_Pink Z_crest crest
      U_TM_02 J_huti01_* M_SubDan_Spi U_kusari_06 R_beemosuunder""".split()],
        *[(name, carved_wood) for name in """U_SubDanWall M_SubDanWall* E_Bed060616 E_desk060616""".split()],
        *[(name, planks) for name in """E_TomeDoor F17_kabe03 U_KikoGate_E* D_KikoGate_* P_hariita_b Z_Wood
      Z_Wood2""".split()],
        *[(name, natural) for name in """A_DeathMt A_DeathMt_Kabe A_Faron_Iwa A_Faron_Kabe A_SnowMt_Iwa F17_kabe01
      F_lo_gake03 I_F_lo_gake02 I_IsekiKoware I_KusaIwa Ok_iwahada U_IwaYama02 U_stone_01 W_RockWall01 Z_Iwakabe
      I_IwaTuchi I_M_RiverWall02 S_IwaYama S_SabakuGakeBig Z_IwaKabe I_KokeKabe""".split()],
        *[(name, lambda s: natural(s, soil)) for name in """E_Sunati128 A_Faron_Kusa C_a_HM_Kusa02 S_SandBig*
      Z_Sunayogosi I_sabaku M_tuchi Z_Kusa256mip M_sd_tuchi I_JimenKusa512 I_Kusa_A2 F11_mokawa01""".split()],
        *[(name, meadow) for name in """F_r14siba01 F_siba01 I_KokeKusa""".split()],
        *[(name, lambda s: natural(s, bark, 2.5)) for name in """A_Faron_L1 C_WoodMoriWood_00 F11_kawa01 F17_kabe02
      U_heaven""".split()],
        ("F_Skimen00", stump),
        *[(name, leaves) for name in """A_Faron_Ki_Low A_Faron_L1Leaf A_Faron_Enkei_Ki""".split()],
        *[(name, sheet) for name in """A_DeathMt_Enkei A_Enkei A_Faron_Enkei A_SnowMt_Enkei A_HyruleCastle E_R00_G1
      S_Mount Z_Window Z_Window0630 Z_RoofKazari Z_towertop_HCastle E_Chair E_shokudai U_net ph_body ph_tree_body
      zz_ki""".split()],
        *[(name, iron) for name in """U_bucket W_metal_lv200 W_pipe_* W_redmetal_lv200 W_amiLv2R17 Z_HariBase Z_Amado
      M_DoorHC M_Lattice01 E_IronPlate* Z_redmetal_lv200 sakuB01 Ok_buki_ha""".split()],
        *[(name, stitched) for name in """M_Cloth Z_flag""".split()],
        *[(name, cloth) for name in """U_Crv_cloth01 E_BedSheets""".split()],
        *[(name, snow) for name in """A_SnowMt_Snow Ok_koori_tennjyou_yuka2""".split()],
        ("Ok_turara_syou", ice),
        *[(name, None) for name in """A_DeathMt_Hibi* A_DeathMt_Inside A_DeathMt_Side* U_kuro zl2_indwp00 monyou01
      M_KasanAmi M_Lattice01_mask Y_soto_mag Z_magne02""".split()],
    # The Palace of Twilight
        *[(name, fine_lines) for name in """emblem_060805a L8_Gate_Line_060712a L8_Wall_Line_060712a""".split()],
        *[(name, glowing_lines) for name in """Lv8_door_anim Lv8_door_Boss Lv8_moyou_* Lv8_Pillar_Line_060713a
      Lv8_saku_060706a U_mozi_A3 tp_alpha01""".split()],
        *[(name, inscription) for name in """L8_Floor_060711b L8_Gate_060713b L8_Gate_060812a L8_Wall_060710d
      Lv8_doorBase_t_060829e Lv8_doorBossR50 Lv8_Floor_* Lv8_LBallSW_060715a Lv8_Pillar_060713a Lv8_Pillar_060718a
      Lv8_TestWall_side""".split()],
        ("Lv8_Hook2", gilt),
]


RECIPES = [rule for name in PEOPLE for rule in (
    (name + "_body", figure), (name + "_face*", figure), (name + "_eye.*", eyelid), (name + "_eyeball*", eyeball),
    (name + "_*hand", hand), (name + "_mant", cloth), (name + "_sheath", worn_metal))] + NATURE + RECIPES


# Found when the whole world had been drawn once: lines too fine for outlines, and plain sand.
RECIPES = [(name, inscription) for name in ("s_Yam_tile01", "F_z_sango01", "L8_R50_gyokuza_wall")] + [
    ("L8_R50_DLBallSW_p", lambda s: cut_lines(s, (
        (32, 32, 21), (32, 32, 11.9), (32, 32, 9.8),
        (40.5, 4.5, 1.15), (45.5, 23.5, 1.15), (47.5, 32.5, 1.15), (43.5, 58.5, 1.15), (8.5, 47.5, 1.15)))), ("Z_Pole", plaster), ("Lv4_door_rbt", cliff),
    ("Z_BlueCarpet01", lambda s: carpet(s, [(-9, -9, 999, 49)])), ("Z_RedCarpet01", lambda s: carpet(s, [(-9, -9, 999, 49)])),
    ("W_Carpet00", lambda s: carpet(s, [(11.5, -9, 999, 52.5)])), ("W_RedCarpet00", lambda s: carpet(s, [(18, -9, 999, 999)])),
    ("Z_Carpet00", lambda s: carpet(s, [(11, 0, 999, 51)])), ("w_redcarpet00", lambda s: carpet(s, [(18, -9, 999, 999)]))] + RECIPES


# Found on the numbered sheets of the whole world: what had lost its teeth, its flowers, its faint bands or thin bars.
def again(names, change):
    for name in names.split():
        pattern = name.lower()
        found = [r for p, r in RECIPES if p.lower() == pattern or any(fnmatch.fnmatchcase(pattern.replace("*", end), p.lower()) for end in ("", "0", "1"))]
        if not found:
            raise KeyError(name)
        RECIPES.insert(0, (name, change(found[0])))


again("""E_suimon02 Q_Tile01 Q_Tile03 E_tiles R_tilefloor F11_yuka01 R_kirikabusmall E_lv7fuchi_gold* Z_lv7fuchi_gold E_lv7gate
    E_lv7wall_moyo128* E_panel* E_rasenfuchi L8_R50_sideblock_p Z_sekihi_* W_WoodMon* W_WoodTileSnow W_Wood_Floor00 Z_yaneura_s
    W_Wood_DecoSnow00 F_z_kabe05b M_biridgwall_a M_IsekiRenga J_huti01 F_se_obi01 F_se_kabe05 R_relief H_gara H_hasira H_chair
    Q_Gate_LT Q_MotifWood_* Kkirik00 F_moyou0* S_moyou0* E_eggtop* E_lv3r50wall0* E_lv7r13wall_moyo* W_wall0* R_kichenfloor
    Q_Ceiltga Q_Crash_S D_snow_low64 D_wall00* V_kabe_03 V_kabe_04_01 V_kabe_01 H_iou01 H_kake
    H_kazari02 F_etc_ha08 I_SekizoDai R_conclfloor T_tileLine* E_floorbl_moyo D_Haka_back L_door_shutter_00 tp_tex01
    F_z_bou01 V_Kabe_08 Z_0727e E_lv3r03_mizo* V_Kabe05 W_isi_yuka* I_Suimon V_Arch00 R_hole_R08 Z_Lv9seimon M_hasi_s01
    M_IsekiParts Z_Lv2_doorhori""", kept)
again("V_castle00 kusari", loyal)
RECIPES[:0] = [
    ("Z_Lv9Wood2", kept(plaster)), ("Z_Wood2", kept(plaster)), ("Z_Umasaku02", stump), ("R_Hana", blossoms),
    ("R_KobuSango", coral), ("R_SuribatiSango", loyal(coral)), ("R_TableSangoWhite", loyal(coral)),
    ("F19_ha", toothed(40, (31.5, 31, 30))), ("F19_ha02", toothed(40, (31.5, 31, 30))), ("F11_ha", toothed(40, (31.5, 31, 30))),
    ("F_etc_ha03", toothed(40, (31, 32, 30))),
    ("C_SM_Ha01", toothed(30, (42, 9, 12), (30, 14, 9), (52, 18, 9), (29, 24, 7), (44, 26, 8), (11, 36, 9), (40, 45, 14))),
    ("I_SitaHana", loyal(kept(sheet))), ("Q_flower_mini_biolet", loyal(kept(sheet))),
    ("F_hi_saku01", bars(sheet, [
        (9.8, 13, 14, 23, 1.5), (15.5, 13, 8.3, 22, 1.5), (14.5, 14, 19.5, 23, 1.5), (25.3, 13, 29.2, 23, 1.5), (31.8, 13, 26, 23, 1.5),
        (35.2, 13, 32.7, 23, 1.5), (33.5, 13, 39.5, 23, 1.5), (40.8, 13, 43.5, 23.5, 1.5), (49, 13, 53.2, 23.5, 1.5), (54.8, 13, 47, 23, 1.5),
        (53.5, 14, 57, 20, 1.5)],
        [box(1.5, -1, 7.5, 33), box(56.5, -1, 62.5, 33), box(4, 9, 60, 13), box(4, 23, 60, 27)])),
    ("Z_Lv9tesuri", bars(iron, both_sides(32, [
        (3.5, 10.4, 16, 10.4, 1.0), (1, 15.4, 16, 15.4, 1.0), (0, 7.5, 3.6, 10.2, 1.0), (3.6, 10.6, 0, 13.2, 1.0),
        (13.6, 11.5, 11.5, 15.4, 0.9), (11.5, 15.4, 13.6, 18, 0.9), (7.5, 15.4, 7.5, 23, 0.9), (2, 17.3, 6.8, 20, 0.8), (6.8, 20, 2, 20.4, 0.8),
        (2, 22.5, 8.6, 27.6, 0.9), (8.6, 27.6, 2, 29.2, 0.9)]),
        [box(14, 4, 18, 33), [(16, 0.6), (18, 4.2), (20, 6), (18, 8.2), (14, 8.2), (12, 6), (14, 4.2)], box(-1, 12, 2, 33), box(30, 12, 33, 33)])),
]


def recipe_for(name):
    for pattern, recipe in RECIPES:
        if fnmatch.fnmatchcase(name.lower(), pattern.lower()):
            return recipe
    return None


# ---- files ---------------------------------------------------------------------------------------

def to_bytes(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def write_png(path, rgba):
    h, w, channels = rgba.shape
    rows = np.zeros((h, w * channels + 1), np.uint8)
    # Each row as the difference to the one above, which packs better.
    rows[:, 0] = 2
    flat = rgba.reshape(h, -1)
    rows[0, 1:] = flat[0]
    rows[1:, 1:] = flat[1:] - flat[:-1]

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    color = {1: 0, 3: 2, 4: 6}[channels]
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(rows.tobytes(), 3)) + chunk(b"IEND", b""))


def read_png(path):
    """Only what write_png wrote."""
    data = open(path, "rb").read()
    w, h, _, kind = struct.unpack(">IIBB", data[16:26])
    channels = {0: 1, 2: 3, 6: 4}[kind]
    at, packed = 8, b""
    while at < len(data):
        size, = struct.unpack(">I", data[at:at + 4])
        if data[at + 4:at + 8] == b"IDAT":
            packed += data[at + 8:at + 8 + size]
        at += size + 12
    rows = np.frombuffer(zlib.decompress(packed), np.uint8).reshape(h, w * channels + 1)
    return np.cumsum(rows[:, 1:], 0, dtype=np.uint8).reshape(h, w, channels)


# Between black and white in the height files, next to the longer side.
HEIGHT_RANGE = 0.05


def write_height(path, height):
    """How deep each place lies, for real depth in the game. False when it is all but flat."""
    wide = max(height.shape)
    # Broad swells are not relief, and would sink whole walls.
    height = blur(height - blur(height, wide / 9), wide / 700)
    deep = np.clip(np.percentile(height, 88) - height, 0, None) / (HEIGHT_RANGE * wide)
    if np.percentile(deep, 97) < 0.05:
        if os.path.exists(path):
            os.remove(path)
        return False
    shown = (1 - np.clip(deep, 0, 1))[..., None]
    while max(shown.shape) > 512:
        shown = halve(shown)
    write_png(path, to_bytes(shown))
    return True


def height_from_slopes(job):
    """For files written before there were height maps: the height back from the normal map."""
    material, color = job
    path = material.replace("_material.png", "_height.png")
    if read_png(color).shape[2] == 4 and read_png(color)[..., 3].min() < 250:
        return False  # cut out
    bent = read_png(material)[..., :2].astype(np.float32) / 127.5 - 1
    up = np.sqrt(np.clip(1 - (bent ** 2).sum(-1), 0.02, 1))
    fy, fx = frequencies(up.shape)
    # Each slope is measured over two pixels.
    wx, wy = np.sin(2 * np.pi * fx), np.sin(2 * np.pi * fy)
    both = wx * wx + wy * wy + 1e-4
    rise = -1j * (wx * np.fft.rfft2(-bent[..., 0] / up) + wy * np.fft.rfft2(-bent[..., 1] / up)) / both
    return write_height(path, np.fft.irfft2(rise, up.shape).astype(np.float32))


def halve(a):
    """In linear light."""
    h, w = max(a.shape[0] // 2, 1), max(a.shape[1] // 2, 1)
    if a.shape[0] > 1:
        a = (a[0::2] + a[1::2]) / 2
    if a.shape[1] > 1:
        a = (a[:, 0::2] + a[:, 1::2]) / 2
    return a.reshape((h, w) + a.shape[2:])


def write_dds(path, rgba):
    """Compressed, with all its smaller versions."""
    levels, linear = [], np.concatenate([rgba[..., :3] ** 2.2, rgba[..., 3:]], -1)
    while True:
        levels.append(bc7.compress(np.clip(np.concatenate([linear[..., :3] ** (1 / 2.2), linear[..., 3:]], -1), 0, 1)))
        if linear.shape[0] == 1 and linear.shape[1] == 1:
            break
        linear = halve(linear)
    h, w = rgba.shape[:2]
    header = struct.pack("<4s7I44x", b"DDS ", 124, 0xA1007, h, w, len(levels[0]), 0, len(levels))
    header += struct.pack("<2I4s5I", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    header += struct.pack("<5I", 0x401008, 0, 0, 0, 0)
    header += struct.pack("<5I", 98, 3, 0, 1, 0)  # BC7, flat
    with open(path, "wb") as f:
        f.write(header + b"".join(levels))


def slopes(height, wraps):
    p = pad_source(height, wraps, 1)
    across = (p[1:-1, :-2] - p[1:-1, 2:]) * 0.5
    down = (p[:-2, 1:-1] - p[2:, 1:-1]) * 0.5
    length = np.sqrt(across ** 2 + down ** 2 + 1)
    return across / length, down / length


def likeness(s, color, part=None, alpha=None):
    """How well the shapes still match the original, 1 is exactly: over the whole picture, and where it is worst."""
    k = s.scale
    h, w = s.size[1], s.size[0]
    new, old = luma(color.reshape(h, k, w, k, 3).mean((1, 3))), luma(s.original[..., :3])
    if alpha is not None:
        # What is cut out is the design.
        new = new * alpha.reshape(h, k, w, k).mean((1, 3))
        old = old * (s.original[..., 3] > 0.5)
    lines = drawn_lines(old)
    new, old = (np.log(a + 0.06) for a in (new, old))
    new, old = (blur(a, 0.6) - blur(a, 4) for a in (new, old))
    if part:
        x0, y0, x1, y1 = part
        new, old, lines = (a[y0:y1, x0:x1] for a in (new, old, lines))
        w, h = x1 - x0, y1 - y0
    window = max(min(w, h) / 14, 4)
    both, one, two = (blur(a * lines, window) for a in (new * old, new * new, old * old))
    drawn = two > max(0.3 * float(two.mean()), 0.0008)
    match = both / np.sqrt(np.maximum(one * two, 1e-10))
    whole = float((lines * new * old).sum() /
                  np.sqrt(max(float((lines * new ** 2).sum() * (lines * old ** 2).sum()), 1e-10)))
    return whole, float(np.percentile(match[drawn], 3)) if drawn.any() else 1.0


def larger_pictures(wanted, listed, folder):
    """The game has smaller copies of many textures for when they are far away. Too few pixels to draw anything from, so
    they take the picture of the large one. wanted, listed: (name, file) of each texture. Returns small file: (name, file)."""
    def measure(file):
        with open(os.path.join(folder, file + ".tga"), "rb") as f:
            head = f.read(18)
        return head[12] + head[13] * 256, head[14] + head[15] * 256

    families = {}
    for name, file in listed:
        families.setdefault(name.lower()[:5], []).append((name, file))
    sizes, found = {}, {}
    for name, file in wanted:
        family = families.get(name.lower()[:5], [])
        if len(family) < 2:
            continue
        for _, other in family:
            if other not in sizes:
                sizes[other] = measure(other)
        w, h = sizes.get(file) or measure(file)
        if max(w, h) > 128 or min(w, h) < 16:
            continue
        small = None
        best = 0.86
        for big, other in sorted(family, key=lambda e: -sizes[e[1]][0]):
            k = sizes[other][0] // w
            if k < 2 or (w * k, h * k) != sizes[other]:
                continue
            if small is None:
                small = load_tga(os.path.join(folder, file + ".tga"))
            picture = load_tga(os.path.join(folder, other + ".tga"))
            while picture.shape[1] > w:
                picture = (picture[::2, ::2] + picture[1::2, ::2] + picture[::2, 1::2] + picture[1::2, 1::2]) / 4
            if np.abs(picture[..., 3] - small[..., 3]).mean() > 0.12:
                continue
            a, b = (v[..., :3] * v[..., 3:] for v in (small, picture))
            a, b = a - a.mean((0, 1)), b - b.mean((0, 1))
            like = float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-6))
            if like > best and a.std() > 0.012:
                best = like
                found[file] = (big, other)
    return found


def shrink_to(r, small, steps):
    """Of a drawing for a large texture, the one for its small copy, in the copy's colors."""
    for _ in range(steps):
        r.color, r.height, r.alpha, r.rough, r.metal = (halve(a) for a in (r.color, r.height * 0.5, r.alpha, r.rough, r.metal))
    shown = np.maximum(small[..., 3:], 0.01)
    wanted = (small[..., :3] * shown).sum((0, 1)) / shown.sum()
    shown = np.maximum(r.alpha[..., None], 0.01)
    now = (r.color * shown).sum((0, 1)) / shown.sum()
    r.color = np.clip(r.color * np.clip(wanted / np.maximum(now, 0.01), 0.5, 2), 0, 1)


def redraw(job):
    name, file, wraps, folder, looks, maps, target, preview, large = job
    started = time.time()
    own = file
    if large:
        copy, (name, file) = name, large
    if any(fnmatch.fnmatchcase(name.lower(), n.lower()) for n in LARGE):
        target *= 2
    s = Source(name, file, wraps, folder, target)
    letters = without_writing(s)
    r = recipe_for(name)(s)
    if letters:
        r = write(s, r, letters)
    if s.cut_out and not s.stain:
        alpha = s.rgba[..., 3]
        if fnmatch.fnmatchcase(name, "E_wallpole*"):
            alpha = (alpha + alpha[:, ::-1]) / 2  # a window, the same on both sides
        r.alpha = r.alpha if r.own_outline else s.shape_of(alpha, curved=any(fnmatch.fnmatchcase(name.lower(), n.lower()) for n in BENT))
        for mask, ink, cut in letters:
            if cut is not None:
                r.alpha = np.where(cut, mask, r.alpha)
        # Rounded towards its edges.
        for wide, high in ((0.35, 6), (0.8, 8), (1.5, 8)):
            r.height = r.height + high * s.px * blur(r.alpha, s.scale * wide)
    elif s.rgba[..., 3].min() < 0.99:
        r.alpha = s.crop(enlarge(pad_source(s.rgba[..., 3], s.wraps, 4), s.scale), 4)
    for field in ("alpha", "rough", "metal"):
        setattr(r, field, np.broadcast_to(np.float32(getattr(r, field)), s.shape))
    # Symbols, lettering and patterns have to stay what they are. Better the original than one that lost its shapes.
    whole, worst = likeness(s, r.color, r.emblem, r.alpha if s.cut_out else None)
    about = "%s %dx%d %.1f s, shapes %.2f, worst %.2f" % (name, s.shape[1], s.shape[0], time.time() - started, whole, worst)
    # What is drawn by hand has no painted light around it, unlike the original, so it only has to lie in the same place.
    cut_letters = any(line_[1] == "cut" for n, v in WRITING.items() if fnmatch.fnmatchcase(name.lower(), n) for line_ in v)
    lost = whole < 0.5 if r.emblem or r.by_hand or cut_letters else r.drawn and (whole < 0.8 or worst < 0.55)
    if not all(np.isfinite(a).all() for a in (r.color, r.height, r.alpha, r.rough, r.metal)):
        raise ValueError("has holes")
    if large:
        small = load_tga(os.path.join(folder, own + ".tga"))
        steps = 0
        while s.shape[1] >> steps > 8 * small.shape[1] and min(s.shape) >> steps > 64:
            steps += 1
        shrink_to(r, small, steps)
        about = "%s as %s" % (copy, about)
        name, file = copy, own
    files = [os.path.join(looks, file + ".dds")] + [os.path.join(maps, file + end) for end in ("_material.png", "_color.png")]
    across, down = slopes(r.height, wraps)
    if preview:
        up = np.sqrt(np.clip(1 - across ** 2 - down ** 2, 0, 1))
        light = np.clip((across * -0.55 + down * -0.55 + up * 0.63) / 0.63, 0, 2.2)
        lit = np.clip(r.color ** 2.2 * light[..., None], 0, 1) ** (1 / 2.2)
        k = r.color.shape[0] // load_tga(os.path.join(folder, file + ".tga")).shape[0]
        old = np.repeat(np.repeat(load_tga(os.path.join(folder, file + ".tga")), k, 0), k, 1)
        through = np.float32([0.16, 0.18, 0.24])
        old = mix(through, old[..., :3], old[..., 3:]) if s.cut_out else old[..., :3]
        new, lit = (mix(through, c, r.alpha[..., None]) if s.cut_out else c for c in (r.color, lit))
        write_png(os.path.join(preview, name + ".png"), to_bytes(np.concatenate([old, new, lit], 1)))
    if lost:
        for path in files:
            if os.path.exists(path):
                os.remove(path)
        return about + ": LOST ITS SHAPES, original kept"
    rgba = np.concatenate([r.color, r.alpha[..., None]], -1)
    if not s.cut_out:
        write_height(files[1].replace("_material.png", "_height.png"), r.height)
    write_dds(files[0], rgba)
    write_png(files[1], to_bytes(
        np.stack([across * 0.5 + 0.5, down * 0.5 + 0.5, r.rough, r.metal], -1)))
    # Rays don't need it that sharp.
    small = rgba
    while max(small.shape) > 256:
        small = halve(small)
    write_png(files[2], to_bytes(small))
    return about


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("user", help="user folder of the game")
    parser.add_argument("names", nargs="*", help="textures to redraw, * stands for anything")
    parser.add_argument("--archive", help="only textures from this archive, such as */Yelia.arc")
    parser.add_argument("--size", type=int, default=1024, help="longest side, default 1024")
    parser.add_argument("--copies", action="store_true", help="only small copies of larger textures")
    parser.add_argument("--heights", action="store_true", help="only height maps, for what is already redrawn")
    parser.add_argument("--preview", help="folder for pictures of old, new, and new in a light from the top left")
    parser.add_argument("--jobs", type=int, default=max((os.cpu_count() or 2) - 3, 1))
    args = parser.parse_args()

    folder = os.path.join(args.user, "mod_data", MOD, "textures")
    looks = os.path.join(args.user, "texture_replacements", "redrawn")
    maps = os.path.join(args.user, "mod_data", MOD, "materials", "redrawn")
    for path in (looks, maps, args.preview):
        if path:
            os.makedirs(path, exist_ok=True)
    if args.heights:
        files = [os.path.join(maps, f) for f in os.listdir(maps) if f.endswith("_material.png")]
        files = [(f, f.replace("_material.png", "_color.png")) for f in files]
        with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
            print("%d with depth, of %d" % (sum(pool.map(height_from_slopes, files, chunksize=8)), len(files)))
        return 0
    jobs, seen, listed_all = [], set(), {}
    # What the mod wrote while playing, and what read_textures.py found on the disc.
    for listed in ("textures.tsv", "disc.tsv"):
        if not os.path.exists(os.path.join(folder, listed)):
            continue
        with open(os.path.join(folder, listed), encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        # Rooms have placeholders full of noise for textures that the game takes from the archive of the stage.
        shared = {(os.path.dirname(c[5]), c[1].lower()) for c in (line.split("\t") for line in lines)
                  if len(c) > 5 and c[5].endswith("/STG_00.arc")}
        for line in lines:
            file, name, _, wrap_s, wrap_t = line.split("\t")[:5]
            if recipe_for(name) is not None:
                listed_all.setdefault(file, name)
            where = (line.split("\t") + [""] * 7)[5]
            if args.archive and not fnmatch.fnmatchcase(where, args.archive):
                continue
            if "/Stage/" in where and not where.endswith("/STG_00.arc") and (os.path.dirname(where), name.lower()) in shared:
                continue
            if file in seen or recipe_for(name) is None:
                continue
            if args.names and not any(fnmatch.fnmatchcase(name, n) for n in args.names):
                continue
            seen.add(file)
            jobs.append((name, file, (int(wrap_s), int(wrap_t)), folder, looks, maps, args.size, args.preview))
    large = larger_pictures([j[:2] for j in jobs], [(n, f) for f, n in listed_all.items()], folder)
    jobs = [j + (large.get(j[1]),) for j in jobs]
    if args.copies:
        jobs = [j for j in jobs if j[-1]]
    failed = 0
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        for job, future in [(j, pool.submit(redraw, j)) for j in jobs]:
            try:
                print(future.result(), flush=True)
            except Exception as error:
                failed += 1
                print("%s failed: %r" % (job[0], error), flush=True)
    print("%d redrawn, %d failed" % (len(jobs) - failed, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
