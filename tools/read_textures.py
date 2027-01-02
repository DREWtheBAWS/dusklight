"""Reads the textures of all models from your own disc image, under the names that texture replacements have.

Writes <out>/*.tga where a file is missing, and <out>/disc.tsv with a line for every place a texture is used:
file, texture, material, wrapping in both directions, archive, model. tools/redraw_textures.py reads both.
The results are the game's own art: keep them to yourself.

    python tools/read_textures.py orig/GZ2E01/GZ2E01.iso <user folder>/mod_data/<mod>/textures
"""
import argparse
import concurrent.futures
import fnmatch
import os
import struct
import sys

import numpy as np

# Width and height of a block, and bits per pixel.
FORMATS = {0: (8, 8, 4), 1: (8, 4, 8), 2: (8, 4, 8), 3: (4, 4, 16), 4: (4, 4, 16), 5: (4, 4, 16), 6: (4, 4, 32),
           8: (8, 8, 4), 9: (8, 4, 8), 10: (4, 4, 16), 14: (8, 8, 4)}


def u16(d, at):
    return struct.unpack_from(">H", d, at)[0]


def u32(d, at):
    return struct.unpack_from(">I", d, at)[0]


def text(d, at):
    return d[at:d.index(b"\0", at)].decode("shift-jis", "replace")


def xxh64(data):
    m = 0xFFFFFFFFFFFFFFFF
    p1, p2, p3, p4, p5 = (0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63,
                          0x27D4EB2F165667C5)
    n, i = len(data), 0
    if n >= 32:
        a, b, c, d = (p1 + p2) & m, p2, 0, (-p1) & m
        i = n // 32 * 32
        for w, x, y, z in struct.iter_unpack("<4Q", data[:i]):
            a = (a + w * p2) & m
            a = ((a << 31 | a >> 33) & m) * p1 & m
            b = (b + x * p2) & m
            b = ((b << 31 | b >> 33) & m) * p1 & m
            c = (c + y * p2) & m
            c = ((c << 31 | c >> 33) & m) * p1 & m
            d = (d + z * p2) & m
            d = ((d << 31 | d >> 33) & m) * p1 & m
        h = sum((v << r | v >> 64 - r) & m for v, r in ((a, 1), (b, 7), (c, 12), (d, 18))) & m
        for v in (a, b, c, d):
            v = v * p2 & m
            h = ((h ^ (((v << 31 | v >> 33) & m) * p1 & m)) * p1 + p4) & m
    else:
        h = p5
    h = (h + n) & m
    while i + 8 <= n:
        v = int.from_bytes(data[i:i + 8], "little") * p2 & m
        h ^= ((v << 31 | v >> 33) & m) * p1 & m
        h = (((h << 27 | h >> 37) & m) * p1 + p4) & m
        i += 8
    if i + 4 <= n:
        h ^= int.from_bytes(data[i:i + 4], "little") * p1 & m
        h = (((h << 23 | h >> 41) & m) * p2 + p3) & m
        i += 4
    while i < n:
        h ^= data[i] * p5 & m
        h = ((h << 11 | h >> 53) & m) * p1 & m
        i += 1
    h = (h ^ h >> 33) * p2 & m
    h = (h ^ h >> 29) * p3 & m
    return h ^ h >> 32


def unpacked(d):
    """Yaz0: a byte of flags, then for each either a byte to copy or a place to repeat from."""
    if d[:4] != b"Yaz0":
        return d
    size, i, out = u32(d, 4), 16, bytearray()
    while len(out) < size:
        flags = d[i]
        i += 1
        if flags == 255:
            out += d[i:i + 8]
            i += 8
            continue
        for bit in (128, 64, 32, 16, 8, 4, 2, 1):
            if flags & bit:
                out.append(d[i])
                i += 1
                continue
            if len(out) >= size:
                break
            a, b = d[i], d[i + 1]
            i += 2
            back = ((a & 15) << 8 | b) + 1
            n = (a >> 4) + 2
            if n == 2:
                n = d[i] + 18
                i += 1
            start = len(out) - back
            if back >= n:
                out += out[start:start + n]
            else:
                out += (out[start:] * (n // back + 1))[:n]
    return bytes(out[:size])


def files_on(disc):
    """All files as (path, place, size)."""
    with open(disc, "rb") as f:
        f.seek(0x424)
        place, size = struct.unpack(">II", f.read(8))
        f.seek(place)
        table = f.read(size)
    count = u32(table, 8)
    names, folders = count * 12, [("", count)]
    for i in range(1, count):
        while i >= folders[-1][1]:
            folders.pop()
        kind, at, size = struct.unpack_from(">III", table, i * 12)
        path = folders[-1][0] + "/" + text(table, names + (kind & 0xFFFFFF))
        if kind >> 24:
            folders.append((path, size))
        else:
            yield path[1:], at, size


def files_in(arc):
    """The files of an archive as (name, content)."""
    if arc[:4] != b"RARC":
        return
    data = u32(arc, 12) + 32
    entries, first, names = u32(arc, 40), 32 + u32(arc, 44), 32 + u32(arc, 52)
    for i in range(entries):
        at = first + i * 20
        kind, place, size = u32(arc, at + 4), u32(arc, at + 8), u32(arc, at + 12)
        if kind >> 24 & 2:
            continue
        yield text(arc, names + (kind & 0xFFFFFF)), unpacked(arc[data + place:data + place + size])


def name_list(d, at):
    return [text(d, at + u16(d, at + 6 + i * 4)) for i in range(u16(d, at))]


def expand(v, bits):
    return (v.astype(np.uint32) * 255 // ((1 << bits) - 1)).astype(np.uint8)


def rgb565(v):
    return np.stack([expand(v >> 11, 5), expand(v >> 5 & 63, 6), expand(v & 31, 5), np.full(v.shape, 255, np.uint8)], -1)


def rgb5a3(v):
    solid = np.stack([expand(v >> 10 & 31, 5), expand(v >> 5 & 31, 5), expand(v & 31, 5), np.full(v.shape, 255, np.uint8)], -1)
    clear = np.stack([expand(v >> 8 & 15, 4), expand(v >> 4 & 15, 4), expand(v & 15, 4), expand(v >> 12 & 7, 3)], -1)
    return np.where((v >> 15)[..., None] != 0, solid, clear)


def gray(i, a):
    return np.stack([i, i, i, a], -1)


def compressed(d):
    """Blocks of 4 by 4 with two colors each, four of which make a block of 8."""
    b = d.reshape(-1, 8)
    c0, c1 = b[:, 0].astype(np.uint16) << 8 | b[:, 1], b[:, 2].astype(np.uint16) << 8 | b[:, 3]
    x, y = rgb565(c0).astype(np.int32), rgb565(c1).astype(np.int32)
    more = (c0 > c1)[:, None]
    two = np.where(more, (x * 5 + y * 3) >> 3, (x + y) >> 1)
    three = np.where(more, (x * 3 + y * 5) >> 3, (x + y) >> 1)
    two[:, 3] = 255
    three[:, 3] = np.where(c0 > c1, 255, 0)
    colors = np.stack([x, y, two, three], 1).astype(np.uint8)
    picked = b[:, 4:8, None] >> np.array([6, 4, 2, 0], np.uint8) & 3
    small = colors[np.arange(len(b))[:, None, None], picked]
    return small.reshape(-1, 2, 2, 4, 4, 4).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 8, 8, 4)


def decode(kind, w, h, raw, palette_kind, palette):
    bw, bh, bits = FORMATS[kind]
    across, down = -(-w // bw), -(-h // bh)
    d = np.frombuffer(raw, np.uint8)
    if bits == 16:
        v = d.view(">u2").astype(np.uint16)
    else:
        v = np.stack([d >> 4, d & 15], -1).reshape(-1) if bits == 4 else d
    if kind == 14:
        pixels = compressed(d)
    elif kind == 6:
        b = d.reshape(-1, 2, 16, 2)
        pixels = np.stack([b[:, 0, :, 1], b[:, 1, :, 0], b[:, 1, :, 1], b[:, 0, :, 0]], -1)
    elif kind in (8, 9, 10):
        p = np.frombuffer(palette, ">u2").astype(np.uint16)
        if palette_kind == 0:
            p = gray((p & 255).astype(np.uint8), (p >> 8).astype(np.uint8))
        else:
            p = rgb565(p) if palette_kind == 1 else rgb5a3(p)
        pixels = p[np.minimum(v.astype(np.int32) & 0x3FFF, len(p) - 1)]
    elif kind in (0, 1):
        i = expand(v, 4) if kind == 0 else v
        pixels = gray(i, i)
    elif kind == 2:
        pixels = gray(expand(v & 15, 4), expand(v >> 4, 4))
    elif kind == 3:
        pixels = gray((v & 255).astype(np.uint8), (v >> 8).astype(np.uint8))
    else:
        pixels = rgb565(v) if kind == 4 else rgb5a3(v)
    return pixels.reshape(down, across, bh, bw, 4).transpose(0, 2, 1, 3, 4).reshape(down * bh, across * bw, 4)[:h, :w]


def read_image(d, at):
    """A texture by the place of its header: its name for replacements, how to decode it, and how it wraps."""
    kind, w, h = d[at], u16(d, at + 2), u16(d, at + 4)
    if kind not in FORMATS or not 0 < w <= 1024 or not 0 < h <= 1024:
        return None
    bw, bh, bits = FORMATS[kind]
    size = -(-w // bw) * -(-h // bh) * (bw * bh * bits // 8)
    place = at + struct.unpack_from(">i", d, at + 28)[0]
    raw = d[place:place + size]
    if len(raw) < size:
        return None
    name, palette = "tex1_%dx%d_%016x" % (w, h, xxh64(raw)), b""
    if kind in (8, 9, 10):
        place = at + struct.unpack_from(">i", d, at + 12)[0]
        palette = d[place:place + u16(d, at + 10) * 2]
        used = np.frombuffer(raw, np.uint8)
        if kind == 8:
            used = np.concatenate([used >> 4, used & 15])
        elif kind == 10:
            used = used.view(">u2") & 0x3FFF
        name += "_%016x" % xxh64(palette[int(used.min()) * 2:int(used.max()) * 2 + 2])
    return "%s_%d" % (name, kind), (kind, w, h, raw, d[at + 9], palette), (d[at + 6], d[at + 7])


def textures_of(d):
    """Of a model: (name of the texture, names of the materials with it, place of its header)."""
    found, users, at = [], {}, 32
    for _ in range(u32(d, 12)):
        size, kind = u32(d, at + 4), d[at:at + 4]
        if kind == b"TEX1" and u16(d, at + 8):
            names = name_list(d, at + u32(d, at + 16))
            found = [(names[i] if i < len(names) else "", i, at + u32(d, at + 12) + i * 32) for i in range(u16(d, at + 8))]
        elif kind == b"MAT3":
            start, order, names, numbers = (at + u32(d, at + o) for o in (12, 16, 20, 72))
            names = name_list(d, names)
            for i in range(min(u16(d, at + 8), len(names))):
                for k in range(8):
                    slot = u16(d, start + u16(d, order + i * 2) * 332 + 0x84 + k * 2)
                    if slot != 0xFFFF and numbers + slot * 2 + 2 <= at + size:
                        users.setdefault(u16(d, numbers + slot * 2), []).append(names[i])
        at += size
    return [(name, users.get(i, [""]), place) for name, i, place in found]


def write_tga(path, a):
    own = path + str(os.getpid())
    with open(own, "wb") as f:
        f.write(bytes([0, 0, 2] + [0] * 9) + struct.pack("<HHBB", a.shape[1], a.shape[0], 32, 0x28))
        f.write(np.ascontiguousarray(a[..., [2, 1, 0, 3]]).tobytes())
    try:
        os.replace(own, path)
    except PermissionError:  # another process has just done the same
        os.remove(own)


def read_archive(job):
    disc, path, at, size, out = job
    with open(disc, "rb") as f:
        f.seek(at)
        arc = unpacked(f.read(size))
    lines, problems = [], []
    for name, d in files_in(arc):
        try:
            if d[:4] == b"J3D2":
                found = textures_of(d)
            elif name.lower().endswith(".bti"):
                found = [(name[:-4], [""], 0)]
            else:
                continue
            for texture, materials, place in found:
                image = read_image(d, place)
                if image is None:
                    continue
                file, how, wraps = image
                target = os.path.join(out, file + ".tga")
                if not os.path.exists(target):
                    write_tga(target, decode(*how))
                for material in dict.fromkeys(materials):
                    lines.append("\t".join((file, texture, material, str(wraps[0]), str(wraps[1]), path, name)))
        except (IndexError, ValueError, struct.error) as error:
            problems.append("%s %s: %r" % (path, name, error))
    return lines, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("disc")
    parser.add_argument("out")
    parser.add_argument("archives", nargs="*", default=["*"], help="only these, * stands for anything; writes no disc.tsv")
    parser.add_argument("--jobs", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = [(args.disc, path, at, size, args.out) for path, at, size in files_on(args.disc)
            if path.lower().endswith(".arc") and any(fnmatch.fnmatchcase(path, a) for a in args.archives)]
    jobs.sort(key=lambda j: -j[3])
    lines = []
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        for found, problems in pool.map(read_archive, jobs):
            lines += found
            for problem in problems:
                print(problem)
    if args.archives == ["*"]:
        with open(os.path.join(args.out, "disc.tsv"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(sorted(lines)) + "\n")
    print("%d archives, %d textures" % (len(jobs), len({line.split("\t")[0] for line in lines})))


if __name__ == "__main__":
    sys.exit(main())
