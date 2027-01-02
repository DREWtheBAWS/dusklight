"""Turns the shapes in a small picture into exact outlines: straight lines and circle arcs that meet in sharp corners.

Enlarging a symbol by smoothing melts its corners. Here the border between light and dark is followed between the
pixels, cut into as few lines and arcs as explain it, and filled again at any size. Used by redraw_textures.py."""

import numpy as np


def contours(field, level):
    """Closed loops where field crosses level, as lists of points in pixels, higher values on the left. What touches
    the rim of the picture is closed along it."""
    f = np.pad(field.astype(np.float64) - level, 1, constant_values=-1.0)
    f[f == 0] = 1e-9
    inside = f > 0
    code = (inside[:-1, :-1] * 1 + inside[:-1, 1:] * 2 + inside[1:, 1:] * 4 + inside[1:, :-1] * 8)
    # Crossing points on the edges of a cell: top, right, bottom, left.
    ends = {1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)], 6: [(0, 2)], 7: [(3, 2)], 8: [(2, 3)], 9: [(2, 0)],
            11: [(2, 1)], 12: [(1, 3)], 13: [(1, 0)], 14: [(0, 3)]}
    following = {}
    ys, xs = np.nonzero((code > 0) & (code < 15))

    def key(x, y, side):
        return (x, y, 0) if side == 0 else (x + 1, y, 1) if side == 1 else (x, y + 1, 0) if side == 2 else (x, y, 1)

    for y, x in zip(ys.tolist(), xs.tolist()):
        c = int(code[y, x])
        if c in (5, 10):
            middle = f[y:y + 2, x:x + 2].sum() > 0
            pairs = ([(1, 0), (3, 2)] if middle else [(3, 0), (1, 2)]) if c == 5 else \
                    ([(0, 3), (2, 1)] if middle else [(0, 1), (2, 3)])
        else:
            pairs = ends[c]
        for a, b in pairs:
            following[key(x, y, a)] = key(x, y, b)

    def point(k):
        x, y, upright = k
        a, b = f[y, x], f[y + 1, x] if upright else f[y, x + 1]
        t = a / (a - b)
        return (x - 1, y - 1 + t) if upright else (x - 1 + t, y - 1)

    loops = []
    while following:
        start, k = following.popitem()
        loop = [start]
        while k != start and k in following:
            loop.append(k)
            k = following.pop(k)
        if len(loop) >= 4:
            loops.append(np.array([point(k) for k in loop]))
    return loops


def area(loop):
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def evenly(loop, step):
    """Points at even distances along a loop."""
    closed = np.vstack([loop, loop[:1]])
    lengths = np.hypot(*np.diff(closed, axis=0).T)
    at = np.concatenate([[0], np.cumsum(lengths)])
    n = max(int(round(at[-1] / step)), 8)
    s = np.arange(n) * at[-1] / n
    return np.stack([np.interp(s, at, closed[:, c]) for c in (0, 1)], 1)


class Sums:
    """Running sums, so that any stretch of points gets its best line and circle at once."""

    def __init__(self, p):
        x, y = p[:, 0], p[:, 1]
        z = x * x + y * y
        self.s = np.vstack([np.zeros(10), np.cumsum(np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, z * x, z * y,
                                                              z * z, z], 1), axis=0)])

    def fit(self, i, j):
        """Squared distances to line and circle, summed over the points i to j - 1; arrays welcome."""
        n, x, y, xx, xy, yy, zx, zy, zz, z = (self.s[j] - self.s[i]).T
        mx, my = x / n, y / n
        cxx, cxy, cyy = xx - n * mx * mx, xy - n * mx * my, yy - n * my * my
        half, diff = (cxx + cyy) / 2, np.sqrt(((cxx - cyy) / 2) ** 2 + cxy ** 2)
        line = np.maximum(half - diff, 0)
        angle = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
        # Circle through z = 2ax + 2by + c, around the middle of the points.
        mz = z / n
        czx, czy, czz = zx - n * mz * mx, zy - n * mz * my, zz - n * mz * mz
        det = cxx * cyy - cxy ** 2
        safe = np.where(np.abs(det) < 1e-9, 1, det)
        a, b = (czx * cyy - czy * cxy) / safe / 2, (czy * cxx - czx * cxy) / safe / 2
        r2 = mz - 2 * a * mx - 2 * b * my + a * a + b * b
        r = np.sqrt(np.maximum(r2, 1e-6))
        rest = np.maximum(czz - 4 * (a * czx + b * czy) + 4 * (a * a * cxx + 2 * a * b * cxy + b * b * cyy), 0)
        circle = np.where((np.abs(det) < 1e-9) | (r > 400), 1e9, rest / (4 * np.maximum(r * r, 1e-6)))
        return line, circle, (mx, my, angle), (a, b, r)


def simplify(p, loose, step, reach=90):
    """Cuts a loop into lines and arcs up to reach pixels long. loose: how far the original pixels may be off, in pixels."""
    n = len(p)
    # Start where the loop bends most, which is where a cut belongs anyway.
    w = max(int(round(1.6 / step)), 1)
    a, b = p - np.roll(p, w, 0), np.roll(p, -w, 0) - p
    turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    first = int(np.argmax(turn))
    p = np.roll(p, -first, 0)
    sums = Sums(p)
    longest = min(n, int(reach / step))
    shortest = max(int(round(1.4 / step)), 3)
    spare = int(round(1.2 / step))  # points at a corner that the blur of the original cut off
    best = np.full(n + 1, np.inf)
    best[0] = 0
    back = [None] * (n + 1)
    unit = step / (loose * loose)
    for j in range(shortest, n + 1):
        i = np.arange(max(j - longest, 0), j - shortest + 1)
        line, circle, _, arc = sums.fit(i, j)
        line_cost = line * unit + 6.5
        span = (j - i) * step / np.maximum(arc[2], 1e-3)
        arc_cost = circle * unit + 9.5 + np.where(span > 6.6, 50, 0) + np.where(arc[2] < 0.7, 20, 0)
        is_arc = arc_cost < line_cost
        cost = np.where(is_arc, arc_cost, line_cost)
        for gap in range(spare + 1):
            start = i - gap
            ok = start >= 0
            if not ok.any():
                continue
            total = np.where(ok, best[np.maximum(start, 0)], np.inf) + cost + gap * step * 0.9
            k = int(np.argmin(total))
            if total[k] < best[j]:
                best[j] = total[k]
                back[j] = (int(i[k]), int(start[k]), bool(is_arc[k]))
    if back[n] is None:
        return [p]
    pieces, j = [], n
    while j > 0:
        i, start, is_arc = back[j]
        _, _, line, arc = sums.fit(np.array([i]), np.array([j]))
        v = [float(c[0]) for c in (arc if is_arc else line)]
        if not is_arc and (j - i) * step > 4:
            # Nearly level or upright is meant to be just that.
            quarter = np.pi / 2
            snapped = round(v[2] / quarter) * quarter
            if abs(v[2] - snapped) < 0.07:
                v[2] = snapped
        pieces.append((i, j, v, is_arc))
        j = start
    return p, pieces[::-1]


def onto(q, piece):
    """Nearest point of a line or circle, and the direction there."""
    _, _, v, is_arc = piece
    if is_arc:
        d = np.array([q[0] - v[0], q[1] - v[1]])
        d = d / max(np.hypot(*d), 1e-9)
        return np.array([v[0] + d[0] * v[2], v[1] + d[1] * v[2]]), np.array([-d[1], d[0]])
    t = np.array([np.cos(v[2]), np.sin(v[2])])
    m = np.array([v[0], v[1]])
    return m + t * np.dot(q - m, t), t


def corner(p, one, two):
    """Where two neighbouring pieces meet."""
    n = len(p)
    a, b = p[(one[1] - 1) % n], p[two[0] % n]
    q = (a + b) / 2
    for _ in range(12):
        x, s = onto(q, one)
        y, t = onto(q, two)
        cross = s[0] * t[1] - s[1] * t[0]
        if abs(cross) < 0.3:
            # Running into each other smoothly.
            return (onto(q, one)[0] + onto(q, two)[0]) / 2
        d = y - x
        q = x + s * (d[0] * t[1] - d[1] * t[0]) / cross
    return q if np.hypot(*(q - (a + b) / 2)) < 2.8 else (a + b) / 2


def polygon(p, pieces):
    """The finished outline as points, arcs in small steps."""
    if len(pieces) == 1:
        _, _, v, is_arc = pieces[0]
        if is_arc:
            a = np.linspace(0, 2 * np.pi, max(int(v[2] * 8), 24), endpoint=False)
            loop = np.stack([v[0] + v[2] * np.cos(a), v[1] + v[2] * np.sin(a)], 1)
            return loop if area(loop) * area(p) > 0 else loop[::-1]
        return p
    corners = [corner(p, pieces[i - 1], pieces[i]) for i in range(len(pieces))]
    out = []
    for i, (first, last, v, is_arc) in enumerate(pieces):
        start, end = corners[i], corners[(i + 1) % len(pieces)]
        out.append(start)
        if is_arc:
            middle = p[(first + last) // 2 % len(p)]
            angles = [np.arctan2(q[1] - v[1], q[0] - v[0]) for q in (start, middle, end)]
            one = (angles[1] - angles[0] + np.pi) % (2 * np.pi) - np.pi
            two = (angles[2] - angles[1] + np.pi) % (2 * np.pi) - np.pi
            # Less than half a turn either side of the middle.
            sweep = one + two
            steps = max(int(abs(sweep) * v[2] * 4), 2)
            # Ends move to where the neighbours are.
            r0, r1 = (np.hypot(q[0] - v[0], q[1] - v[1]) for q in (start, end))
            for t in np.linspace(0, 1, steps + 1)[1:-1]:
                edge = np.clip(min(t, 1 - t) * steps / 6, 0, 1)
                r = v[2] + (1 - edge) * ((r0 if t < 0.5 else r1) - v[2])
                a = angles[0] + sweep * t
                out.append(np.array([v[0] + r * np.cos(a), v[1] + r * np.sin(a)]))
    return np.array(out)


def fill(loops, shape):
    """Share of each pixel that is inside, from 0 to 1."""
    h, w = shape
    rows = np.zeros((h, w + 2))
    for loop in loops:
        x0, y0 = loop[:, 0], loop[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        for ax, ay, bx, by in zip(x0.tolist(), y0.tolist(), x1.tolist(), y1.tolist()):
            if ay == by:
                continue
            sign = 1.0 if ay < by else -1.0
            if ay > by:
                ax, ay, bx, by = bx, by, ax, ay
            slope = (bx - ax) / (by - ay)
            if ay < 0:
                ax, ay = ax - ay * slope, 0.0
            y = int(ay)
            x = ax
            while y < min(h, int(np.ceil(by))):
                top, bottom = max(ay, y), min(by, y + 1)
                dy = bottom - top
                nx = x + slope * dy
                lo, hi = (x, nx) if x < nx else (nx, x)
                lo, hi = min(max(lo, 0.0), w), min(max(hi, 0.0), w)
                d = sign * dy
                left = int(lo)
                row = rows[y]
                if hi <= left + 1:
                    m = (lo + hi) / 2 - left
                    row[left] += d * (1 - m)
                    row[left + 1] += d * m
                else:
                    # Spread over the pixels the line passes in this row.
                    s = 1 / (hi - lo)
                    a = 0.5 * s * (left + 1 - lo) ** 2
                    row[left] += d * a
                    last = int(np.ceil(hi))
                    if last == left + 2:
                        b = 0.5 * s * (hi - left - 1) ** 2
                        row[left + 1] += d * (1 - a - b)
                        row[left + 2] += d * b
                    else:
                        a1 = s * (left + 1.5 - lo)
                        row[left + 1] += d * (a1 - a)
                        for c in range(left + 2, last - 1):
                            row[c] += d * s
                        a2 = a1 + (last - left - 3) * s
                        b = 0.5 * s * (hi - last + 1) ** 2
                        row[last - 1] += d * (1 - a2 - b)
                        row[last] += d * b
                x = nx
                y += 1
    return np.clip(np.abs(np.cumsum(rows, 1)[:, :w]), 0, 1).astype(np.float32)


def stroke(points, widths, shape):
    """A line drawn with a brush through the points, as wide there as widths say, from 0 to 1. All in pixels."""
    p = np.array(points, np.float64)
    ends = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    wide = np.interp(np.arange(0, len(p) - 1 + 1e-9, 1 / 12), np.linspace(0, len(p) - 1, len(widths)), widths)
    line = []
    for a, b, c, d in zip(ends, ends[1:], ends[2:], ends[3:]):
        for u in np.arange(12) / 12:
            line.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3))
    line.append(p[-1])
    far = np.full(shape, -1e3, np.float32)
    for (x0, y0), (x1, y1), w0, w1 in zip(line, line[1:], wide, wide[1:]):
        r = max(w0, w1) / 2 + 2
        left, right = max(int(min(x0, x1) - r), 0), min(int(max(x0, x1) + r) + 1, shape[1])
        top, bottom = max(int(min(y0, y1) - r), 0), min(int(max(y0, y1) + r) + 1, shape[0])
        if left >= right or top >= bottom:
            continue
        y, x = np.mgrid[top:bottom, left:right] + 0.5
        dx, dy = x1 - x0, y1 - y0
        u = np.clip(((x - x0) * dx + (y - y0) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
        d = (w0 + (w1 - w0) * u) / 2 - np.hypot(x - x0 - u * dx, y - y0 - u * dy)
        far[top:bottom, left:right] = np.maximum(far[top:bottom, left:right], d)
    return np.clip(far + 0.5, 0, 1)


def read(field, p):
    h, w = field.shape
    x, y = np.clip(p[:, 0], 0, w - 1.001), np.clip(p[:, 1], 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    u, v = x - i, y - j
    return ((field[j, i] * (1 - u) + field[j, i + 1] * u) * (1 - v) +
            (field[j + 1, i] * (1 - u) + field[j + 1, i + 1] * u) * v)


def contrast(field, p):
    """How much the two sides of an outline differ, and how sure that is all along it."""
    ahead, behind = np.roll(p, -2, 0), np.roll(p, 2, 0)
    d = ahead - behind
    d = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]
    side = np.stack([d[:, 1], -d[:, 0]], 1) * 1.3
    return np.abs(read(field, p + side) - read(field, p - side))


def drift(p, loop):
    """How far the finished outline strays from the original's, at most, in pixels."""
    a, d = loop, np.roll(loop, -1, 0) - loop
    length = np.maximum((d * d).sum(1), 1e-12)
    worst = 0.0
    for part in np.array_split(p, max(len(p) // 256, 1)):
        v = part[:, None] - a[None]
        t = np.clip((v * d).sum(-1) / length, 0, 1)
        worst = max(worst, float(np.sqrt(((v - t[..., None] * d) ** 2).sum(-1).min(1).max())))
    for q in np.array_split(loop, max(len(loop) // 256, 1)):
        worst = max(worst, float(np.sqrt(((q[:, None] - p[None]) ** 2).sum(-1).min(1).max())) - 0.25)
    return worst


def soften(p, step, wide=None):
    """Takes the steps out of a loop without shrinking it. The pixels of the original are no part of its design."""
    wide = wide or (0.6 if abs(area(p)) < 10 else 1.1)
    reach = int(round(3 * wide / step))
    weights = np.exp(-(np.arange(-reach, reach + 1) * step / wide) ** 2 / 2)
    weights /= weights.sum()

    def average(a):
        return sum(w * np.roll(a, i, 0) for i, w in zip(range(-reach, reach + 1), weights))

    q = average(p)
    return q + average(p - q)


def steady(p, step):
    """Long stretches that are straight or round but for the steps and grain of the original become exactly that."""
    result = simplify(p, 0.55, step, 200)
    if not isinstance(result, tuple):
        return p
    p, pieces = result
    q = p.copy()
    for piece in pieces:
        first, last, v, is_arc = piece
        if (last - first) * step < 12 or (is_arc and v[2] < 5):
            continue
        end = int(round(1.0 / step))
        at = np.arange(first + end, last - end)
        flat = np.array([onto(a, piece)[0] for a in p[at]])
        off = np.hypot(*(flat - p[at]).T)
        if off.max() < 0.95 and np.sqrt((off ** 2).mean()) < 0.5:
            q[at] = flat
    return q


def finished(p, loose, step):
    """Lines and arcs if they stay true to the original. Small things like letters may stray less, and where no lines
    and arcs fit, the outline is only smoothed."""
    size = abs(area(p))
    if len(p) * step > 30:
        p = steady(p, step)
    limit = min(0.18 + 0.045 * np.sqrt(size), 0.85)
    for tight in (loose, loose * 0.5):
        result = simplify(p, tight, step)
        if isinstance(result, tuple):
            loop = polygon(*result)
            if len(loop) > 2 and drift(result[0], loop) < limit:
                return loop
    return soften(p, step)


def redraw(field, level, scale, loose=0.3, smallest=2.5, step=0.5, clear=0.0, curved=False):
    """The part of a picture above level, as a clean shape scale times the size. Specks below smallest pixels go, and
    outlines where the two sides differ by less than clear, which are grain and not a design. curved: for what has no
    sharp corners, like bent metal."""
    h, w = field.shape
    loops = []
    for loop in contours(field, level):
        if abs(area(loop)) < smallest:
            continue
        p = evenly(loop, step)
        if clear and np.mean(contrast(field, p)) < clear * (1.5 if abs(area(loop)) < 9 else 1):
            continue
        if curved:
            p = soften(steady(p, step), step, 1.3 if abs(area(p)) > 30 else 0.9)
        else:
            p = finished(p, loose, step)
        loops.append((p + 0.5) * scale)
    return fill(loops, (h * scale, w * scale))
