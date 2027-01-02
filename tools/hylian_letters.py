"""The Hylian alphabet of Twilight Princess as shapes, for redrawing lettering. Used by redraw_textures.py.

It stands for the Latin letters one to one. Capitals are 137
units high from y = 28 to the line they stand on at y = 165, with x and y as in a picture."""

import re

import numpy as np

import texture_outlines

TOP, LINE = 28, 165


def stem(left, right, top, flag=24, feet=(21, 21), bottom=LINE):
    """An upright stroke with a flag to the left at its top, standing on feet."""
    def foot(x, side, length):
        if not length:
            return "L %g %g" % (x, bottom)
        points = [(x, bottom - 14), (x, bottom - 5), (x + side * 6, bottom - 3), (x + side * length, bottom - 3),
                  (x + side * length, bottom)]
        if side < 0:
            points = points[::-1]
            return "L %g %g L %g %g C %g %g %g %g %g %g" % tuple(v for p in points for v in p)
        return "L %g %g C %g %g %g %g %g %g L %g %g" % tuple(v for p in points for v in p)

    return ("M %g %g Q %g %g %g %g L %g %g " % (left - flag, top - 3, left - flag / 2, top, left + 4, top, right, top) +
            foot(right, 1, feet[1]) + " " + foot(left, -1, feet[0]) +
            " L %g %g Q %g %g %g %g Z" % (left, top + 8, left - flag * 0.6, top + 7, left - flag, top - 3))


def oval(x, y, rx, ry):
    k = 0.5523
    return ("M %g %g C %g %g %g %g %g %g C %g %g %g %g %g %g C %g %g %g %g %g %g C %g %g %g %g %g %g Z" % (
        x + rx, y, x + rx, y + ry * k, x + rx * k, y + ry, x, y + ry, x - rx * k, y + ry, x - rx, y + ry * k, x - rx, y,
        x - rx, y - ry * k, x - rx * k, y - ry, x, y - ry, x + rx * k, y - ry, x + rx, y - ry * k, x + rx, y))


def triangle(x, top, bottom, width):
    return "M %g %g L %g %g L %g %g Z" % (x, top, x + width, (top + bottom) / 2, x, bottom)


HOOK = ("M 43 {t} C 52 {a} 66 {b} 82 {c} C 79 {d} 66 {e} 48 {f} C 40 {g} 32 {h} 31 {i} L 31 146 C 31 157 40 162 53 162 "
        "C 66 162 76 158 79 148 C 68 148 60 145 55 136 C 66 139 80 138 95 137 C 95 156 80 167 53 167 C 28 167 15 158 15 143 "
        "L 15 {j} C 30 {k} 50 {l} 58 {m} C 62 {n} 62 {o} 58 {p} C 50 {p} 46 {q} 43 {t} Z")


def hook(up):
    ys = dict(t=78, a=82, b=81, c=79, d=95, e=103, f=110, g=113, h=117, i=122, j=117, k=114, l=108, m=99, n=93, o=88, p=87, q=83)
    return HOOK.format(**{key: value - up for key, value in ys.items()})


# Width, filled shapes, and holes in the shape before them as a tuple.
LETTERS = {
    "A": (144, [stem(33, 49, 79, 23), stem(98, 114, 31), triangle(61, 116, 143, 26)]),
    "B": (122, ["M 9 28 Q 20 31 35 31 L 49 31 L 49 118 C 49 134 42 143 31 146 L 33 130 L 33 39 C 22 38 14 36 9 28 Z",
                "M 49 106 C 56 99 64 97 74 97 C 96 97 108 111 108 133 C 108 156 92 170 68 170 C 50 170 38 163 36 153 "
                "C 44 159 54 162 64 161 C 84 161 92 150 92 133 C 92 115 84 106 68 106 C 60 106 54 108 49 112 L 46 110 Z"]),
    "C": (109, [hook(0)]),
    "D": (115, [stem(84, 100, 31, 25, (0, 0)),
                "M 14 135 C 19 121 34 115 52 115 C 68 115 78 118 86 124 L 86 160 C 84 140 72 122 50 122 C 34 122 22 126 14 135 Z",
                (oval(47, 148, 30, 15), oval(48, 148, 10.5, 11.5))]),
    "E": (113, [hook(9), triangle(68, 99, 129, 34)]),
    "F": (108, ["M 49 25 C 58 29 74 29 91 27 C 90 44 78 59 49 62 C 64 55 72 46 72 37 C 62 36 54 33 49 25 Z",
                "M 95 54 C 70 64 40 80 13 102 C 14 124 24 138 38 138 C 60 139 78 130 85 117 C 74 126 60 130 50 129 "
                "C 36 128 29 118 29 104 C 45 90 70 72 95 56 Z",
                "M 50 82 L 66 72 L 66 165 L 39 165 L 39 162 C 46 162 50 160 50 150 Z"]),
    "G": (150, [(oval(58, 54, 47.5, 32), oval(58, 54, 31.5, 27)), stem(60, 75, 63, 16, (22, 22)),
                "M 104 28 C 115 32 130 32 143 29 C 140 44 128 54 102 57 L 102 50 C 112 50 120 44 121 37 C 113 37 107 34 104 28 Z"]),
    "H": (134, [stem(35, 51, 31, 25, (25, 0)),
                "M 50 124 C 60 113 75 111 104 111 L 104 115 C 76 115 55 122 55 148 L 55 165 L 50 165 Z",
                "M 71 28 Q 82 31 97 31 L 111 31 L 111 103 L 95 103 L 95 39 C 83 38 76 36 71 28 Z", oval(103, 145, 22, 14)]),
    "I": (90, ["M 17 28 C 38 36 52 54 52 82 L 52 126 C 52 146 60 160 72 168 C 48 164 36 148 36 122 L 36 76 C 36 54 28 38 17 28 Z"]),
    "J": (109, ["M 10 28 Q 22 31 36 31 L 50 31 L 50 150 C 50 180 36 200 16 206 C 28 194 34 176 34 152 L 34 39 C 22 38 15 36 10 28 Z",
                oval(80, 145, 19, 15)]),
    "K": (120, ["M 9 25 Q 20 28 35 28 L 49 28 L 49 160 C 60 163 76 163 86 159 C 86 145 84 130 76 118 C 95 122 103 140 103 165 "
                "C 90 170 50 170 33 165 L 33 37 C 22 36 14 34 9 25 Z",
                "M 67 57 C 78 60 92 60 108 57 C 107 76 92 92 64 95 L 64 91 C 80 84 88 76 88 67 C 78 67 70 63 67 57 Z"]),
    "L": (124, ["M 10 25 Q 21 28 36 28 L 50 28 L 50 160 C 62 163 78 163 89 160 L 89 104 C 78 103 69 101 64 93 Q 75 96 91 96 "
                "L 105 96 L 105 165 C 90 170 50 170 34 165 L 34 37 C 22 36 15 34 10 25 Z", triangle(64, 25, 70, 49)]),
    "M": (150, [stem(34, 50, 79, 24, (22, 21)),
                "M 136 31 L 118 31 C 108 33 107 42 107 50 C 106 60 98 70 90 80 C 102 74 112 60 121 56 L 121 150 "
                "C 121 160 115 162 99 162 L 99 165 L 136 165 Z", triangle(63, 115, 145, 29)]),
    "N": (146, ["M 18 28 C 38 40 52 58 52 90 L 52 151 C 52 160 58 162 73 162 L 73 165 L 15 165 L 15 162 C 30 162 36 160 36 150 "
                "L 36 84 C 36 62 32 46 18 28 Z",
                "M 10 92 C 34 86 60 77 84 77 C 106 77 115 88 115 104 L 115 165 L 78 165 L 78 162 C 92 162 99 160 99 150 L 99 104 "
                "C 99 90 92 83 78 83 C 58 83 36 88 10 96 Z", (oval(101, 47, 36, 18.5), oval(101, 47, 12.5, 14))]),
    "O": (145, ["M 89 38 C 102 38 109 46 109 58 C 109 76 88 88 60 88 C 46 88 34 86 28 81 C 40 83 50 84 62 84 C 82 84 95 76 95 60 "
                "C 95 50 92 44 89 38 Z",
                "M 62 102 C 36 102 13 110 13 134 C 13 156 32 166 58 166 C 72 166 82 162 82 155 C 76 158 68 160 62 160 "
                "C 42 160 32 150 32 133 C 32 114 44 107 62 107 C 80 107 92 118 95 134 C 97 154 110 164 134 165 L 134 162 "
                "C 120 160 112 152 111 138 C 110 112 92 102 62 102 Z"]),
    "P": (111, [(oval(55, 57, 41.5, 32), oval(55, 57, 27.5, 27)),
                "M 54 59 C 66 64 72 74 69 84 C 65 93 54 95 48 98 L 48 151 C 48 160 54 162 69 162 L 69 165 L 10 165 L 10 162 "
                "C 26 162 32 160 32 150 L 32 97 C 42 95 52 90 56 82 C 60 74 58 66 54 59 Z"]),
    "Q": (109, [(oval(55, 56, 42, 26), oval(56, 56, 25, 21)),
                "M 58 5 C 66 9 78 9 90 6 C 88 22 74 28 58 30 C 44 34 46 56 58 66 C 70 74 87 72 87 92 L 87 165 L 50 165 L 50 162 "
                "C 66 162 72 160 72 150 L 72 96 C 72 84 62 82 50 74 C 32 62 28 38 42 28 C 54 24 68 22 69 13 C 64 13 60 10 58 5 Z"]),
    "R": (143, ["M 9 28 Q 20 31 36 31 L 50 31 L 50 112 C 50 140 36 158 15 165 C 28 152 34 136 34 112 L 34 39 C 22 38 14 36 9 28 Z",
                "M 60 31 L 104 31 C 120 31 130 40 130 56 L 130 104 C 130 122 120 132 96 132 L 57 132 L 57 128 L 90 128 "
                "C 108 128 114 122 114 106 L 114 56 C 114 42 108 36 92 36 L 60 36 Z", triangle(61, 49, 85, 34)]),
    "S": (120, ["M 103 28 C 100 38 88 41 76 39 C 60 36 50 32 40 33 C 28 34 28 48 30 60 C 38 82 60 94 90 95 L 107 95 L 107 140 "
                "C 107 160 92 169 64 169 C 46 169 34 166 26 163 L 26 159 C 40 161 52 162 62 162 C 80 162 91 156 91 140 L 91 102 "
                "C 60 102 30 88 18 60 C 10 38 20 24 40 24 C 56 24 68 30 82 30 C 90 30 98 28 103 28 Z", oval(52, 130, 21, 15)]),
    "T": (120, [stem(42, 58, 31, 23),
                "M 11 60 L 58 60 C 80 58 92 48 92 40 C 80 42 72 37 69 30 C 80 35 94 35 108 31 C 106 50 90 62 60 65 L 11 64 Z"]),
    "U": (119, [stem(37, 52, 28, 24, (22, 22)),
                "M 65 25 Q 76 28 92 28 L 105 28 L 105 108 C 105 130 88 137 66 137 C 48 137 34 134 28 131 L 28 129 "
                "C 40 132 52 132 64 131 C 82 130 90 120 90 104 L 90 36 C 78 36 70 33 65 25 Z"]),
    "V": (129, [oval(34, 75, 20, 13), "M 13 96 C 22 99 34 98 50 97 L 59 165 L 34 165 L 34 162 C 44 162 45 158 43 148 L 36 106 "
                "C 24 105 16 102 13 96 Z",
                "M 80 30 L 96 30 C 106 31 112 29 118 28 C 116 36 106 39 95 38 L 88 140 C 87 154 92 161 110 162 L 110 165 L 72 165 Z"]),
    "W": (205, [stem(30, 46, 31, 25, (22, 22)),
                "M 113 37 L 113 146 C 113 158 106 162 90 162 L 90 165 L 150 165 L 150 162 C 134 162 128 158 128 146 L 128 37 "
                "C 170 24 206 10 210 -2 L 183 -2 C 165 14 135 30 113 37 Z", "M 76 102 L 94 131 L 59 131 Z"]),
    "X": (100, [("M 13 25 Q 25 28 38 28 L 51 28 L 51 146 C 70 134 80 122 76 117 C 66 116 58 112 55 105 Q 66 108 80 108 L 93 108 "
                 "C 94 132 70 156 44 164 C 20 170 5 158 5 140 C 5 120 18 108 36 108 L 36 36 C 24 35 17 32 13 25 Z",
                 "M 36 121 C 26 122 18 130 18 140 C 18 150 26 155 36 155 Z")]),
    "Y": (92, [stem(24, 40, 90, 22, (11, 22)), "M 36 90 C 46 82 66 58 67 50 L 66 35 C 76 34 84 30 89 26 C 88 46 66 74 40 93 Z"]),
    "Z": (96, ["M 20 63 Q 30 65 42 65 L 57 64 C 56 100 30 140 2 165 C 18 136 34 100 36 72 C 28 71 22 68 20 63 Z",
               "M 45 26 C 56 29 70 29 81 27 C 80 42 62 52 36 51 L 36 48 C 48 47 58 42 61 34 C 54 33 48 30 45 26 Z",
               (oval(68, 153, 27, 16), oval(68, 153, 9.5, 12))]),
}


def points(path):
    """The corners of a closed path, curves in short steps."""
    out = []
    t = np.linspace(0, 1, 9)[1:, None]
    for kind, numbers in re.findall(r"([MLQC])([^MLQCZ]*)", path):
        p = np.array([float(v) for v in numbers.split()]).reshape(-1, 2)
        if kind in "ML":
            out += list(p)
        elif kind == "Q":
            out += list((1 - t) ** 2 * out[-1] + 2 * t * (1 - t) * p[0] + t * t * p[1])
        else:
            out += list((1 - t) ** 3 * out[-1] + 3 * t * (1 - t) ** 2 * p[0] + 3 * t * t * (1 - t) * p[1] + t ** 3 * p[2])
    return np.array(out)


def draw(letter, shape, place):
    """One letter as a mask from 0 to 1. place turns its points, an n x 2 array, into pixels."""
    total = np.zeros(shape, np.float32)
    for part in LETTERS[letter][1]:
        loops = [place(points(path)) for path in (part if isinstance(part, tuple) else (part,))]
        left, top = (max(int(v) - 1, 0) for v in loops[0].min(0))
        right, bottom = (min(int(v) + 2, n) for v, n in zip(loops[0].max(0), shape[::-1]))
        if left >= right or top >= bottom:
            continue
        masks = [texture_outlines.fill([loop - [left, top]], (bottom - top, right - left)) for loop in loops]
        window = total[top:bottom, left:right]
        np.maximum(window, masks[0] * (1 - masks[1]) if len(masks) > 1 else masks[0], out=window)
    return total


def width(letter):
    return LETTERS[letter][0]
