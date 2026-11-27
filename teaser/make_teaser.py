#!/usr/bin/env python3
"""82-second teaser for Articulation in Prime, paced like a NeurIPS teaser.

0:00 Hook and title
0:08 The problem
0:21 Method
0:44 One hinge
0:59 Benchmark, comparisons, outro
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/home/aartykov/project4/AiP")
FONT_DIR = ROOT / "teaser" / "fonts"
CLIP_DIR = ROOT / "teaser" / "cache"
QUAL_DIR = Path("/tmp/aip_teaser_cache/qual")
PREVIEW = ROOT / "teaser" / "preview"
OUT = ROOT / "aip_teaser.mp4"

W, H, FPS = 1440, 810, 30
DURATION = 82.0
NFRAMES = int(DURATION * FPS)

WHITE = (255, 255, 255)
INK = (15, 23, 42)
MUTE = (100, 116, 139)
SOFT = (148, 163, 184)
ACCENT = (30, 77, 123)
WARM = (180, 83, 9)
WARM_DEEP = (154, 52, 18)
PILL_BLUE = (231, 240, 250)
PILL_WARM = (255, 237, 213)
LINE = (226, 232, 240)
CARD = (255, 255, 255)
WARM_BG = (247, 245, 242)
TRACK = (241, 245, 249)
BAR = (203, 213, 225)
RED = (220, 38, 38)
BLUE = np.array([37, 99, 235], np.float32)
GREEN = np.array([22, 163, 74], np.float32)

PROJECT_URL = "https://aartykov.github.io/Articulation-in-Prime/"
PROJECT_LABEL = "aartykov.github.io/Articulation-in-Prime"

ROWS = {
    "excav": (4, 216),
    "chair": (220, 456),
    "globe": (460, 652),
    "slide": (668, 856),
    "box": (880, 1056),
}
COLS = {
    "input": (0, 310),
    "gt": (340, 510),
    "ours": (598, 774),
    "v2a": (840, 1026),
    "aa": (1090, 1258),
    "reart": (1338, 1522),
    "arti": (1594, 1778),
}
GUTTER = {
    "box": (507, 605),
    "chair": (481, 620),
    "excav": (480, 597),
    "globe": (530, 626),
    "slide": (537, 639),
}

_FONTS: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _FONTS:
        path = {
            "d": FONT_DIR / "InterDisplay-Bold.otf",
            "b": FONT_DIR / "Inter-Bold.otf",
            "s": FONT_DIR / "Inter-SemiBold.otf",
            "m": FONT_DIR / "Inter-Medium.otf",
            "r": FONT_DIR / "Inter-Regular.otf",
        }[kind]
        _FONTS[key] = ImageFont.truetype(str(path), size)
    return _FONTS[key]


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ease(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def lerp(a, b, t):
    return a + (b - a) * t


def fade_in(t, t0, dur=0.45):
    return ease((t - t0) / dur)


def fade_out(t, t1, dur=0.35):
    return 1 - ease((t - (t1 - dur)) / dur)


def window(t, t0, t1, din=0.4, dout=0.35):
    return clamp(fade_in(t, t0, din) * fade_out(t, t1, dout))


class Frame:
    def __init__(self, bg=WHITE):
        self.arr = np.empty((H, W, 3), np.uint8)
        self.arr[:] = bg
        self.im = Image.fromarray(self.arr)
        self.draw = ImageDraw.Draw(self.im)

    def text(self, xy, text, kind, size, fill, anchor="mm"):
        self.draw.text(xy, text, font=font(kind, size), fill=fill, anchor=anchor)

    def width(self, text, kind, size):
        return font(kind, size).getlength(text)

    def rich(self, xy, spans, anchor="mm"):
        """spans: (text, kind, size, color)."""
        widths = [self.width(t, k, s) for t, k, s, _ in spans]
        total = sum(widths)
        x, y = xy
        if anchor == "mm":
            x -= total / 2
        elif anchor == "rm":
            x -= total
        for (t, k, s, c), w in zip(spans, widths):
            self.draw.text((x, y), t, font=font(k, s), fill=c, anchor="lm")
            x += w
        return total

    def pill(self, cx, cy, text, fg, bg, kind="s", size=18, pad_x=18, pad_y=8, tracking=1.4):
        fnt = font(kind, size)
        if tracking:
            tw = sum(fnt.getlength(ch) + tracking for ch in text) - tracking
        else:
            tw = fnt.getlength(text)
        th = size
        box = [cx - tw / 2 - pad_x, cy - th / 2 - pad_y, cx + tw / 2 + pad_x, cy + th / 2 + pad_y]
        self.draw.rounded_rectangle(box, radius=(th + 2 * pad_y) / 2, fill=bg)
        x = cx - tw / 2
        for ch in text:
            self.draw.text((x, cy), ch, font=fnt, fill=fg, anchor="lm")
            x += fnt.getlength(ch) + tracking
        return box

    def rounded_fill(self, box, radius, fill, outline=None, width=2):
        self.draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)

    def paste_contain(self, img, box, radius=18, bg=WHITE, outline=LINE, border=2):
        x0, y0, x1, y1 = [int(v) for v in box]
        tw, th = x1 - x0, y1 - y0
        if tw < 4 or th < 4:
            return
        src = img.copy()
        src.thumbnail((tw - 8, th - 8), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (tw, th), bg)
        card.paste(src, ((tw - src.width) // 2, (th - src.height) // 2))
        mask = Image.new("L", (tw, th), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw - 1, th - 1), radius, fill=255)
        self.im.paste(card, (x0, y0), mask)
        if outline and border:
            self.draw.rounded_rectangle((x0, y0, x1, y1), radius, outline=outline, width=border)

    def line(self, p0, p1, fill, width=4):
        self.draw.line([p0, p1], fill=fill, width=width)

    def arrow(self, p0, p1, fill, width=5, head=16):
        self.line(p0, p1, fill, width)
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        h1 = (p1[0] + head * math.cos(ang + 2.55), p1[1] + head * math.sin(ang + 2.55))
        h2 = (p1[0] + head * math.cos(ang - 2.55), p1[1] + head * math.sin(ang - 2.55))
        self.draw.polygon([p1, h1, h2], fill=fill)

    def cover(self, alpha, color=WHITE):
        if alpha <= 0.01:
            return
        overlay = Image.new("RGB", (W, H), color)
        self.im = Image.blend(self.im, overlay, clamp(alpha))
        self.arr = np.asarray(self.im)
        self.draw = ImageDraw.Draw(self.im)


def paint_points(im, uv, rgb, clip=None, rad=1):
    if len(uv) == 0:
        return
    w, h = im.size
    color = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    x = np.rint(uv[:, 0]).astype(np.int32)
    y = np.rint(uv[:, 1]).astype(np.int32)
    col = np.clip(rgb, 0, 255).astype(np.uint8)
    offsets = [(0, 0), (1, 0), (0, 1), (1, 1)]
    if rad >= 2:
        offsets += [(-1, 0), (0, -1), (-1, -1), (2, 0), (0, 2), (1, -1), (-1, 1)]
    for dx, dy in offsets:
        xx = x + dx
        yy = y + dy
        m = (xx >= 1) & (xx < w - 1) & (yy >= 1) & (yy < h - 1)
        if clip is not None:
            x0, y0, x1, y1 = clip
            m &= (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
        if not np.any(m):
            continue
        color[yy[m], xx[m]] = col[m]
        mask[yy[m], xx[m]] = 255
    im.paste(Image.fromarray(color, "RGB"), (0, 0), Image.fromarray(mask, "L"))


def tight_crop(im, pad=8, thresh=242):
    a = np.asarray(im)
    m = a.min(axis=2) < thresh
    ys, xs = np.where(m)
    if len(xs) < 12:
        return im
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(im.width, int(xs.max()) + pad + 1)
    y1 = min(im.height, int(ys.max()) + pad + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return im
    return im.crop((x0, y0, x1, y1))


def box_cloud(a, b, c, n=40):
    """Point shell of a superquadric in the box limit, the shape used as a part."""
    nz = max(10, n // 3)
    ys = np.linspace(-b, b, n)
    xs = np.linspace(-a, a, n)
    zs = np.linspace(-c, c, nz)
    grids = []
    y, z = np.meshgrid(ys, zs, indexing="xy")
    for s in (1.0, -1.0):
        grids.append(np.stack([np.full_like(y, s * a), y, z], -1).reshape(-1, 3))
    x, z = np.meshgrid(xs, zs, indexing="xy")
    for s in (1.0, -1.0):
        grids.append(np.stack([x, np.full_like(x, s * b), z], -1).reshape(-1, 3))
    x, y = np.meshgrid(xs, ys, indexing="xy")
    for s in (1.0, -1.0):
        grids.append(np.stack([x, y, np.full_like(x, s * c)], -1).reshape(-1, 3))
    pts = np.concatenate(grids).astype(np.float32)
    scale = np.array([a, b, c], np.float32)
    dominant = np.argmax(np.abs(pts) / scale, axis=1)
    nrm = np.zeros_like(pts)
    for axis in range(3):
        sel = dominant == axis
        nrm[sel, axis] = np.sign(pts[sel, axis])
    nrm[np.linalg.norm(nrm, axis=1) < 0.5] = np.array([0, 0, 1], np.float32)
    return pts, nrm


def rot_x(pts, ang, origin=None):
    p = pts.copy()
    if origin is not None:
        p -= origin
    c, s = math.cos(ang), math.sin(ang)
    y, z = p[:, 1].copy(), p[:, 2].copy()
    p[:, 1] = c * y - s * z
    p[:, 2] = s * y + c * z
    if origin is not None:
        p += origin
    return p


def view_transform(pts, yaw, pitch):
    c, s = math.cos(yaw), math.sin(yaw)
    x = c * pts[:, 0] + s * pts[:, 1]
    y = -s * pts[:, 0] + c * pts[:, 1]
    z = pts[:, 2]
    cp, sp = math.cos(pitch), math.sin(pitch)
    y2 = cp * y - sp * z
    z2 = sp * y + cp * z
    return np.stack([x, y2, z2], 1)


def render_parts(im, parts, yaw, pitch, dist, cx, cy, scale, alpha=1.0, clip=None, rad=1, cull=True):
    """parts: list of (pts Nx3, nrm Nx3, color float3). Already in world frame."""
    if alpha <= 0.02:
        return None
    light = np.array([0.25, 0.55, 0.79], np.float32)
    light /= np.linalg.norm(light)
    uvs = []
    cols = []
    depths = []
    for pts, nrm, color in parts:
        pv = view_transform(pts, yaw, pitch)
        nv = view_transform(nrm, yaw, pitch)
        facing = nv[:, 2]
        if cull:
            keep = facing > 0.02
            pv, nv, facing = pv[keep], nv[keep], facing[keep]
        if len(pv) == 0:
            continue
        shade = np.clip(nv @ light, 0, 1)
        shade = 0.38 + 0.62 * np.power(shade, 0.85)
        rgb = color[None, :] * shade[:, None]
        if alpha < 0.999:
            rgb = 255 * (1 - alpha) + rgb * alpha
        z = pv[:, 2] + dist
        u = cx + scale * pv[:, 0] / z
        v = cy - scale * pv[:, 1] / z
        uvs.append(np.stack([u, v], 1))
        cols.append(rgb)
        depths.append(z)
    if not uvs:
        return None
    uv = np.concatenate(uvs)
    rgb = np.concatenate(cols)
    depth = np.concatenate(depths)
    order = np.argsort(-depth)
    paint_points(im, uv[order], rgb[order], clip=clip, rad=rad)
    return uv[order], depth[order]


def project_point(p, yaw, pitch, dist, cx, cy, scale):
    v = view_transform(np.asarray(p, np.float32).reshape(1, 3), yaw, pitch)[0]
    z = v[2] + dist
    return (cx + scale * v[0] / z, cy - scale * v[1] / z)


# Geometry: a box body and a lid on a revolute hinge along X.
BASE_PTS, BASE_NRM = box_cloud(1.02, 0.62, 0.22, n=36)
LID_LOCAL, LID_NRM0 = box_cloud(0.98, 0.58, 0.055, n=28)
LID_CLOSED_CENTER = np.array([0, 0, 0.275], np.float32)
HINGE = np.array([0, -0.58, 0.22], np.float32)
RNG = np.random.default_rng(7)
DUST = RNG.normal(scale=[1.3, 0.9, 0.7], size=(8000, 3)).astype(np.float32)


def box_parts(angle, assemble=1.0, partial=False, flicker=0.0, frame_i=0):
    lid_pts = LID_LOCAL + LID_CLOSED_CENTER
    lid_pts = rot_x(lid_pts, angle, HINGE)
    lid_nrm = rot_x(LID_NRM0, angle, None)
    base_pts = BASE_PTS
    base_nrm = BASE_NRM
    if assemble < 0.999:
        base_pts = DUST[: len(base_pts)] * (1 - assemble) + base_pts * assemble
        lid_pts = DUST[len(base_pts) : len(base_pts) + len(lid_pts)] * (1 - assemble) + lid_pts * assemble
    if partial:
        base_keep = base_pts[:, 1] > -0.05
        lid_keep = lid_pts[:, 1] > -0.02
        base_pts, base_nrm = base_pts[base_keep], base_nrm[base_keep]
        lid_pts, lid_nrm = lid_pts[lid_keep], lid_nrm[lid_keep]
        if flicker > 0:
            rng = np.random.default_rng(1000 + frame_i)
            if len(base_pts):
                m = rng.random(len(base_pts)) > flicker
                base_pts, base_nrm = base_pts[m], base_nrm[m]
            if len(lid_pts):
                m = rng.random(len(lid_pts)) > flicker * 0.7
                lid_pts, lid_nrm = lid_pts[m], lid_nrm[m]
            jitter = 0.035
            if len(base_pts):
                base_pts = base_pts + rng.normal(scale=jitter, size=base_pts.shape).astype(np.float32)
            if len(lid_pts):
                lid_pts = lid_pts + rng.normal(scale=jitter, size=lid_pts.shape).astype(np.float32)
    parts = []
    if len(base_pts):
        parts.append((base_pts, base_nrm, BLUE))
    if len(lid_pts):
        parts.append((lid_pts, lid_nrm, GREEN))
    return parts


def axis_segment(angle_unused=0.0):
    p0 = HINGE + np.array([-1.15, 0, 0], np.float32)
    p1 = HINGE + np.array([1.2, 0, 0], np.float32)
    return p0, p1


class Assets:
    def __init__(self):
        self.clips = {}
        self.qual = {}
        self.prims = {}
        self.qr = None

    def load(self):
        for name in ("box", "chair", "excav", "globe", "slide"):
            files = sorted((CLIP_DIR / name).glob("*.jpg"))
            frames = [Image.open(p).convert("RGB") for p in files]
            self.clips[name] = frames
        need = {
            "box": ("input", "ours", "v2a", "aa", "reart", "arti"),
            "slide": ("input", "ours", "v2a", "aa", "reart", "arti"),
            "chair": ("input", "ours", "v2a", "aa", "reart", "arti"),
            "excav": ("input", "ours", "v2a", "aa", "reart", "arti"),
            "globe": ("input", "ours", "v2a"),
        }
        files = sorted(QUAL_DIR.glob("*.jpg"))
        buckets = {r: {c: [] for c in cols} for r, cols in need.items()}
        for p in files:
            im = Image.open(p).convert("RGB")
            for r, cols in need.items():
                y0, y1 = ROWS[r]
                for c in cols:
                    x0, x1 = COLS[c]
                    crop = im.crop((x0, y0, x1, y1))
                    crop = tight_crop(crop, pad=10)
                    crop.thumbnail((520, 360), Image.Resampling.LANCZOS)
                    buckets[r][c].append(crop)
        self.qual = buckets
        big = Image.open(ROOT / "img" / "real_sq_res.png").convert("RGB")
        bottom = big.crop((0, 1680, 7774, 3100))
        scale = 7774 / 1600
        spans = {
            "box": (70, 310),
            "globe": (385, 590),
            "slide": (680, 855),
            "chair": (1025, 1210),
            "excav": (1335, 1560),
        }
        for name, (a, b) in spans.items():
            crop = bottom.crop((int(a * scale), 0, int(b * scale), bottom.height))
            crop.thumbnail((760, 460), Image.Resampling.LANCZOS)
            self.prims[name] = crop
        qr = qrcode.QRCode(border=1, box_size=10, error_correction=qrcode.constants.ERROR_CORRECT_M)
        qr.add_data(PROJECT_URL)
        qr.make(fit=True)
        self.qr = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        self.qr = self.qr.resize((168, 168), Image.Resampling.NEAREST)


ASSETS = Assets()


def clip_frame(name, t, fps=12.0):
    frames = ASSETS.clips[name]
    return frames[int(t * fps) % len(frames)]


def qual_frame(row, col, t, fps=8.0):
    frames = ASSETS.qual[row][col]
    return frames[int(t * fps) % len(frames)]


def split_clip(name, t, side, fps=12.0):
    im = clip_frame(name, t, fps)
    w = im.width
    scale = w / 960.0
    left, right = GUTTER[name]
    left, right = int(left * scale), int(right * scale)
    if side == "input":
        return im.crop((0, 0, left, im.height))
    return im.crop((right, 0, im.width, im.height))


def draw_cloud(fr: Frame, t, cx, cy, scale, alpha=1, partial=False, flicker=0.0, angle=None, yaw=None, pitch=0.42, dist=4.4, rad=1, clip=None, show_axis=True, assemble=1.0, frame_i=0):
    if angle is None:
        angle = 0.18 + 0.95 * ease(clamp((t - 0.6) / 1.7))
    if yaw is None:
        yaw = -0.65 + 0.55 * math.sin(t * 0.55)
    parts = box_parts(angle, assemble=assemble, partial=partial, flicker=flicker, frame_i=frame_i)
    render_parts(
        fr.im, parts, yaw, pitch, dist, cx, cy, scale,
        alpha=alpha, clip=clip, rad=rad, cull=(not partial and assemble > 0.92) or partial,
    )
    if show_axis and alpha > 0.2 and assemble > 0.72:
        p0, p1 = axis_segment()
        a = project_point(p0, yaw, pitch, dist, cx, cy, scale)
        b = project_point(p1, yaw, pitch, dist, cx, cy, scale)
        col = tuple(int(lerp(255, c, alpha)) for c in RED)
        width = 6 if scale > 700 else 4
        head = 18 if scale > 700 else 12
        fr.arrow(a, b, col, width=width, head=head)


def scene_hook(t, fr: Frame, frame_i):
    # 0:00–0:08 thesis, superquadric points, then the title card.
    thesis_a = window(t, 0.35, 4.05, 0.45, 0.4)
    title_a = window(t, 4.15, 8.0, 0.4, 0.3)
    cloud_a = window(t, 0.25, 4.05, 0.5, 0.4)
    author_a = fade_in(t, 5.35, 0.4) * fade_out(t, 8.0, 0.3)
    if cloud_a > 0.02:
        assemble = ease(clamp((t - 0.25) / 1.35))
        ang = 0.12 + 1.0 * ease(clamp((t - 0.9) / 1.8))
        yaw = 0.35 + 0.4 * ease(clamp(t / 3.6))
        cy = 545 + (1 - assemble) * 20
        draw_cloud(
            fr, t, 720, cy, 860 * (0.92 + 0.08 * assemble),
            alpha=cloud_a, angle=ang, yaw=yaw, rad=2, assemble=assemble,
            show_axis=assemble > 0.8, frame_i=frame_i, pitch=-1.02, dist=4.8,
        )
    if thesis_a > 0.02:
        y = 148 + (1 - thesis_a) * 16
        fr.rich(
            (720, y),
            [
                ("Tracks", "d", 78, INK),
                ("  ≠  ", "d", 78, WARM),
                ("Joints", "d", 78, INK),
            ],
        )
        # underline grows under "Joints"
        jw = fr.width("Joints", "d", 78)
        total = fr.width("Tracks  ≠  Joints", "d", 78)
        # approximate start of Joints
        lead = fr.width("Tracks  ≠  ", "d", 78)
        x0 = 720 - total / 2 + lead
        underline = ease(clamp((t - 1.15) / 0.45)) * thesis_a
        if underline > 0.05:
            fr.line((x0, y + 46), (x0 + jw * underline, y + 46), WARM, 5)
        sub_a = fade_in(t, 1.35, 0.4) * thesis_a
        if sub_a > 0.05:
            col = tuple(int(lerp(255, c, sub_a)) for c in MUTE)
            accent = tuple(int(lerp(255, c, sub_a)) for c in ACCENT)
            fr.rich(
                (720, y + 86),
                [
                    ("Occlusion breaks a point.  A ", "m", 26, col),
                    ("primitive", "s", 26, accent),
                    (" does not.", "m", 26, col),
                ],
            )
    if title_a > 0.02:
        rise = (1 - title_a) * 18
        fr.pill(720, 168 + rise, "NeurIPS 2026", ACCENT, PILL_BLUE, "s", 20, 20, 9, tracking=0.4)
        fr.text((720, 248 + rise), "Articulation in Prime", "d", 60, INK)
        # subtitle with an accent underline on the mechanism
        sub = "Primitive-Based Articulated Object Understanding"
        fr.text((720, 328 + rise), sub, "s", 26, INK)
        sw = fr.width("Primitive-Based", "s", 26)
        full = fr.width(sub, "s", 26)
        ux = 720 - full / 2
        grow = ease(clamp((t - 4.4) / 0.4))
        fr.line((ux, 348 + rise), (ux + sw * grow, 348 + rise), ACCENT, 3)
        fr.text((720, 372 + rise), "from a Single Casual Video", "m", 26, MUTE)
    if author_a > 0.4:
        col = tuple(int(lerp(255, c, author_a)) for c in INK)
        mute = tuple(int(lerp(255, c, author_a)) for c in MUTE)
        fr.text(
            (720, 470),
            "Arslan Artykov   ·   Tom Ravaud   ·   Nicolás Violante Grezzi   ·   Vincent Lepetit",
            "s", 20, col,
        )
        fr.text(
            (720, 512),
            "LIGM, CNRS, Univ Gustave Eiffel, ENPC, Institut Polytechnique de Paris",
            "r", 18, mute,
        )


def failure_card(fr: Frame, img, box, label, sub, alpha=1):
    if alpha <= 0.02:
        return
    fr.paste_contain(img, box, radius=16, outline=LINE, border=2)
    x0, y0, x1, y1 = box
    spans = [(label, "s", 16, INK)]
    if sub:
        spans.append(("    " + sub, "m", 15, WARM_DEEP))
    fr.rich(((x0 + x1) / 2, y1 + 28), spans, anchor="mm")


def scene_problem(t, fr: Frame):
    # 0:08–0:21 why point-track and category methods miss the joint.
    local = t - 8.0
    fr.arr[:] = WARM_BG
    a = window(t, 8.15, 21.0, 0.35, 0.3)
    if a < 0.02:
        return
    phase_b = t >= 14.35
    head_a = fade_in(t, 8.2, 0.35)
    fr.pill(720, 58, "THE PROBLEM", WARM_DEEP, PILL_WARM, "s", 15, 16, 7, tracking=1.6)
    if not phase_b:
        fr.rich(
            (720, 118),
            [
                ("The video is clear.  ", "d", 40, INK),
                ("The joint is not.", "d", 40, WARM),
            ],
        )
        # playing input
        vid = split_clip("box", local, "input")
        fr.paste_contain(vid, (78, 175, 700, 620), radius=22, outline=LINE, border=2)
        fr.text((389, 648), "Input  ·  one casual video", "s", 18, INK, anchor="mt")
        # three failures
        cells = [
            ("aa", "Articulate-Anything", "a different object"),
            ("arti", "Artipoint", "axis misses the hinge"),
            ("reart", "ReArt", "fails"),
        ]
        for i, (key, label, sub) in enumerate(cells):
            img = qual_frame("box", key, local)
            y = 158 + i * 178
            failure_card(fr, img, (780, y, 1340, y + 114), label, sub)
        cap_a = fade_in(t, 9.3, 0.4)
        if cap_a > 0.2:
            fr.text((720, 748), "Large camera motion. Occlusion. No category to lean on.", "m", 22, MUTE)
    else:
        ba = fade_in(t, 14.35, 0.35)
        fr.rich(
            (720, 118),
            [
                ("One clip.  Three methods.  ", "d", 38, INK),
                ("None on the hinge.", "d", 38, WARM),
            ],
        )
        cells = [
            ("slide", "v2a", "Video2Articulation", "part collapses"),
            ("slide", "aa", "Articulate-Anything", "wrong object"),
            ("slide", "reart", "ReArt", "fails"),
        ]
        for i, (row, key, label, sub) in enumerate(cells):
            img = qual_frame(row, key, local)
            x = 90 + i * 450
            failure_card(fr, img, (x, 190, x + 400, 560), label, sub)
        fr.text((720, 748), "The lid slides in the video. The recovered joint does not.", "m", 22, MUTE)
    if a < 0.999:
        fr.cover(1 - a, WARM_BG)


def step_card(fr, box, index, title, caption, appear):
    if appear <= 0.02:
        return
    x0, y0, x1, y1 = box
    y0 = int(y0 + (1 - appear) * 24)
    fr.rounded_fill((x0, y0, x1, y1), 18, WHITE, LINE, 2)
    r = 15
    cx, cy = x0 + 28, y0 + 28
    fr.draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ACCENT)
    fr.text((cx, cy), str(index), "b", 16, WHITE)
    fr.text((x0 + 52, y0 + 28), title, "s", 18, INK, anchor="lm")
    fr.text(((x0 + x1) / 2, y1 - 28), caption, "m", 14, MUTE)


def scene_method(t, fr: Frame, frame_i):
    # 0:21–0:44 name the fit, then reveal the pipeline one block at a time.
    intro = window(t, 21.05, 24.15, 0.35, 0.3)
    body = window(t, 23.85, 44.0, 0.35, 0.3)
    if intro > 0.05 and t < 24.3:
        blank = Frame(WHITE)
        blank.pill(720, 250, "WE PROPOSE", WARM_DEEP, PILL_WARM, "s", 16, 16, 8, tracking=1.6)
        blank.text((720, 360), "Superquadrics,", "d", 58, INK)
        blank.text((720, 430), "not point tracks.", "d", 58, ACCENT)
        blank.text((720, 510), "One fit.   Any articulated object.   No category label.", "m", 24, MUTE)
        if intro < 0.999:
            blank.cover(1 - intro)
        fr.im.paste(blank.im)
        fr.arr = np.asarray(fr.im)
        fr.draw = ImageDraw.Draw(fr.im)
        if t < 23.9:
            return
    if body < 0.02:
        return
    fr.pill(720, 46, "METHOD", ACCENT, PILL_BLUE, "s", 14, 14, 6, tracking=1.8)
    fr.text((720, 92), "Articulation in Prime", "d", 36, INK)
    times = [24.15, 27.4, 30.7, 34.0]
    titles = ["Casual video", "Partial clouds", "Superquadrics", "Parts and joints"]
    captions = [
        "Depth and poses",
        "Most of the surface is hidden",
        "Symmetry fills the gap",
        "Revolute or prismatic",
    ]
    cards = []
    gap = 22
    margin = 56
    cw = (W - 2 * margin - 3 * gap) / 4
    y0, y1 = 140, 560
    for i in range(4):
        x = margin + i * (cw + gap)
        cards.append((x, y0, x + cw, y1))
    appears = [fade_in(t, t0, 0.45) for t0 in times]
    for i, box in enumerate(cards):
        step_card(fr, box, i + 1, titles[i], captions[i], appears[i])
        if appears[i] < 0.15:
            continue
        x0, y0b, x1, yb = box
        clip = (int(x0 + 16), int(y0b + 70), int(x1 - 16), int(yb - 58))
        cx = (clip[0] + clip[2]) / 2
        cy = (clip[1] + clip[3]) / 2 + 6
        if i == 0:
            vid = split_clip("box", t - 21, "input")
            fr.paste_contain(vid, (clip[0], clip[1], clip[2], clip[3]), radius=12, outline=None, border=0)
        elif i == 1:
            draw_cloud(
                fr, t, cx, cy, 300, alpha=appears[i], partial=True, flicker=0.35,
                angle=0.9, yaw=0.65, pitch=-1.05, rad=2, clip=clip, show_axis=False,
                frame_i=frame_i, dist=4.6,
            )
        elif i == 2:
            draw_cloud(
                fr, t, cx, cy, 310, alpha=appears[i], partial=False, angle=1.0,
                yaw=0.55 + 0.18 * math.sin(t * 0.7), pitch=-1.05, rad=2, clip=clip,
                show_axis=False, frame_i=frame_i, dist=4.6,
            )
        else:
            draw_cloud(
                fr, t, cx, cy, 300, alpha=appears[i], angle=1.05,
                yaw=0.7, pitch=-1.05, rad=2, clip=clip, show_axis=True, frame_i=frame_i, dist=4.6,
            )
        if i < 3 and appears[i + 1] > 0.2:
            ax = x1 + gap / 2
            ay = (y0 + y1) / 2
            fr.draw.polygon([(ax - 6, ay - 8), (ax + 8, ay), (ax - 6, ay + 8)], fill=ACCENT)
    # chips once the last card is in
    if t > 36.2:
        ca = fade_in(t, 36.2, 0.4)
        labels = [("Revolute", ACCENT), ("Prismatic", ACCENT), ("Visibility-aware", WARM_DEEP)]
        x = 760
        for lab, col in labels:
            tw = fr.width(lab, "s", 15)
            fr.rounded_fill((x, 586, x + tw + 28, 618), 16, PILL_BLUE if col == ACCENT else PILL_WARM)
            fr.text((x + 14, 602), lab, "s", 15, col, anchor="lm")
            x += tw + 40
    punch_a = fade_in(t, 38.6, 0.45)
    if punch_a > 0.05:
        col = tuple(int(lerp(255, c, punch_a)) for c in INK)
        warm = tuple(int(lerp(255, c, punch_a)) for c in WARM)
        fr.rich(
            (720, 690),
            [
                ("Primitives fill the geometry ", "s", 26, col),
                ("the camera never sees.", "s", 26, warm),
            ],
        )
    # real fitted primitives, one after another along the bottom
    if t > 40.3:
        names = ["box", "globe", "slide", "chair", "excav"]
        for i, name in enumerate(names):
            aa = fade_in(t, 40.3 + i * 0.28, 0.35)
            if aa < 0.05:
                continue
            img = ASSETS.prims[name]
            x = 70 + i * 270
            fr.paste_contain(img, (x, 720, x + 250, 790), radius=10, outline=None, border=0)
    if body < 0.999:
        fr.cover(1 - body)


def stat_chip(fr, box, kicker, value, delta, positive):
    x0, y0, x1, y1 = box
    fr.rounded_fill((x0, y0, x1, y1), 16, WHITE, LINE, 2)
    fr.text((x0 + 22, y0 + 26), kicker, "s", 14, MUTE, anchor="lm")
    fr.text((x0 + 22, y0 + 64), value, "d", 32, INK, anchor="lm")
    col = (22, 128, 74) if positive else WARM
    bg = (220, 252, 231) if positive else PILL_WARM
    tw = fr.width(delta, "b", 18)
    fr.rounded_fill((x1 - tw - 36, y0 + 40, x1 - 16, y0 + 74), 12, bg)
    fr.text((x1 - 26, y0 + 57), delta, "b", 18, col, anchor="rm")


def scene_dive(t, fr: Frame, frame_i):
    # 0:44–0:59 one hinge: tracks vs the primitive, then the real box.
    a = window(t, 44.05, 59.0, 0.3, 0.3)
    if a < 0.02:
        return
    fr.pill(720, 48, "ONE HINGE", ACCENT, PILL_BLUE, "s", 14, 14, 6, tracking=1.8)
    fr.text((720, 96), "What the fit does to a single joint", "d", 34, INK)
    schematic = t < 52.4
    if schematic:
        # two panels
        fr.rounded_fill((60, 140, 700, 560), 20, (248, 250, 252), LINE, 2)
        fr.rounded_fill((740, 140, 1380, 560), 20, (239, 246, 255), ACCENT, 3)
        fr.text((380, 172), "POINT TRACKS", "s", 15, MUTE)
        fr.text((1060, 172), "SUPERQUADRIC", "s", 15, ACCENT)
        ang = 0.45 + 0.55 * (0.5 + 0.5 * math.sin((t - 44) * 1.3))
        yaw = 0.62
        draw_cloud(
            fr, t, 380, 355, 460, partial=True, flicker=0.42, angle=ang, yaw=yaw,
            pitch=-1.05, rad=2, clip=(80, 188, 680, 500), show_axis=False, frame_i=frame_i, dist=4.6,
        )
        draw_cloud(
            fr, t, 1060, 355, 470, partial=False, angle=ang, yaw=yaw,
            pitch=-1.05, rad=2, clip=(760, 188, 1360, 500), show_axis=True, frame_i=frame_i, dist=4.6,
        )
        fr.text((380, 528), "Visible samples only. The back face is gone.", "m", 16, MUTE)
        fr.text((1060, 528), "The primitive keeps the occluded half.", "m", 16, ACCENT)
        fr.text((720, 620), "Same hinge. Same moment.", "s", 24, INK)
    else:
        ba = fade_in(t, 52.4, 0.4)
        left = qual_frame("box", "arti", t)
        right = ASSETS.prims["box"]
        fr.paste_contain(left, (70, 150, 680, 560), radius=20)
        fr.rounded_fill((760, 150, 1370, 560), 20, WHITE, ACCENT, 3)
        fr.paste_contain(right, (760, 150, 1370, 560), radius=20, outline=ACCENT, border=3)
        fr.text((375, 590), "Artipoint", "s", 18, MUTE, anchor="mt")
        fr.text((1065, 590), "Ours  ·  fitted primitives", "s", 18, ACCENT, anchor="mt")
        # exact benchmark highlights, labeled as means
        n = ease(clamp((t - 53.1) / 0.8))
        axis = lerp(40.98, 6.53, n)
        fr.text((720, 660), f"{axis:0.2f}°", "d", 42, INK)
        fr.text((720, 704), "mean joint-axis error on AiP-real", "m", 18, MUTE)
        if t > 54.3:
            fr.pill(1100, 668, "−34.45°", WARM_DEEP, PILL_WARM, "b", 20, 14, 6, tracking=0.3)
            fr.text((1100, 708), "vs best prior", "m", 14, MUTE)
    if a < 0.999:
        fr.cover(1 - a)


BARS = [
    ("Articulate-Anything", 90.00, False),
    ("ReArt", 81.25, False),
    ("Video2Articulation", 41.38, False),
    ("Artipoint", 40.98, False),
    ("Ours", 6.53, True),
]


def scene_results(t, fr: Frame):
    # 0:59–1:15.5 bars, then side-by-side.
    a = window(t, 59.05, 75.55, 0.3, 0.3)
    if a < 0.02:
        return
    if t < 67.15:
        fr.pill(720, 48, "AiP-REAL  ·  MEAN", ACCENT, PILL_BLUE, "s", 14, 14, 6, tracking=1.5)
        fr.text((720, 104), "Joint-axis error", "d", 40, INK)
        fr.text((720, 146), "degrees   ·   lower is better", "m", 18, MUTE)
        max_v = 90.0
        bar_x = 400
        bar_w = 760
        top = 200
        for i, (name, val, ours) in enumerate(BARS):
            y = top + i * 78
            prog = ease_out((t - (59.45 + i * 0.22)) / 0.7)
            fr.text((bar_x - 18, y + 22), name, "s", 18, INK if ours else MUTE, anchor="rm")
            fr.rounded_fill((bar_x, y + 8, bar_x + bar_w, y + 40), 8, TRACK)
            fill_w = max(8, bar_w * (val / max_v) * prog)
            color = ACCENT if ours else BAR
            fr.rounded_fill((bar_x, y + 8, bar_x + fill_w, y + 40), 8, color)
            if prog > 0.55:
                shown = val * min(1, prog)
                fr.text((bar_x + fill_w + 12, y + 24), f"{shown:0.2f}", "b", 18, ACCENT if ours else INK, anchor="lm")
        if t > 63.3:
            fr.pill(1185, 612, "−34.45°", WARM_DEEP, PILL_WARM, "b", 22, 16, 8, tracking=0.2)
        if t > 64.15:
            chips = [
                ("Part mIoU", "0.86", "+0.48", True),
                ("Axis position", "3.27 cm", "−21.69 cm", False),
                ("Joint type", "100%", "+20 pp", True),
            ]
            for i, (k, v, d, pos) in enumerate(chips):
                ca = fade_in(t, 64.15 + i * 0.18, 0.3)
                if ca < 0.2:
                    continue
                x = 78 + i * 450
                stat_chip(fr, (x, 680, x + 420, 770), k, v, d, pos)
    else:
        ba = fade_in(t, 67.15, 0.35)
        fr.pill(720, 46, "SIDE BY SIDE", ACCENT, PILL_BLUE, "s", 14, 14, 6, tracking=1.6)
        fr.rich(
            (720, 98),
            [
                ("Same videos.  ", "d", 34, INK),
                ("The joint is the difference.", "d", 34, WARM),
            ],
        )
        cols = [
            ("box", "arti", "Box", "Artipoint"),
            ("slide", "v2a", "Sliding box", "Video2Articulation"),
            ("excav", "aa", "Excavator", "Articulate-Anything"),
        ]
        fr.text((118, 250), "BASELINE", "s", 13, MUTE, anchor="rm")
        fr.text((118, 500), "OURS", "s", 13, ACCENT, anchor="rm")
        local = t - 59
        for i, (row, base_key, title, base_name) in enumerate(cols):
            x = 150 + i * 420
            fr.text((x + 185, 148), title, "s", 18, INK)
            base = qual_frame(row, base_key, local)
            ours = tight_crop(split_clip(row, local, "result"), pad=6)
            fr.paste_contain(base, (x, 175, x + 370, 360), radius=14)
            fr.paste_contain(ours, (x, 400, x + 370, 640), radius=14, outline=ACCENT, border=3)
            fr.text((x + 185, 374), base_name, "m", 13, MUTE)
        fr.text((720, 700), "An × means the method fails on that sequence.", "m", 16, SOFT)
        fr.rich(
            (720, 748),
            [
                ("Category-free.  ", "s", 24, INK),
                ("From one casual video.", "s", 24, ACCENT),
            ],
        )
        if ba < 0.999:
            fr.cover(1 - ba, WHITE)
    if a < 0.999:
        fr.cover(1 - a)


def scene_outro(t, fr: Frame):
    a = fade_in(t, 75.55, 0.4)
    if a < 0.02:
        return
    rise = (1 - fade_in(t, 75.6, 0.45)) * 16
    fr.text((720, 168 + rise), "AiP", "d", 92, INK)
    fr.rich(
        (720, 250 + rise),
        [
            ("Articulation in ", "s", 28, INK),
            ("Prime", "s", 28, ACCENT),
        ],
    )
    fr.text((720, 292), "Primitive-based articulated objects from one casual video", "m", 18, MUTE)
    rule_a = fade_in(t, 76.7, 0.4)
    if rule_a > 0.1:
        hw = 280 * rule_a
        fr.line((720 - hw, 330), (720 + hw, 330), LINE, 2)
    if t > 77.0:
        qa = fade_in(t, 77.0, 0.4)
        qr = ASSETS.qr.copy()
        # fade by blending toward white
        if qa < 0.999:
            qr = Image.blend(Image.new("RGB", qr.size, WHITE), qr, qa)
        fr.im.paste(qr, (470, 390))
        col = tuple(int(lerp(255, c, qa)) for c in WARM)
        mute = tuple(int(lerp(255, c, qa)) for c in MUTE)
        fr.text((670, 450), PROJECT_LABEL, "b", 22, col, anchor="lm")
        fr.text((670, 488), "Paper  ·  Project page", "m", 18, mute, anchor="lm")
    if t > 79.0:
        ba = fade_in(t, 79.0, 0.4)
        col = tuple(int(lerp(255, c, ba)) for c in SOFT)
        fr.text((720, 700), "NeurIPS 2026   ·   LIGM, ENPC, Institut Polytechnique de Paris", "s", 16, col)
    if a < 0.999:
        fr.cover(1 - a)


def render(t, frame_i):
    if t < 8.0:
        fr = Frame(WHITE)
        scene_hook(t, fr, frame_i)
        return fr.im
    if t < 21.0:
        fr = Frame(WARM_BG)
        scene_problem(t, fr)
        return fr.im
    if t < 44.0:
        fr = Frame(WHITE)
        scene_method(t, fr, frame_i)
        return fr.im
    if t < 59.0:
        fr = Frame(WHITE)
        scene_dive(t, fr, frame_i)
        return fr.im
    if t < 75.55:
        fr = Frame(WHITE)
        scene_results(t, fr)
        return fr.im
    fr = Frame(WHITE)
    scene_outro(t, fr)
    return fr.im


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--times", type=str, default="")
    parser.add_argument("--out", type=str, default=str(OUT))
    args = parser.parse_args()
    print("loading assets")
    ASSETS.load()
    if args.preview or args.times:
        times = [float(x) for x in args.times.split(",")] if args.times else [
            1.8, 3.4, 6.4, 11.2, 17.2, 22.6, 26.2, 32.0, 37.5, 42.2, 48.5, 55.5, 63.8, 65.6, 71.5, 79.5,
        ]
        PREVIEW.mkdir(parents=True, exist_ok=True)
        for t in times:
            im = render(t, int(t * FPS))
            path = PREVIEW / f"t_{t:05.2f}.png"
            im.save(path)
            print("wrote", path)
        return
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "17", "-preset", "medium",
        "-movflags", "+faststart",
        args.out,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(NFRAMES):
        t = i / FPS
        im = render(t, i)
        proc.stdin.write(im.tobytes())
        if i % 30 == 0:
            print(f"{t:6.2f}s  {i}/{NFRAMES}", flush=True)
    proc.stdin.close()
    code = proc.wait()
    if code != 0:
        raise SystemExit(code)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
