#!/usr/bin/env python3
"""NeurIPS 2026 poster — Articulation in Prime.

Visual-first layout inspired by modern ICCV posters (SuperDec-style):
white field, dashed modules, bold IBM Plex typography, large figures.

Physical size: 140 cm × 90 cm landscape.
Outputs: PDF + PNG preview + PPTX (Keynote-openable).
"""

from __future__ import annotations

import os

import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pptx import Presentation
from pptx.util import Cm

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, "assets")
KN = os.path.join(ASSETS, "keynote")
FONTS = os.path.join(ASSETS, "fonts")

OUT_PDF = os.path.join(ROOT, "Articulation_in_Prime_NeurIPS2026_poster.pdf")
OUT_PREVIEW = os.path.join(ROOT, "preview.png")
OUT_PPTX = os.path.join(ROOT, "Articulation_in_Prime_NeurIPS2026_poster.pptx")

W_CM, H_CM = 140.0, 90.0
DPI = 120  # 6614 × 4252

URL = "https://aartykov.github.io/Articulation-in-Prime/"

INK = (17, 24, 39)
BODY = (51, 65, 85)
MUTED = (100, 116, 139)
RULE = (203, 213, 225)
DASH = (148, 163, 184)
SOFT = (241, 245, 249)
ACCENT = (8, 145, 178)       # cyan
ACCENT_DK = (14, 116, 144)
TEAL = (15, 118, 110)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def cm(v: float) -> int:
    return int(round(v * DPI / 2.54))


def font(name: str, size_pt: float) -> ImageFont.FreeTypeFont:
    px = max(8, int(round(size_pt * DPI / 72.0)))
    return ImageFont.truetype(os.path.join(FONTS, name), px)


class Poster:
    def __init__(self):
        self.W, self.H = cm(W_CM), cm(H_CM)
        self.img = Image.new("RGB", (self.W, self.H), WHITE)
        self.d = ImageDraw.Draw(self.img)
        self.F = {
            "L": lambda s: font("IBMPlexSans-Light.ttf", s),
            "R": lambda s: font("IBMPlexSans-Regular.ttf", s),
            "M": lambda s: font("IBMPlexSans-Medium.ttf", s),
            "S": lambda s: font("IBMPlexSans-SemiBold.ttf", s),
            "B": lambda s: font("IBMPlexSans-Bold.ttf", s),
        }

    def rect(self, x, y, w, h, fill=None, outline=None, width=1, radius=0):
        box = [cm(x), cm(y), cm(x + w), cm(y + h)]
        if radius > 0:
            self.d.rounded_rectangle(box, radius=cm(radius), fill=fill, outline=outline, width=width)
        else:
            self.d.rectangle(box, fill=fill, outline=outline, width=width)

    def dashed_rect(self, x, y, w, h, color=DASH, dash=0.22, gap=0.14, width=2):
        px, py, pw, ph = cm(x), cm(y), cm(w), cm(h)
        dash_px, gap_px = max(2, cm(dash)), max(2, cm(gap))

        def hseg(x0, x1, yy):
            cur = x0
            while cur < x1:
                end = min(cur + dash_px, x1)
                self.d.line([(cur, yy), (end, yy)], fill=color, width=width)
                cur = end + gap_px

        def vseg(y0, y1, xx):
            cur = y0
            while cur < y1:
                end = min(cur + dash_px, y1)
                self.d.line([(xx, cur), (xx, end)], fill=color, width=width)
                cur = end + gap_px

        hseg(px, px + pw, py)
        hseg(px, px + pw, py + ph)
        vseg(py, py + ph, px)
        vseg(py, py + ph, px + pw)

    def text(self, x, y, text, fnt, fill=INK, anchor="lt"):
        self.d.text((cm(x), cm(y)), text, font=fnt, fill=fill, anchor=anchor)

    def wrap(self, x, y, w, text, fnt, fill=INK, leading=1.25, align="left"):
        max_w = cm(w)
        words = text.split()
        lines, cur = [], ""
        for word in words:
            trial = word if not cur else f"{cur} {word}"
            if fnt.getlength(trial) <= max_w:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        lh = fnt.size * leading
        for i, line in enumerate(lines):
            tx = cm(x)
            if align == "center":
                tx = cm(x) + (max_w - fnt.getlength(line)) / 2
            self.d.text((tx, cm(y) + i * lh), line, font=fnt, fill=fill)
        return len(lines) * lh / (DPI / 2.54)

    def hline(self, x, y, w, color=RULE, width=2):
        self.d.line([(cm(x), cm(y)), (cm(x + w), cm(y))], fill=color, width=width)

    def image(self, path, x, y, w, h, fit="contain", bg=None):
        im = Image.open(path).convert("RGB")
        box_w, box_h = cm(w), cm(h)
        if bg is not None:
            self.d.rectangle([cm(x), cm(y), cm(x) + box_w, cm(y) + box_h], fill=bg)
        if fit == "cover":
            im = ImageOps.fit(im, (box_w, box_h), Image.Resampling.LANCZOS)
            self.img.paste(im, (cm(x), cm(y)))
            return
        im.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
        ox = cm(x) + (box_w - im.size[0]) // 2
        oy = cm(y) + (box_h - im.size[1]) // 2
        self.img.paste(im, (ox, oy))

    def label(self, x, y, text):
        self.text(x, y, text.upper(), self.F["S"](10), fill=ACCENT)


def black_to_white(im: Image.Image, thresh: int = 28) -> Image.Image:
    a = np.array(im.convert("RGB"))
    mask = (a[:, :, 0] < thresh) & (a[:, :, 1] < thresh) & (a[:, :, 2] < thresh)
    a[mask] = [255, 255, 255]
    return Image.fromarray(a)


def build_method_strip(out_path: str):
    # Keep one object (desk lamp) across the whole pipeline.
    synth = Image.open(os.path.join(ASSETS, "synth_sq.jpg")).convert("RGB")
    sw, sh = synth.size
    input_frame = synth.crop((0, 0, sw // 6, sh // 2))  # lamp render

    teaser = Image.open(os.path.join(KN, "fig_teaser.png")).convert("RGB")
    prim = black_to_white(Image.open(os.path.join(KN, "0000-441.png")))
    artic = black_to_white(Image.open(os.path.join(KN, "0000-434.png")))

    panels = [input_frame, teaser, prim, artic]
    labels = ["Casual video", "Partial clouds", "Primitives", "Parts + joints"]
    target_h = 580
    resized = []
    for p in panels:
        r = p.copy()
        r.thumbnail((800, target_h), Image.Resampling.LANCZOS)
        resized.append(r)

    gap, arrow_w = 30, 36
    total_w = sum(im.size[0] for im in resized) + (gap + arrow_w) * 3 + 48
    total_h = target_h + 68
    canvas = Image.new("RGB", (total_w, total_h), WHITE)
    draw = ImageDraw.Draw(canvas)
    f_lab = ImageFont.truetype(os.path.join(FONTS, "IBMPlexSans-SemiBold.ttf"), 32)

    x = 24
    for i, im in enumerate(resized):
        y = 6 + (target_h - im.size[1]) // 2
        canvas.paste(im, (x, y))
        tw = f_lab.getlength(labels[i])
        draw.text((x + (im.size[0] - tw) / 2, target_h + 16), labels[i], fill=INK, font=f_lab)
        x += im.size[0]
        if i < 3:
            ax = x + gap // 2 + 6
            ay = target_h // 2
            draw.polygon([(ax, ay - 12), (ax + 22, ay), (ax, ay + 12)], fill=ACCENT)
            x += gap + arrow_w
    canvas.save(out_path, quality=95)
    return out_path


def build():
    os.makedirs(ASSETS, exist_ok=True)

    qr_path = os.path.join(ASSETS, "qr.png")
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H, border=1, box_size=10)
    qr.add_data(URL)
    qr.make(fit=True)
    qr.make_image(fill_color="#111827", back_color="white").convert("RGB").save(qr_path)

    method_strip = os.path.join(ASSETS, "method_strip.png")
    build_method_strip(method_strip)

    p = Poster()
    m = 1.7  # margin

    # ===================== HEADER =====================
    header_bottom = 9.0
    p.image(os.path.join(KN, "Logo-ENPC-IP-RVB-168.png"), m, 1.0, 9.8, 5.4, fit="contain")

    tx = m + 11.2
    p.text(tx, 0.95, "Articulation in Prime", p.F["B"](40), fill=INK)
    p.text(
        tx, 3.25,
        "Primitive-Based Articulated Object Understanding from a Single Casual Video",
        p.F["M"](14.5), fill=BODY,
    )
    p.text(
        tx, 4.55,
        "Arslan Artykov   ·   Tom Ravaud   ·   Nicolás Violante   ·   Vincent Lepetit",
        p.F["S"](12.5), fill=INK,
    )
    p.text(
        tx, 5.55,
        "LIGM, CNRS, Univ Gustave Eiffel, ENPC, Institut Polytechnique de Paris",
        p.F["R"](10.5), fill=MUTED,
    )
    # accent chips
    chips = ["category-agnostic", "unsupervised", "no CAD", "no mesh database"]
    cx = tx
    for chip in chips:
        f = p.F["M"](9.5)
        tw = f.getlength(chip) / (DPI / 2.54) + 0.7
        p.rect(cx, 6.6, tw, 1.15, fill=SOFT, radius=0.2)
        p.text(cx + 0.35, 6.82, chip, f, fill=ACCENT_DK)
        cx += tw + 0.35

    p.image(os.path.join(KN, "NeurIPS_Logo.svg-165.png"), W_CM - m - 14.2, 0.85, 6.8, 4.0, fit="contain")
    p.text(W_CM - m - 14.2, 5.1, "NeurIPS 2026", p.F["S"](11), fill=INK)
    p.image(qr_path, W_CM - m - 5.8, 0.95, 5.2, 5.2, fit="contain")
    p.text(W_CM - m - 5.8, 6.35, "Project page", p.F["M"](9.5), fill=MUTED)

    p.hline(m, header_bottom - 0.2, W_CM - 2 * m, color=RULE, width=2)

    # ===================== TOP BAND: Task + Method + Metrics =====================
    top = header_bottom + 0.25
    band_h = 26.0
    g = 0.45
    task_w = 28.5
    met_w = 22.5
    meth_w = W_CM - 2 * m - task_w - met_w - 2 * g

    x_task = m
    x_meth = x_task + task_w + g
    x_met = x_meth + meth_w + g

    # --- TASK ---
    p.dashed_rect(x_task, top, task_w, band_h)
    p.label(x_task + 0.55, top + 0.4, "01  ·  Task")
    p.text(x_task + 0.55, top + 1.45, "One casual video.", p.F["B"](18), fill=INK)
    p.wrap(
        x_task + 0.55, top + 2.85, task_w - 1.2,
        "Recover part segmentation and joint parameters from a monocular handheld video — with large camera motion and heavy occlusion.",
        p.F["R"](11), fill=BODY, leading=1.22,
    )

    items = [
        ("Input", "Monocular RGB. Depth & poses from ViPE; masks from SAM2."),
        ("Output", "Parts, revolute/prismatic joints, axis, pivot, motion."),
        ("Key idea", "Fit superquadrics instead of tracking points."),
        ("Scope", "Category-agnostic. No labels, scans, or mesh DB."),
    ]
    iy = top + 7.0
    for title, body in items:
        p.rect(x_task + 0.55, iy + 0.15, 0.22, 0.22, fill=ACCENT, radius=0.04)
        p.text(x_task + 1.05, iy, title, p.F["S"](11.5), fill=INK)
        h = p.wrap(x_task + 1.05, iy + 0.95, task_w - 1.9, body, p.F["R"](10.5), fill=BODY, leading=1.2)
        iy += 1.35 + h + 0.35

    p.rect(x_task + 0.4, top + band_h - 4.6, task_w - 0.8, 4.1, fill=SOFT, radius=0.22)
    p.text(x_task + 0.75, top + band_h - 4.2, "THE CLAIM", p.F["S"](9.5), fill=ACCENT)
    p.wrap(
        x_task + 0.75, top + band_h - 3.2, task_w - 1.6,
        "First to recover parts and joints by fitting primitives — same objective on a lamp, a globe, an excavator.",
        p.F["M"](11), fill=INK, leading=1.22,
    )

    # --- METHOD ---
    p.dashed_rect(x_meth, top, meth_w, band_h)
    p.label(x_meth + 0.55, top + 0.4, "02  ·  Method")
    p.text(x_meth + 0.55, top + 1.4, "Primitives as a proxy for rigid parts.", p.F["B"](17), fill=INK)

    # strip
    p.image(method_strip, x_meth + 0.4, top + 2.9, meth_w - 0.8, 15.2, fit="contain")

    # 3 principle pills along bottom
    pills = [
        ("01  Assign", "Points → soft superquadrics → soft parts"),
        ("02  Constrain", "Each part owns a revolute or prismatic twist"),
        ("03  Visible only", "Score visible surface; occlusion can't pull the fit"),
    ]
    pw = (meth_w - 1.4) / 3
    py = top + band_h - 6.5
    for i, (t, b) in enumerate(pills):
        px = x_meth + 0.5 + i * pw
        p.rect(px, py, pw - 0.3, 5.7, fill=SOFT, radius=0.2)
        p.text(px + 0.4, py + 0.45, t, p.F["S"](12), fill=ACCENT_DK)
        p.wrap(px + 0.4, py + 2.0, pw - 1.1, b, p.F["R"](11), fill=BODY, leading=1.2)

    # --- METRICS ---
    p.dashed_rect(x_met, top, met_w, band_h)
    p.label(x_met + 0.5, top + 0.4, "03  ·  Evidence")
    p.text(x_met + 0.5, top + 1.5, "6×", p.F["B"](42), fill=ACCENT)
    p.wrap(
        x_met + 0.5, top + 4.3, met_w - 1.1,
        "lower axis error than the next-best method on AiP-real",
        p.F["M"](12), fill=INK, leading=1.18,
    )

    stats = [
        ("6.53°", "mean joint-axis error"),
        ("0.86", "mean part mIoU"),
        ("100%", "joint-type accuracy"),
        ("0.52°", "AiP-synth axis error"),
    ]
    sy = top + 8.0
    for num, lab in stats:
        p.text(x_met + 0.5, sy, num, p.F["B"](17), fill=INK)
        p.text(x_met + 0.5, sy + 1.2, lab, p.F["R"](10), fill=MUTED)
        sy += 3.0

    p.rect(x_met + 0.35, top + band_h - 4.5, met_w - 0.7, 4.0, fill=TEAL, radius=0.2)
    p.wrap(
        x_met + 0.7, top + band_h - 3.55, met_w - 1.4,
        "Casual video is enough. Fit a primitive, not a track.",
        p.F["S"](12.5), fill=WHITE, leading=1.2,
    )

    # ===================== RESULTS: comparisons (full width) =====================
    mid_y = top + band_h + g
    mid_h = 32.5
    p.dashed_rect(m, mid_y, W_CM - 2 * m, mid_h)
    p.label(m + 0.55, mid_y + 0.35, "04  ·  Qualitative comparisons")
    p.text(
        m + 22.0, mid_y + 0.35,
        "Ours matches ground truth where baselines fail under ego-motion and occlusion",
        p.F["M"](11), fill=BODY,
    )

    # Side-by-side comparison grids
    half_w = (W_CM - 2 * m - 1.4) / 2
    img_y = mid_y + 1.7
    img_h = mid_h - 2.3

    p.text(m + 0.7, img_y, "AiP-real", p.F["S"](11), fill=MUTED)
    p.image(
        os.path.join(KN, "method_pipeline.png"),
        m + 0.5, img_y + 0.7, half_w - 0.3, img_h - 0.9, fit="contain",
    )

    p.text(m + half_w + 0.9, img_y, "AiP-synth", p.F["S"](11), fill=MUTED)
    p.image(
        os.path.join(KN, "method_vis.png"),
        m + half_w + 0.7, img_y + 0.7, half_w - 0.3, img_h - 0.9, fit="contain",
    )

    # ===================== BOTTOM: galleries + table =====================
    bot_y = mid_y + mid_h + g
    bot_h = H_CM - 2.7 - bot_y
    gal_w = 52.0
    gal2_w = 42.0
    tab_w = W_CM - 2 * m - gal_w - gal2_w - 2 * g

    # gallery 1 — real
    p.dashed_rect(m, bot_y, gal_w, bot_h)
    p.label(m + 0.45, bot_y + 0.3, "05  ·  AiP-real recovered models")
    p.image(
        os.path.join(ASSETS, "real_sq.jpg"),
        m + 0.35, bot_y + 1.35, gal_w - 0.7, bot_h - 1.7, fit="contain",
    )

    # gallery 2 — synth
    xg2 = m + gal_w + g
    p.dashed_rect(xg2, bot_y, gal2_w, bot_h)
    p.label(xg2 + 0.45, bot_y + 0.3, "06  ·  AiP-synth primitives")
    p.image(
        os.path.join(ASSETS, "synth_sq.jpg"),
        xg2 + 0.35, bot_y + 1.35, gal2_w - 0.7, bot_h - 1.7, fit="contain",
    )

    # table
    xt = xg2 + gal2_w + g
    p.dashed_rect(xt, bot_y, tab_w, bot_h)
    p.label(xt + 0.4, bot_y + 0.3, "07  ·  Numbers")
    p.text(xt + 0.4, bot_y + 1.35, "AiP-real mean · 5 seq.", p.F["S"](11), fill=INK)

    headers = ["Method", "mIoU", "Axis°", "Type"]
    rows = [
        ("Articulate-Any.", "—", "90.0", "50%"),
        ("Video2Artic.", "0.38", "41.4", "80%"),
        ("ReArt", "0.35", "81.3", "0%"),
        ("Artipoint", "—", "41.0", "75%"),
        ("Ours", "0.86", "6.53", "100%"),
    ]
    fracs = (0.44, 0.18, 0.19, 0.19)
    col_w = [(tab_w - 0.9) * f for f in fracs]
    ty = bot_y + 2.5
    rh = 1.35
    p.rect(xt + 0.3, ty, tab_w - 0.6, rh, fill=INK)
    cx = xt + 0.45
    for hlabel, cw in zip(headers, col_w):
        p.text(cx, ty + 0.35, hlabel, p.F["S"](9.5), fill=WHITE)
        cx += cw
    for i, row in enumerate(rows):
        ry = ty + rh + i * rh
        ours = row[0] == "Ours"
        bg = TEAL if ours else (SOFT if i % 2 == 0 else WHITE)
        p.rect(xt + 0.3, ry, tab_w - 0.6, rh, fill=bg)
        cx = xt + 0.45
        for j, (cell, cw) in enumerate(zip(row, col_w)):
            fg = WHITE if ours else INK
            ff = p.F["S"](9.5) if (ours or j == 0) else p.F["R"](9.5)
            p.text(cx, ry + 0.35, cell, ff, fill=fg)
            cx += cw

    # why baselines fail — compact
    wy = ty + rh * 6 + 0.5
    p.text(xt + 0.4, wy, "Why baselines fall behind", p.F["S"](10.5), fill=INK)
    reasons = [
        "Tracks break under ego-motion & weak texture",
        "Category models don't transfer to new objects",
        "Mesh retrieval can't cover a one-off video",
    ]
    ry = wy + 1.15
    for r in reasons:
        p.rect(xt + 0.4, ry + 0.2, 0.18, 0.18, fill=ACCENT, radius=0.04)
        p.wrap(xt + 0.85, ry, tab_w - 1.5, r, p.F["R"](9.5), fill=BODY, leading=1.15)
        ry += 1.55

    # ===================== FOOTER =====================
    fy = H_CM - 2.35
    p.hline(m, fy - 0.15, W_CM - 2 * m, color=RULE, width=2)
    p.text(m, fy + 0.25, URL.replace("https://", ""), p.F["S"](13), fill=INK)
    p.text(
        m, fy + 1.2,
        "arXiv:2605.18645   ·   NeurIPS 2026   ·   Funded in part by the European Union, ERC Advanced Grant explorer, no. 101097259.",
        p.F["R"](9.5), fill=MUTED,
    )
    p.text(W_CM - m, fy + 0.7, "Also new: AiP-synth & AiP-real", p.F["M"](11), fill=ACCENT, anchor="rm")

    # ----- save -----
    preview = p.img.copy()
    preview.thumbnail((2400, 1550), Image.Resampling.LANCZOS)
    preview.save(OUT_PREVIEW, quality=93)
    print(f"wrote {OUT_PREVIEW}  {preview.size}")

    p.img.save(
        OUT_PDF, "PDF", resolution=DPI,
        title="Articulation in Prime — NeurIPS 2026 poster",
        author="Arslan Artykov, Tom Ravaud, Nicolás Violante, Vincent Lepetit",
    )
    print(f"wrote {OUT_PDF}  {p.img.size} @ {DPI} dpi")

    # PPTX for Keynote
    prs = Presentation()
    prs.slide_width = Cm(W_CM)
    prs.slide_height = Cm(H_CM)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tmp = os.path.join(ASSETS, "_poster_embed.jpg")
    embed = p.img.copy()
    embed.thumbnail((5000, 3200), Image.Resampling.LANCZOS)
    embed.save(tmp, quality=91)
    slide.shapes.add_picture(tmp, Cm(0), Cm(0), Cm(W_CM), Cm(H_CM))
    prs.core_properties.title = "Articulation in Prime — NeurIPS 2026 poster"
    prs.save(OUT_PPTX)
    print(f"wrote {OUT_PPTX}")
    try:
        os.remove(tmp)
    except OSError:
        pass

    return OUT_PDF


if __name__ == "__main__":
    build()
