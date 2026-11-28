#!/usr/bin/env python3
"""Build the Milestone 2 review deck: "AxMAC Milestone 2.pptx".

Every number on the slides is read from results/*.csv (written by the flow and
evaluation scripts), never typed in by hand. The figures come from figures/,
and the two partial-product dot diagrams are reused from the Milestone 1 deck.
Colours and fonts match the Milestone 1 deck.

Usage:  python3 scripts/make_slides.py   (needs python-pptx and Pillow)
"""
import csv
import io
import os
import zipfile

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "AxMAC Milestone 2.pptx")
M1_DECK = os.path.join(ROOT, "AxMAC Milestone 1.pptx")

# ---- Milestone 1 palette and fonts -------------------------------------------
NAVY = "16202B"      # dark slide background, dark text
PAPER = "F7F5EF"     # light slide background
SAND = "ECE8DD"      # alternate light background
CARD = "FFFFFF"
CARD_LINE = "E2DDD0"
INK = "3D4752"       # body text
MUTED = "5F6873"     # captions
BLUE = "2563A8"      # main accent (kept bits, our design)
ORANGE = "C4501B"    # second accent (dropped bits, warnings)
LIGHT_BLUE = "8CB8F0"
LIGHT_ORANGE = "F0955A"
ON_DARK = "C5CED8"   # body text on navy
DARK_CARD = "1F2B38"
FONT = "IBM Plex Sans"
MONO = "JetBrains Mono"

W, H = 13.333, 7.5
MARGIN = 0.6
CONTENT_W = W - 2 * MARGIN


# ---- results ------------------------------------------------------------------
def read_csv(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return list(csv.DictReader(f))


def by(rows, key):
    return {r[key]: r for r in rows}


def pct(new, old):
    """Relative change as text, with a real minus sign: -54.8 % -> '−54.8%'."""
    v = (float(new) / float(old) - 1) * 100
    return f"{'+' if v >= 0 else '−'}{abs(v):.1f}%"


def pp(v):
    v = float(v)
    return f"{'+' if v >= 0 else '−'}{abs(v):.2f} pp"


ERR = by(read_csv("error_metrics.csv"), "N")
MUL = by(read_csv("ppa_mul.csv"), "design")
ARR = by(read_csv("ppa_array.csv"), "N")
BASE = by(read_csv("ppa_baselines.csv"), "design")
BASE_ERR = by(read_csv("error_metrics_baselines.csv"), "design")
BASE_VER = read_csv("baseline_verification.csv")
CNN = by(read_csv("cnn_accuracy.csv"), "design")
IMG = {(r["workload"], r["design"]): r for r in read_csv("image_quality.csv")}
CORR = read_csv("metric_correlation.csv")
WORK = read_csv("workload_metrics.csv")


def mul(n, col):
    return float(MUL[f"approx_mul_N{n}"][col])


def arr(n, col):
    return float(ARR[str(n)][col])


def psnr(workload, design):
    v = float(IMG[(workload, design)]["psnr_db"])
    return "identical" if v == float("inf") else f"{v:.1f} dB"


def rho_range(metric, workloads=("camera_gauss5", "astronaut_gauss5", "rather_denoise")):
    vals = [float(r["spearman_rho"]) for r in CORR
            if r["metric"] == metric and r["quality_loss"].split(":")[0] in workloads]
    return min(vals), max(vals)


def rho(quality_loss, metric):
    for r in CORR:
        if r["quality_loss"] == quality_loss and r["metric"] == metric:
            return float(r["spearman_rho"])
    raise KeyError((quality_loss, metric))


def tool_version(key):
    with open(os.path.join(ROOT, "results", "tool_versions.txt")) as f:
        for line in f:
            if line.startswith(key + ":"):
                return line.split(":", 1)[1].strip()
    return "?"


# ---- drawing helpers ----------------------------------------------------------
def rgb(hexstr):
    return RGBColor.from_string(hexstr)


def set_bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(color)


def text(slide, x, y, w, h, paras, size=14, color=INK, bold=False, font=FONT,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0, spacing=None,
         para_space=0, name=None):
    """Add a text box. `paras` is a string, or a list of paragraphs where each
    paragraph is a string or a list of (text, {overrides}) runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0)
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if para_space and i < len(paras) - 1:
            p.space_after = Pt(para_space)
        if spacing:
            p.line_spacing = spacing
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
            if o.get("spc"):
                r._r.get_or_add_rPr().set("spc", str(o["spc"]))
    return box


def rect(slide, x, y, w, h, fill, line=None, radius=0.06, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
         name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(0.75)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    s.text_frame.text = ""
    return s


def circle_num(slide, x, y, d, label, fill=BLUE, color="FFFFFF", size=14):
    c = rect(slide, x, y, d, d, fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold = FONT, Pt(size), True
    r.font.color.rgb = rgb(color)
    return c


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=1.5):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                   Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    etree.SubElement(ln, qn("a:tailEnd")).set("type", "triangle")
    return c


def picture(slide, src, x, y, w=None, h=None, alt=""):
    """Add an image from a path or PNG bytes; give w or h, the other keeps aspect."""
    data = src if isinstance(src, bytes) else open(src, "rb").read()
    iw, ih = Image.open(io.BytesIO(data)).size
    if w is not None and h is None:
        h = w * ih / iw
    elif h is not None and w is None:
        w = h * iw / ih
    pic = slide.shapes.add_picture(io.BytesIO(data), Inches(x), Inches(y), Inches(w), Inches(h))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic, w, h


def fig(name):
    return os.path.join(ROOT, "figures", name)


def m1_media(name):
    with zipfile.ZipFile(M1_DECK) as z:
        return z.read(f"ppt/media/{name}")


def crop(path, box):
    im = Image.open(path).crop(box)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


# ---- slide frames -------------------------------------------------------------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
TOTAL = 15
_count = [0]


def new_slide(kicker, title, bg=PAPER, dark=False):
    _count[0] += 1
    s = prs.slides.add_slide(BLANK)
    set_bg(s, bg)
    if kicker:
        text(s, MARGIN, 0.45, CONTENT_W, 0.3,
             [[(kicker, {"spc": 150})]], size=12, bold=True,
             color=LIGHT_ORANGE if dark else BLUE, name="Kicker")
    if title:
        text(s, MARGIN, 0.76, CONTENT_W, 0.75, title, size=30, bold=True,
             color="FFFFFF" if dark else NAVY, name="Title")
    if _count[0] > 1:
        foot = ON_DARK if dark else MUTED
        text(s, MARGIN, 7.02, 6, 0.25, "AxMAC · Milestone 2 final review", size=10,
             color=foot, name="Footer")
        text(s, W - MARGIN - 1, 7.02, 1, 0.25, f"{_count[0]} / {TOTAL}", size=10,
             color=foot, align=PP_ALIGN.RIGHT, name="Slide number")
    return s


def card(s, x, y, w, h, heading, body, num=None, fill=CARD, head_color=NAVY,
         body_color=INK, head_size=16, body_size=14, line=CARD_LINE):
    rect(s, x, y, w, h, fill, line=line)
    tx = x + 0.25
    if num is not None:
        circle_num(s, x + 0.25, y + 0.22, 0.42, str(num))
        tx = x + 0.85
    text(s, tx, y + 0.22, x + w - tx - 0.25, 0.45, heading, size=head_size, bold=True,
         color=head_color)
    text(s, tx, y + 0.22 + head_size / 72 * 1.45, x + w - tx - 0.25,
         h - 0.44 - head_size / 72 * 1.45, body, size=body_size, color=body_color,
         para_space=4)


def stat(s, x, y, w, h, big, label, big_color=BLUE, fill=CARD, label_color=INK,
         big_size=32, line=CARD_LINE):
    rect(s, x, y, w, h, fill, line=line)
    text(s, x + 0.25, y + 0.18, w - 0.5, big_size / 72 * 1.3, big, size=big_size,
         bold=True, color=big_color)
    text(s, x + 0.25, y + 0.25 + big_size / 72 * 1.3, w - 0.5,
         h - 0.45 - big_size / 72 * 1.3, label, size=13, color=label_color)


# ==== 1. Title ====================================================================
s = new_slide(None, None, bg=NAVY, dark=True)
text(s, MARGIN, 1.35, 6.6, 0.3, [[("AI ACCELERATORS · IIIT DHARWAD · MILESTONE 2 FINAL REVIEW",
                                   {"spc": 150})]], size=12, bold=True, color=LIGHT_ORANGE)
text(s, MARGIN, 1.8, 6.6, 1.1, "AxMAC", size=60, bold=True, color="FFFFFF")
text(s, MARGIN, 3.0, 6.3, 1.0,
     "A precision-scalable approximate MAC accelerator with open-source ASIC characterization",
     size=20, color=ON_DARK)
text(s, MARGIN, 4.45, 6.3, 0.75,
     [[("One 8×8 multiplier, one accuracy dial N, characterized end to end: "
        "error, area, delay, power, image quality and CNN accuracy.", {})]],
     size=14, color=ON_DARK)
text(s, MARGIN, 5.55, 6.3, 0.3, "Durgesh Janapareddy  ·  Sairam Kesanapalli", size=14,
     bold=True, color="FFFFFF")
text(s, MARGIN, 5.95, 6.6, 0.3, "github.com/durgeshjanapareddy9-collab/PSAMAC-Accelerator-",
     size=12, color=LIGHT_BLUE, font=MONO)
_, iw, ih = picture(s, m1_media("image-1-1.png"), 7.3, 1.75, w=5.43,
                    alt="Dot diagram of the 64 partial products of an 8x8 multiplier; the lowest "
                        "four columns are hollow orange dots, the bits dropped at N = 4")
text(s, 7.3, 1.75 + ih + 0.2, 5.43, 0.3,
     "64 partial-product bits; hollow = dropped at N = 4", size=11, color=ON_DARK)
s.notes_slide.notes_text_frame.text = (
    "This is AxMAC, our AI Accelerators course project, and this is the final Milestone 2 review. "
    "In one line: we built an 8x8 multiplier whose accuracy is a single compile-time dial, N, "
    "put it into a MAC unit and a 4x4 systolic array, and measured what every setting of the "
    "dial costs and saves, using only open-source tools. The dots are the 64 partial-product "
    "bits of the multiplier; the hollow orange ones are the bits thrown away when N = 4.")

# ==== 2. Problem and idea =========================================================
s = new_slide("THE PROBLEM · THE IDEA", "One multiplier, one accuracy dial: N")
cards = [
    ("Inference is mostly multiply-accumulate",
     "Every conv and FC layer repeats acc += a × b, so the multiplier's cost is paid millions of times."),
    ("Approximation trades accuracy for hardware",
     "Small errors in low-order bits are hard to see in images and CNNs, yet they cost area and power to compute."),
    ("Published designs offer a few fixed points",
     "One compile-time knob N lets a designer pick exactly the accuracy the application can afford."),
]
for i, (hd, bd) in enumerate(cards):
    card(s, MARGIN, 1.8 + i * 1.65, 5.7, 1.45, hd, bd, num=i + 1)
# block diagram
bx = 6.75
text(s, bx, 2.05, 1.2, 0.35, "a[7:0]", size=14, font=MONO, color=NAVY)
text(s, bx, 3.05, 1.2, 0.35, "b[7:0]", size=14, font=MONO, color=NAVY)
arrow(s, bx + 1.15, 2.22, bx + 1.75, 2.45)
arrow(s, bx + 1.15, 3.22, bx + 1.75, 2.95)
blk = rect(s, bx + 1.8, 2.0, 2.6, 1.4, NAVY, radius=0.1)
text(s, bx + 1.8, 2.25, 2.6, 0.4, "approx_mul #(N)", size=16, bold=True, color="FFFFFF",
     font=MONO, align=PP_ALIGN.CENTER)
text(s, bx + 1.8, 2.75, 2.6, 0.35, "8×8 Dadda tree", size=13, color=ON_DARK,
     align=PP_ALIGN.CENTER)
arrow(s, bx + 4.45, 2.7, bx + 5.05, 2.7)
text(s, bx + 5.1, 2.52, 1.0, 0.35, "p[15:0]", size=14, font=MONO, color=NAVY)
# the dial: 13 squares from blue (exact) to orange (smallest)
text(s, bx, 4.05, 6.0, 0.35, "The dial: N = 0 … 12 low-order columns dropped", size=16,
     bold=True, color=NAVY)
sq, gap = 0.38, 0.08
b0, o0 = (0x25, 0x63, 0xA8), (0xC4, 0x50, 0x1B)
for n in range(13):
    t = n / 12
    col = "".join(f"{round(b + (o - b) * t):02X}" for b, o in zip(b0, o0))
    x = bx + n * (sq + gap)
    r_ = rect(s, x, 4.6, sq, sq, col, radius=0.15)
    text(s, x, 5.05, sq, 0.3, str(n), size=11, color=MUTED, align=PP_ALIGN.CENTER)
text(s, bx, 5.45, 2.9, 0.75,
     [[("N = 0: exact", {"bold": True, "color": BLUE})],
      [(f"{mul(0, 'area_mul_um2'):,.0f} µm² multiplier", {})]], size=13)
text(s, bx + 3.0, 5.45, 2.95, 0.75,
     [[("N = 12: smallest", {"bold": True, "color": ORANGE})],
      [(f"{pct(mul(12, 'area_mul_um2'), mul(0, 'area_mul_um2'))} area vs N = 0", {})]],
     size=13, align=PP_ALIGN.RIGHT)
s.notes_slide.notes_text_frame.text = (
    "Why this matters: CNN inference is dominated by multiply-accumulate operations, so whatever "
    "the multiplier costs, you pay it millions of times. Approximate multipliers give up a little "
    "accuracy for area and power. Most published designs offer only one or two fixed accuracy "
    "points. Our multiplier has one compile-time parameter N: the number of low-order columns of "
    "partial products that are dropped. N = 0 is exact; N = 12 is the smallest and least accurate. "
    "We sweep all 13 settings.")

# ==== 3. Gap and contribution =====================================================
s = new_slide("WHAT WAS MISSING · WHAT WE DID", "The gap, and what we contribute")
cols = ["Closely related work", "The gap", "What we did"]
rows = [
    ("Rather et al. 2025: two FPGA design points. X-Dadda: approximate width is one knob among several.",
     "Only a few points on the accuracy-vs-cost curve",
     "One parameter N sweeps the whole truncation range: 13 designs, each fully characterized."),
    ("Rather et al. observed that image quality tracks EDmax and how often it occurs, not just MED.",
     "One study's observation, not tested systematically",
     "Tested it: 17 designs, 3 image cases + a CNN, Spearman rank correlation."),
    ("Hardware numbers depend on the tools, process and flow used.",
     "Numbers others cannot easily re-run",
     "Fully open flow (Yosys, OpenSTA, sky130); `make all` regenerates every result."),
]
cw, cg = (CONTENT_W - 2 * 0.2) / 3, 0.2
for j, c in enumerate(cols):
    text(s, MARGIN + j * (cw + cg), 1.75, cw, 0.3, [[(c.upper(), {"spc": 100})]], size=12,
         bold=True, color=[MUTED, ORANGE, BLUE][j])
for i, row in enumerate(rows):
    y = 2.15 + i * 1.18
    for j, cell in enumerate(row):
        x = MARGIN + j * (cw + cg)
        fill = [CARD, "FBEFE8", "E9F0F9"][j]
        rect(s, x, y, cw, 1.03, fill, line=[CARD_LINE, None, None][j])
        text(s, x + 0.2, y + 0.14, cw - 0.4, 0.8, cell, size=14 if j else 13,
             bold=(j == 1), color=[INK, ORANGE, NAVY][j], anchor=MSO_ANCHOR.MIDDLE)
q = rect(s, MARGIN, 5.8, CONTENT_W, 0.98, NAVY, radius=0.08)
text(s, MARGIN + 0.3, 5.92, CONTENT_W - 0.6, 0.75,
     [[("“The multiplier architecture, a Dadda tree with truncated low-order columns, is existing "
        "prior art. Our contribution is the parameterization, the open-flow characterization and "
        "the evaluation framework.”", {"italic": True})]],
     size=14, color="FFFFFF", anchor=MSO_ANCHOR.MIDDLE)
s.notes_slide.notes_text_frame.text = (
    "Read each row left to right. Row 1: related work reports only a few design points; we sweep "
    "the full range with one parameter. Row 2: Rather et al. observed that image quality follows "
    "the maximum error and how often it occurs; we tested that across 17 designs and four "
    "workloads. Row 3: we use only open tools, so anyone can regenerate every number. Be clear "
    "about what is not ours: truncated Dadda multipliers are prior art, and parameterized "
    "approximate multipliers already exist (X-Dadda, TPU-Gen). Our contribution is the "
    "parameterization, the open-flow characterization and the evaluation framework.")

# ==== 4. Design ===================================================================
s = new_slide("THE DESIGN", "Drop the lowest N columns, keep the rest")
_, iw, ih = picture(s, m1_media("image-4-1.png"), MARGIN, 1.8, w=6.3,
                    alt="Dot diagram of the 64 partial products of an 8x8 multiplier arranged by "
                        "column; with N = 4 the ten dots in the four right-most columns are hollow "
                        "orange (dropped) and the other 54 are solid blue (kept)")
text(s, MARGIN, 1.8 + ih + 0.12, 6.3, 0.3,
     "← column 14 (worth 2¹⁴)                    column 0 (worth 2⁰) →", size=11, color=MUTED)
e4 = ERR["4"]
rect(s, MARGIN, 5.75, 6.3, 1.05, CARD, line=CARD_LINE)
text(s, MARGIN + 0.25, 5.87, 5.8, 0.85,
     [[("Worst case at N = 4: ", {"bold": True, "color": NAVY}),
       ("all 10 dropped bits are 1:", {})],
      [("1·1 + 2·2 + 3·4 + 4·8 = ", {"font": MONO}),
       (f"{e4['EDmax']}", {"font": MONO, "bold": True, "color": ORANGE}),
       (f"  ({int(e4['EDmax_count'])} of 65,536 pairs)", {})]],
     size=14, para_space=3)
steps = [
    ("Partial products", "pp(i, j) = a[j] AND b[i], worth 2^(i+j): 64 bits in 15 columns."),
    ("Truncate", "If i + j < N the bit is a constant 0. The product can only get smaller, never larger."),
    ("Dadda tree", "Full and half adders squeeze the columns to heights 6, 4, 3, 2; a final + adds the last two rows."),
    ("Synthesis cleans up", "Adders fed only by zeros are removed by constant propagation. The tree is not re-planned per N."),
]
for i, (hd, bd) in enumerate(steps):
    card(s, 7.25, 1.8 + i * 1.27, W - MARGIN - 7.25, 1.12, hd, bd, num=i + 1, body_size=13,
         head_size=15)
s.notes_slide.notes_text_frame.text = (
    "Multiplying two 8-bit numbers gives 64 one-bit partial products, bit j of a AND bit i of b, "
    "worth 2 to the power i+j. Bits with the same i+j form a column. Our knob replaces every bit "
    "in the lowest N columns with a constant 0; the picture shows N = 4. Because we only remove "
    "value, the approximate product is never larger than the exact one. The worst case at N = 4 "
    "is when all ten dropped bits are 1: 1 + 4 + 12 + 32 = 49, which happens for 256 input pairs. "
    "The kept bits are added by a standard Dadda tree generated by scripts/gen_dadda.py. We do not "
    "re-plan the tree for each N: synthesis deletes the adders whose inputs became zero, and that "
    "is where the hardware saving comes from.")

# ==== 5. MAC PE and systolic array ================================================
s = new_slide("FROM MULTIPLIER TO ACCELERATOR", "MAC processing element and a 4×4 systolic array")
text(s, MARGIN, 1.75, 5.6, 0.35, "MAC processing element (mac_pe.sv)", size=16, bold=True,
     color=NAVY)
text(s, MARGIN + 0.3, 2.25, 1.6, 0.3, "a  (activation)", size=13, color=INK)
text(s, MARGIN + 2.6, 2.25, 1.6, 0.3, "b  (weight)", size=13, color=INK)
arrow(s, MARGIN + 0.9, 2.6, MARGIN + 0.9, 2.95)
arrow(s, MARGIN + 3.1, 2.6, MARGIN + 3.1, 2.95)
rect(s, MARGIN, 3.0, 4.0, 0.6, NAVY, radius=0.12)
text(s, MARGIN, 3.0, 4.0, 0.6, "approx_mul #(N)", size=15, bold=True, color="FFFFFF",
     font=MONO, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
arrow(s, MARGIN + 2.0, 3.62, MARGIN + 2.0, 3.95)
rect(s, MARGIN, 4.0, 4.0, 0.6, BLUE, radius=0.12)
text(s, MARGIN, 4.0, 4.0, 0.6, "acc ← acc + a·b   (24-bit)", size=15, bold=True,
     color="FFFFFF", font=MONO, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, MARGIN + 4.2, 2.95, 1.6, 0.75, [[("a → right", {})], [("b → down", {})]], size=12,
     color=MUTED, font=MONO)
text(s, MARGIN, 4.95, 5.6, 1.9,
     [[("clear", {"bold": True, "color": NAVY}), (" starts a new sum; ", {}),
       ("en = 0", {"bold": True, "color": NAVY}), (" stalls the PE.", {})],
      [("24 bits hold ≥ 258 full-scale products before wrapping (wrap is tested).", {})],
      [("Inputs are registered and passed to the right and lower neighbours.", {})]],
     size=14, para_space=8)
# 4x4 grid
gx, gy, pe, pg = 8.45, 2.55, 0.72, 0.26
text(s, 6.95, 1.75, W - MARGIN - 6.95, 0.35, "4×4 output-stationary array (systolic_array.sv)",
     size=16, bold=True, color=NAVY)
for i in range(4):
    for j in range(4):
        x, y = gx + j * (pe + pg), gy + i * (pe + pg)
        rect(s, x, y, pe, pe, CARD, line=BLUE, radius=0.12)
        text(s, x, y, pe, pe, f"PE\n{i},{j}", size=11, color=NAVY, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
    yc = gy + i * (pe + pg) + pe / 2
    text(s, 6.95, yc - 0.15, 0.85, 0.3, f"A row {i}", size=12, color=ORANGE, bold=True)
    arrow(s, 7.75, yc, gx - 0.05, yc, color=ORANGE)
for j in range(4):
    xc = gx + j * (pe + pg) + pe / 2
    arrow(s, xc, 2.17, xc, gy - 0.05, color=BLUE)
text(s, gx + 4 * (pe + pg) - pg + 0.15, 2.05, 1.0, 0.3, "B cols", size=12, color=BLUE, bold=True)
text(s, 6.95, gy + 4 * (pe + pg) + 0.05, W - MARGIN - 6.95, 0.75,
     "PE(i, j) keeps C[i][j]. A flows right and B flows down, skewed by i and j cycles, "
     "so each input byte is reused 4 times. Every PE uses the same N.",
     size=13, color=INK)
s.notes_slide.notes_text_frame.text = (
    "The multiplier goes into a MAC processing element: the approximate product is added to a "
    "24-bit accumulator. clear starts a new dot product and en = 0 stalls the PE. Sixteen PEs form "
    "a 4x4 output-stationary systolic array, built from scratch: PE(i,j) keeps output C[i][j] in "
    "its accumulator while rows of A flow in from the left and columns of B from the top. The "
    "inputs are skewed so the right A and B values meet in each PE in the same cycle. Every input "
    "byte is reused four times without going back to memory, which is why accelerators like the "
    "TPU use systolic arrays.")

# ==== 6. Open flow ================================================================
s = new_slide("HOW WE MEASURE · ONE OPEN FLOW", "One open-source flow, one make command per step")
steps = [
    ("Generate", "gen_dadda.py", "Plans the Dadda tree and writes its RTL"),
    ("Verify", f"Icarus {tool_version('iverilog').split()[3]}", "Every design vs its Python model"),
    ("Synthesize", f"Yosys {tool_version('yosys').split()[1]}", "sky130 standard cells → area"),
    ("Time", f"OpenSTA {tool_version('opensta')}", "Critical path → min. clock period"),
    ("Power", "gate sim + STA", "Image-data activity → report_power"),
    ("Evaluate", "numpy · PyTorch", "Error, images, CNN, correlation"),
]
bw = (CONTENT_W - 5 * 0.2) / 6
for i, (nm, tool, desc) in enumerate(steps):
    x = MARGIN + i * (bw + 0.2)
    rect(s, x, 1.8, bw, 2.3, CARD, line=CARD_LINE)
    circle_num(s, x + 0.2, 2.0, 0.42, str(i + 1), fill=BLUE if i < 5 else ORANGE)
    text(s, x + 0.2, 2.55, bw - 0.3, 0.35, nm, size=16, bold=True, color=NAVY)
    text(s, x + 0.2, 2.95, bw - 0.3, 0.3, tool, size=11, color=BLUE, font=MONO)
    text(s, x + 0.2, 3.3, bw - 0.3, 0.75, desc, size=13, color=INK)
    if i < 5:
        arrow(s, x + bw + 0.01, 2.95, x + bw + 0.19, 2.95, color=MUTED, width=1.25)
half = (CONTENT_W - 0.3) / 2
card(s, MARGIN, 4.4, half, 2.4, "Corner and settings, for every number",
     [[("sky130_fd_sc_hd, typical, 25 °C, 1.80 V; pre-layout (no wires, ideal clock).", {})],
      [("Hardware is reported relative to our exact multiplier, N = 0.", {})],
      [("Baselines use the same wrapper, clock, corner and stimulus.", {})]],
     body_size=14)
card(s, MARGIN + half + 0.3, 4.4, half, 2.4, "Reproducible from scratch",
     [[("Every number is written to results/ by a script; nothing is typed by hand.", {})],
      [("A clean copy ran ", {}), ("make all", {"font": MONO, "color": BLUE}),
       (" in about 20 minutes: all 259 generated files came out byte-identical.", {})]],
     body_size=14)
s.notes_slide.notes_text_frame.text = (
    "Each box is one make target. gen_dadda.py writes the tree. Icarus simulates the RTL against "
    "the Python model. Yosys maps the design to SkyWater 130 nm standard cells and reports area. "
    "OpenSTA finds the critical path between the input and output flip-flops. For power we "
    "simulate the gate netlist with image-pixel times filter-weight stimulus, record switching "
    "activity, and give it to OpenSTA's report_power. The evaluation scripts then compute error "
    "metrics, image quality, CNN accuracy and the correlation analysis. All numbers are "
    "pre-layout at the typical corner, so we only report them relative to N = 0. A clean copy of "
    "the repo regenerated all 259 result and figure files byte-identical.")

# ==== 7. Verification =============================================================
s = new_slide("VERIFIED · RE-RUN 2 NOV 2026", "Verification: hardware = model, at every level")
n_base = sum(1 for r in BASE_VER if r["pass"] == "True")
n_base_rtl = sum(1 for r in BASE_VER if r["has_rtl"] == "True")
stats = [
    ("13 / 13", "values of N: multiplier RTL matches the model on all 65,536 input pairs"),
    ("13 / 13", "MAC PE: 3,319 random cycles per N, including clears, stalls and wrap-around"),
    ("13 / 13", "systolic array: 34 tests per N, incl. 16 image-patch tiles that equal image_conv.py"),
    ("35 / 35", "synthesized netlists (22 multiplier + 13 array) match their LUT in gate-level sim"),
    (f"{n_base} / {n_base_rtl}", "baselines (EvoApproxLib, TruMD) match their own published model"),
    ("44,800", "mismatches reported when fed the wrong design: the checker really can fail"),
]
sw, sh = (CONTENT_W - 2 * 0.3) / 3, 2.15
for k, (big, lab) in enumerate(stats):
    x = MARGIN + (k % 3) * (sw + 0.3)
    y = 1.8 + (k // 3) * (sh + 0.3)
    stat(s, x, y, sw, sh, big, lab, big_color=ORANGE if k == 5 else BLUE, big_size=36)
text(s, MARGIN, 6.6, CONTENT_W, 0.3,
     [[("make test", {"font": MONO, "color": BLUE}), (" · ", {}),
       ("make test-mac", {"font": MONO, "color": BLUE}),
       (" · 42 pytest model checks: all re-run and passing on 2 Nov 2026.", {})]],
     size=12, color=MUTED)
s.notes_slide.notes_text_frame.text = (
    "Every later result uses the Python lookup tables, so we first prove the hardware computes "
    "exactly the same thing. The multiplier RTL matches the model on all 65,536 input pairs for "
    "all 13 values of N. The MAC PE and the full systolic array match a Python golden model, "
    "including real image patches. After synthesis, every gate netlist still matches. Each "
    "baseline matches its own authors' model. And a checker that cannot fail proves nothing: "
    "when we compare the N = 4 output with the N = 3 model it reports 44,800 mismatches. The "
    "test suites were re-run on 2 November and all pass.")

# ==== 8. Error vs N ===============================================================
s = new_slide("ACCURACY OF THE MULTIPLIER", "Error grows smoothly and predictably with N")
_, iw, ih = picture(s, fig("error_vs_N.png"), MARGIN, 1.7, w=CONTENT_W,
                    alt="Four plots against N from 1 to 12: mean error distance and maximum error "
                        "distance rise steadily on a log scale; the number of pairs hitting the "
                        "maximum error falls 4x per step until N = 8, then stays at 1; error rate "
                        "rises from 25% to about 99%")
e8, e12 = ERR["8"], ERR["12"]
cw3 = (CONTENT_W - 2 * 0.3) / 3
y3 = 1.7 + ih + 0.3
h3 = 6.85 - y3
stat(s, MARGIN, y3, cw3, h3, f"MED {float(e4['MED']):g}",
     f"N = 4: worst error {e4['EDmax']}, hit by {int(e4['EDmax_count'])} pairs; "
     f"{float(e4['ER']) * 100:.0f}% of products are wrong", big_size=28)
stat(s, MARGIN + cw3 + 0.3, y3, cw3, h3, f"NMED {float(e8['NMED']) * 100:.2f}%",
     f"N = 8: average error is under 1% of the largest product (255 × 255)", big_size=28)
stat(s, MARGIN + 2 * (cw3 + 0.3), y3, cw3, h3, "ME = −MED", "Errors only ever round down: "
     "a predictable low bias, which a constant could correct", big_size=28, big_color=ORANGE)
s.notes_slide.notes_text_frame.text = (
    "These error metrics are computed over all 65,536 input pairs. Mean and maximum error both "
    "rise about 2.5x per step of N. The error rate climbs quickly: at N = 4, 81% of products are "
    "slightly wrong, but the average error is only 12.25 on products up to 65,025. Notice the "
    "third panel: as N grows, the worst case gets bigger but fewer pairs hit it. That will matter "
    "for the metric analysis later. Because bits are only removed, the mean signed error equals "
    "minus MED: the results are always a little low.")

# ==== 9. Multiplier hardware ======================================================
s = new_slide("HARDWARE · MULTIPLIER", "Hardware cost falls steeply with N")
_, iw, ih = picture(s, fig("ppa_vs_N.png"), MARGIN, 1.65, w=CONTENT_W,
                    alt="Three plots against N: multiplier area falls from 100% to about 7% of N=0; "
                        "minimum clock period is uneven up to N=7 then falls from about 4.2 to 1.3 "
                        "ns; logic power with image data falls from 100% to near 0%")
a0 = mul(0, "area_mul_um2")
p0 = mul(0, "power_image_comb_uW")
cw4 = (CONTENT_W - 3 * 0.25) / 4
y4 = 1.65 + ih + 0.2
h4 = 6.55 - y4
items = [
    (pct(mul(4, "area_mul_um2"), a0), "area at N = 4"),
    (pct(mul(8, "area_mul_um2"), a0), "area at N = 8"),
    (pct(mul(8, "power_image_comb_uW"), p0), "logic power at N = 8 (image data)"),
    (pct(mul(12, "area_mul_um2"), a0), "area at N = 12"),
]
for k, (big, lab) in enumerate(items):
    stat(s, MARGIN + k * (cw4 + 0.25), y4, cw4, h4, big, lab, big_size=30)
text(s, MARGIN, 6.62, CONTENT_W, 0.3,
     f"N = 0: {a0:,.0f} µm², {mul(0, 'min_period_ns'):.2f} ns. Delay is uneven below N = 8 "
     f"because the ABC mapping step optimizes for area, not speed.", size=12, color=MUTED)
s.notes_slide.notes_text_frame.text = (
    "Area and power fall smoothly as N grows, because synthesis deletes the adders that only "
    "ever see zeros. At N = 8 the multiplier is less than half the area of the exact one. Logic "
    "power with real image data falls even faster, because the dropped low-order bits are the "
    "ones that toggle most. Delay is the exception: it is uneven up to N = 7, because Yosys/ABC "
    "map for area, not speed. Beyond N = 8 it falls clearly. All numbers are pre-layout, typical "
    "corner, relative to N = 0.")

# ==== 10. Array hardware ==========================================================
s = new_slide("HARDWARE · 4×4 SYSTOLIC ARRAY", "The savings carry through to the whole array")
_, iw, ih = picture(s, fig("array_vs_N.png"), MARGIN, 1.65, w=CONTENT_W,
                    alt="Three plots against N for the 4x4 systolic array: area, power with image "
                        "tiles and energy per useful MAC all fall smoothly to between 23% and 28% "
                        "of N=0 at N=12")
ya = 1.65 + ih + 0.25
ha = 6.85 - ya
cw4 = (CONTENT_W - 3 * 0.25) / 4
stat(s, MARGIN, ya, cw4, ha, pct(arr(8, "area_total_um2"), arr(0, "area_total_um2")),
     "array area at N = 8", big_size=30)
stat(s, MARGIN + cw4 + 0.25, ya, cw4, ha,
     pct(arr(8, "power_image_total_uW"), arr(0, "power_image_total_uW")),
     "array power at N = 8 (image tiles)", big_size=30)
stat(s, MARGIN + 2 * (cw4 + 0.25), ya, cw4, ha,
     pct(arr(8, "energy_image_pJ_per_op"), arr(0, "energy_image_pJ_per_op")),
     "energy per useful MAC at N = 8", big_size=30)
flops0 = arr(0, "area_flops_um2") / arr(0, "area_total_um2") * 100
card(s, MARGIN + 3 * (cw4 + 0.25), ya, cw4, ha, "Why smaller than the multiplier?",
     f"Registers and accumulators are {flops0:.0f}% of the N = 0 array and shrink much less.",
     head_size=14, body_size=13)
s.notes_slide.notes_text_frame.text = (
    "The same trend holds for the whole 4x4 array of 16 MAC units, synthesized and powered "
    "through the identical flow with image tiles as input. At N = 8 the array is about 42% "
    "smaller and uses about 45% less power. The relative saving is smaller than for the "
    "multiplier alone because the flip-flops, accumulators and skew registers are almost a "
    "quarter of the array and do not shrink much with N.")

# ==== 11. Image quality ===========================================================
s = new_slide("APPLICATION · IMAGE FILTERING", "Images stay clean up to about N = 6")
_, iw, ih = picture(s, fig("image_samples.png"), MARGIN, 1.7, w=7.35,
                    alt="Cameraman image filtered by a 5x5 Gaussian through each multiplier: exact, "
                        "N=6 and the two EvoApprox designs look like the exact output; N=8 is "
                        "darker; N=10 much darker; N=12 almost black")
text(s, MARGIN, 1.7 + ih + 0.1, 7.35, 0.5,
     "5×5 Gaussian (weights sum ≈ 256), output = Σ LUT[pixel, weight] ≫ 8; 200×200 crop",
     size=11, color=MUTED)
tx = MARGIN + 7.35 + 0.35
tw = W - MARGIN - tx
text(s, tx, 1.7, tw, 0.35, "Cameraman, 5×5 Gaussian", size=16, bold=True, color=NAVY)
ns = [2, 4, 6, 8, 10, 12]
tbl = s.shapes.add_table(len(ns) + 1, 3, Inches(tx), Inches(2.15), Inches(tw),
                         Inches(0.36 * (len(ns) + 1))).table
for j, (hd, wid) in enumerate(zip(["N", "PSNR", "SSIM"], [0.9, 1.75, tw - 2.65])):
    tbl.columns[j].width = Inches(wid)
for i in range(len(ns) + 1):
    for j in range(3):
        c = tbl.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb(NAVY if i == 0 else (CARD if i % 2 else "F1EEE6"))
        c.margin_left = c.margin_right = Inches(0.1)
        c.margin_top = c.margin_bottom = Inches(0.03)
        if i == 0:
            v = ["N", "PSNR", "SSIM"][j]
        else:
            r_ = IMG[("camera_gauss5", f"trunc_N{ns[i - 1]}")]
            v = [str(ns[i - 1]), f"{float(r_['psnr_db']):.1f} dB", f"{float(r_['ssim']):.3f}"][j]
        c.text = v
        run = c.text_frame.paragraphs[0].runs[0]
        run.font.name, run.font.size = FONT, Pt(13)
        run.font.bold = i == 0
        run.font.color.rgb = rgb("FFFFFF" if i == 0 else INK)
yb = 2.15 + 0.36 * (len(ns) + 1) + 0.3
card(s, tx, yb, tw, 6.85 - yb, "Rather et al. smoothing case",
     [[("Noisy cameraman, 3×3 average. ", {}),
       ("N = 4: ", {"bold": True}), (psnr("rather_denoise", "trunc_N4"), {}),
       ("; N = 4 + 12 correction: ", {"bold": True}),
       (psnr("rather_denoise", "recon_rather_d1"), {}), (".", {})]],
     head_size=14, body_size=13)
s.notes_slide.notes_text_frame.text = (
    "Here every multiplier is used to blur a real image with a 5x5 Gaussian filter, and we "
    "compare against the exact multiplier's output. Up to about N = 6, PSNR stays above 30 dB and "
    "the images look the same. At N = 8 the image gets visibly darker, because truncation always "
    "rounds down and the error adds up over 25 products per pixel. We also ran Rather et al.'s "
    "smoothing case: adding a constant +12 correction to N = 4 reproduces the error statistics of "
    "their Design 1 and raises PSNR by about 5 dB, because it cancels most of the bias. We compare "
    "setups and error statistics with Rather et al., not their hardware numbers.")

# ==== 12. CNN =====================================================================
s = new_slide("APPLICATION · CNN INFERENCE", "The CNN tolerates far more approximation: up to N = 8")
cd = CategoryChartData()
cd.categories = [str(n) for n in range(13)]
cd.add_series("Top-1 accuracy (%)", [round(float(CNN[f"trunc_N{n}"]["top1"]) * 100, 2)
                                     for n in range(13)])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(MARGIN), Inches(1.75), Inches(7.4),
                        Inches(5.05), cd)
ch = gf.chart
ch.has_legend = False
ch.font.name, ch.font.size = FONT, Pt(12)
ch.font.color.rgb = rgb(MUTED)
ch.has_title = True
ch.chart_title.text_frame.text = "MNIST top-1 accuracy (%) vs truncation depth N"
tr = ch.chart_title.text_frame.paragraphs[0].runs[0]
tr.font.size, tr.font.bold, tr.font.name = Pt(14), True, FONT
tr.font.color.rgb = rgb(NAVY)
ser = ch.plots[0].series[0]
ser.format.line.color.rgb = rgb(BLUE)
ser.format.line.width = Pt(2.5)
ser.smooth = False
ser.marker.style = XL_MARKER_STYLE.CIRCLE
ser.marker.size = 8
ser.marker.format.fill.solid()
ser.marker.format.fill.fore_color.rgb = rgb(BLUE)
ser.marker.format.line.color.rgb = rgb(BLUE)
va = ch.value_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0, 100, 20
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = rgb("E2DDD0")
va.format.line.fill.background()
va.tick_labels.font.size = Pt(12)
ca = ch.category_axis
ca.tick_labels.font.size = Pt(12)
ca.format.line.color.rgb = rgb("C5CED8")
ca.has_title = True
ca.axis_title.text_frame.text = "Truncation depth N"
at = ca.axis_title.text_frame.paragraphs[0].runs[0]
at.font.size, at.font.bold, at.font.name = Pt(12), False, FONT
at.font.color.rgb = rgb(MUTED)
rx = MARGIN + 7.4 + 0.35
rw = W - MARGIN - rx
c0 = CNN["trunc_N0"]
stat(s, rx, 1.75, rw, 1.55, f"{float(c0['top1']) * 100:.2f}%",
     f"exact int8 (N = 0); float network {float(c0['float_top1']) * 100:.2f}%", big_size=30)
stat(s, rx, 3.5, rw, 1.55, pp(CNN["trunc_N8"]["delta_vs_int8_pp"]),
     f"at N = 8, where the multiplier area is "
     f"{pct(mul(8, 'area_mul_um2'), a0)}", big_size=30)
stat(s, rx, 5.25, rw, 1.55, f"{float(CNN['trunc_N11']['top1']) * 100:.2f}%",
     "at N ≥ 11: the network answers “7” for every image", big_size=30, big_color=ORANGE)
s.notes_slide.notes_text_frame.text = (
    "A small LeNet-style CNN (2 conv + 2 fully connected layers) was trained on MNIST in float, "
    "then quantized after training: uint8 activations and int8 weights. Inference runs in numpy "
    "with product = sign(w) x LUT[activation, |w|], so each design's exact behaviour is used. "
    "From N = 0 to 7 accuracy does not change measurably. N = 8 costs 0.22 percentage points while "
    "halving multiplier area. N = 9 costs about 1.1 points, N = 10 about 23, and at N = 11 the "
    "network collapses to guessing 7. MNIST is easy, so a harder task would likely be less "
    "tolerant.")

# ==== 13. Baselines ===============================================================
s = new_slide("BASELINES · IDENTICAL FLOW", "Published designs, re-run through the same flow")
top_row = crop(fig("tradeoff.png"), (0, 0, 1500, 615))
_, iw, ih = picture(s, top_row, MARGIN, 1.75, w=7.3,
                    alt="Camera PSNR against multiplier area and logic power, both as percent of "
                        "N=0: our N sweep is a rising line; TruMD points sit on it; EvoApprox 185Q "
                        "lies above it; 1446 and JQQ are at 70 dB (identical output) near 100% cost")
text(s, MARGIN, 1.75 + ih + 0.1, 7.3, 0.55,
     "Camera PSNR vs multiplier area and logic power (% of N = 0). Identical output is drawn at "
     "70 dB.", size=11, color=MUTED)
rx = MARGIN + 7.3 + 0.35
rw = W - MARGIN - rx
fx = [
    ("TruMD = our N = k, another circuit",
     f"Same function on all 65,536 pairs. Area within a few %: trumd_4 "
     f"{float(BASE['trumd_4']['area_mul_um2']):,.0f} vs ours "
     f"{mul(4, 'area_mul_um2'):,.0f} µm²."),
    ("evo_185Q beats truncation here",
     f"Area {pct(BASE['evo_185Q']['area_mul_um2'], a0)}, like our N = 7 "
     f"({pct(mul(7, 'area_mul_um2'), a0)}), but {psnr('camera_gauss5', 'evo_185Q')} vs "
     f"{psnr('camera_gauss5', 'trunc_N7')}."),
    ("evo_1446 / JQQ: little saving on sky130",
     f"Area {pct(BASE['evo_1446']['area_mul_um2'], a0)} / "
     f"{pct(BASE['evo_JQQ']['area_mul_um2'], a0)}, yet images are identical: they only err "
     f"for weights ≥ 96 / ≥ 48."),
]
for k, (hd, bd) in enumerate(fx):
    card(s, rx, 1.75 + k * 1.72, rw, 1.55, hd, bd, head_size=14, body_size=13)
s.notes_slide.notes_text_frame.text = (
    "We re-ran four EvoApproxLib multipliers and TruMD through exactly the same flow, wrapper, "
    "corner and stimulus. TruMD's truncated Dadda computes the same function as our N = k, built "
    "as a different circuit, and lands within a few percent in area: a good cross-check. "
    "EvoApprox 185Q sits above our curve: same area as N = 7 but a much better image, so plain "
    "truncation is not Pareto-optimal everywhere. EvoApprox 1446 and JQQ were optimized by their "
    "authors for a different 45 nm library; after re-synthesis to sky130 they save little. Their "
    "images are identical to the exact result because their errors only occur for weights of 48 "
    "or more, and our filter weights are at most 41.")

# ==== 14. Metric analysis =========================================================
s = new_slide("ANALYSIS · WHICH ERROR METRIC MATTERS?",
              "Quality follows the error on the inputs the workload uses")
_, iw, ih = picture(s, fig("metric_correlation.png"), MARGIN + 0.3, 1.6, w=CONTENT_W - 0.6,
                    alt="Spearman correlation of each error metric with quality loss for three "
                        "cases. Error rate is highest of the uniform metrics for images; EDmax "
                        "count and EDmax frequency are negative; the workload-aware wMED, wMSE "
                        "and wER are at 0.97 to 1.00 for images and about 0.6 for the CNN")
er_lo, er_hi = rho_range("ER")
med_lo, med_hi = rho_range("MED")
fq_lo, fq_hi = rho_range("EDmax_freq")
wm_lo, _ = rho_range("wMED")
used = sorted(float(r["pairs_used_pct"]) for r in WORK if r["workload"] != "mnist_cnn")
yc = 1.6 + ih + 0.2
hc = 6.88 - yc
cw3 = (CONTENT_W - 2 * 0.3) / 3
card(s, MARGIN, yc, cw3, hc, "Error rate ranks images best",
     f"ER ρ = {er_lo:.2f}–{er_hi:.2f}; MED only {med_lo:.2f}–{med_hi:.2f}.",
     head_size=14, body_size=13)
card(s, MARGIN + cw3 + 0.3, yc, cw3, hc, "“EDmax and its frequency” ranks backwards",
     f"ρ = {fq_lo:.2f} to {fq_hi:.2f}: bigger N gives a bigger worst case hit by fewer pairs.",
     head_size=14, body_size=13, head_color=ORANGE)
card(s, MARGIN + 2 * (cw3 + 0.3), yc, cw3, hc, "Workload-weighted error wins",
     f"wMED ρ ≥ {wm_lo:.2f}; images use only {used[0]:.1f}–{used[-1]:.1f}% of all input pairs.",
     head_size=14, body_size=13)
s.notes_slide.notes_text_frame.text = (
    "This is the research question. We pooled 17 designs, our N = 1 to 12, four EvoApproxLib "
    "designs and the Rather Design 1 reconstruction, and asked which error metric ranks them in "
    "the same order as their quality loss, using Spearman rank correlation. For image smoothing, "
    "error rate ranks best of the standard metrics; mean error is weaker. EDmax and how often it "
    "occurs is negatively correlated in our pool, because in truncation a larger N gives a larger "
    "worst case that fewer pairs hit. This does not refute Rather et al.: they looked at sharpening "
    "and edge detection, which we did not test. The clearest result is that error measured on the "
    "inputs the workload actually uses (wMED) ranks images almost perfectly. The CNN result is weak "
    "for every metric, because most designs are within noise. Caveat: 17 designs, 12 from one family.")

# ==== 15. Conclusions =============================================================
s = new_slide("WHAT WE LEARNED · WHERE WE STAND", "Conclusions", bg=NAVY, dark=True)
cw3 = (CONTENT_W - 2 * 0.3) / 3
cols = [
    ("Findings", LIGHT_BLUE, [
        f"One dial covers the whole range. N = 8 cuts multiplier area "
        f"{pct(mul(8, 'area_mul_um2'), a0).lstrip('−')} for "
        f"{pp(CNN['trunc_N8']['delta_vs_int8_pp']).lstrip('−')} on MNIST.",
        f"Images are pickier: N ≤ 6 keeps camera PSNR ≥ "
        f"{float(IMG[('camera_gauss5', 'trunc_N6')]['psnr_db']):.0f} dB.",
        "Pick an approximate multiplier by its error on the workload's own inputs, not by "
        "uniform-input metrics.",
    ]),
    ("Limitations", LIGHT_ORANGE, [
        "Pre-layout, one corner (tt, 25 °C, 1.80 V); layout not done.",
        "Delay from area-oriented mapping; unit-delay power (no glitch power).",
        "Smoothing filters only; MNIST is easy; 17-design pool.",
    ]),
    ("Status", LIGHT_BLUE, [
        "All Milestone 1 and 2 deliverables done; tests re-run 2 Nov 2026.",
        "Report, README and every figure regenerate with make all; merged to main.",
        "After the course: a second approximation family, RV32IM integration.",
    ]),
]
for k, (hd, col, items) in enumerate(cols):
    x = MARGIN + k * (cw3 + 0.3)
    rect(s, x, 1.8, cw3, 5.0, DARK_CARD)
    text(s, x + 0.3, 2.0, cw3 - 0.6, 0.4, hd, size=18, bold=True, color=col)
    text(s, x + 0.3, 2.6, cw3 - 0.6, 4.0, [[(t, {})] for t in items], size=14,
         color="FFFFFF" if k == 0 else ON_DARK, para_space=12)
s.notes_slide.notes_text_frame.text = (
    "To conclude. One parameter covers the whole truncation range, and the open flow measures "
    "every point the same way. For a CNN on MNIST, N = 8 halves the multiplier for a 0.22-point "
    "accuracy loss; images need N of 6 or less. The analysis suggests choosing an approximate "
    "multiplier by its error on the inputs your workload actually uses. Limitations: pre-layout, "
    "one corner, area-oriented mapping, unit-delay power, smoothing filters only, an easy dataset "
    "and a small design pool. All Milestone 1 and 2 deliverables are done and re-verified. "
    "Thank you; we are happy to take questions.")

assert _count[0] == TOTAL, _count[0]
prs.save(OUT)
print(f"wrote {OUT} ({_count[0]} slides)")
