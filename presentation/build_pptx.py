"""Build the 15-minute talk as a .pptx (python-pptx, native charts and tables).

Run (conda env `manim`, which has python-pptx):
    python presentation/build_pptx.py
Writes presentation/MRS_talk_15min.pptx. Speaker notes come from presentation/deck_source (the web deck).
"""
import html
import json
import math
import os
import re

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "MRS_talk_15min.pptx")

HEAD = "Cambria"
BODY = "Calibri"


def rgb(h):
    return RGBColor.from_string(h)


INK, WHITE, ALT = "14213D", "FFFFFF", "F1F3F7"
MUTED, SOFT = "4A5568", "C9D3E6"
ON, OFF, PPO, RULE, ORC, BAD = "2F6FDB", "D9692A", "23885A", "8C96A5", "7B5EA7", "C2413B"
ON_T, OFF_T, PPO_T = "EAF0FB", "FBEEE5", "E6F3EC"

# speaker notes from the web deck
DECK = os.path.join(HERE, "deck_source", "project")
order = json.load(open(os.path.join(DECK, "deck.json")))["order"]
NOTES = {}
for sid in order:
    s = open(os.path.join(DECK, "slides", sid + ".html")).read()
    NOTES[sid] = html.unescape(re.search(r"<aside>(.*?)</aside>", s, re.S).group(1).strip())

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
WARN = []


# ------------------------------------------------------------------ helpers

def fit_check(text, w, h, size, name):
    """Rough overflow estimate: Calibri ≈ 0.5 em per char, line height 1.2 em."""
    cw = 0.52 * size / 72
    lines = 0
    for para in text.split("\n"):
        lines += max(1, math.ceil(len(para) * cw / max(w - 0.2, 0.1)))
    need = lines * size * 1.2 / 72 + 0.1
    if need > h + 0.02:
        WARN.append(f"{name}: '{text[:40]}…' needs ~{need:.2f}in, box {h:.2f}in")


def text(slide, x, y, w, h, s, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, name="text"):
    """s: str (\n = new paragraph) or list of paragraphs, each a list of (text, opts) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = anchor
    paras = s if isinstance(s, list) else [[(p, {})] for p in s.split("\n")]
    plain = "\n".join("".join(r[0] for r in p) for p in paras)
    fit_check(plain, w, h, size, name)
    for i, runs in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, name="shape"):
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = name
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    sh.line.fill.background()
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.06
    return sh


def new_slide(sid, bg=WHITE, eyebrow=None, title=None, num=None, dark=False, title_color=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(bg)
    if eyebrow:
        text(s, 0.6, 0.35, 12.1, 0.35, eyebrow.upper(), size=12, bold=True,
             color=("8FB4F2" if dark else (title_color or ON)), name="eyebrow")
    if title:
        text(s, 0.6, 0.68, 12.1, 0.8, title, size=32, bold=True, font=HEAD,
             color=(WHITE if dark else (title_color or INK)), name="title")
    if num:
        text(s, 11.7, 6.95, 1.0, 0.35, str(num), size=11, color=(SOFT if dark else MUTED),
             align=PP_ALIGN.RIGHT, name="page number")
    s.notes_slide.notes_text_frame.text = NOTES[sid]
    return s


def style_axis_text(ax, size=12, color=MUTED):
    ax.tick_labels.font.size = Pt(size)
    ax.tick_labels.font.color.rgb = rgb(color)
    ax.tick_labels.font.name = BODY


def column_chart(slide, x, y, w, h, cats, vals, colors, vmin, vmax, labels=None, fmt='0.000', name="chart"):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("score", vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    ch = gf.chart
    ch.has_legend = False
    ch.font.name = BODY
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(13)
    dl.font.bold = True
    dl.font.color.rgb = rgb(INK)
    ser = plot.series[0]
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(c)
        if labels and labels[i]:
            pt.data_label.text_frame.text = labels[i]
            pt.data_label.position = XL_LABEL_POSITION.OUTSIDE_END
            r = pt.data_label.text_frame.paragraphs[0].runs[0].font
            r.size, r.bold, r.color.rgb = Pt(13), True, rgb(INK)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = vmin, vmax
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E2E6EC")
    va.format.line.fill.background()
    va.tick_labels.number_format = '0.00' if vmax <= 1 else '0'
    va.tick_labels.number_format_is_linked = False
    style_axis_text(va, 11)
    ca = ch.category_axis
    ca.format.line.color.rgb = rgb(INK)
    style_axis_text(ca, 12)
    return ch


def margin_chart(slide, x, y, w, h, cats, mids, colors, labels, lim, name="margin chart"):
    """Horizontal bars of 'PPO minus the best rule'; label shows the range over 3 training runs."""
    cd = CategoryChartData()
    cd.categories = list(reversed(cats))
    cd.add_series("PPO minus best rule", list(reversed(mids)))
    gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    ch = gf.chart
    ch.has_legend = False
    ch.font.name = BODY
    plot = ch.plots[0]
    plot.gap_width = 70
    ser = plot.series[0]
    ser.invert_if_negative = False
    for i, (c, lab) in enumerate(zip(reversed(colors), reversed(labels))):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(c)
        pt.data_label.text_frame.text = lab
        pt.data_label.position = XL_LABEL_POSITION.OUTSIDE_END
        f = pt.data_label.text_frame.paragraphs[0].runs[0].font
        f.size, f.bold, f.color.rgb = Pt(14), True, rgb(c)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = -lim, lim
    va.has_major_gridlines = False
    va.tick_labels.number_format = '+0.000;−0.000;0'
    va.tick_labels.number_format_is_linked = False
    style_axis_text(va, 11)
    ca = ch.category_axis
    from pptx.enum.chart import XL_TICK_LABEL_POSITION
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    ca.format.line.color.rgb = rgb(INK)
    style_axis_text(ca, 14, INK)
    return ch


def table(slide, x, y, w, rows, col_w, size=14, row_h=0.42, fills=None, colors=None, header_fill=INK, name="table"):
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    gf.name = name
    t = gf.table
    t.first_row = True
    t.horz_banding = False
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.1)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = rgb(header_fill)
            else:
                c.fill.fore_color.rgb = rgb((fills or {}).get(i, WHITE if i % 2 else "F7F8FA"))
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = val
            fit_check(val, col_w[j], row_h, size, f"{name} r{i}c{j}")
            for p in tf.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.name = BODY
                    r.font.bold = (i == 0)
                    col = WHITE if i == 0 else ((colors or {}).get((i, j), INK))
                    r.font.color.rgb = rgb(col)
    return t


def card(slide, x, y, w, h, fill, name="card"):
    return rect(slide, x, y, w, h, fill, MSO_SHAPE.ROUNDED_RECTANGLE, name=name)


# ------------------------------------------------------------------ slides

# 1 cover
s = new_slide("cover", bg=INK)
text(s, 0.8, 0.9, 11, 0.4, "MULTI-ROBOT SYSTEMS · COURSE PROJECT", size=14, bold=True, color="8FB4F2", name="eyebrow")
text(s, 0.8, 2.2, 11.8, 1.3, "Think onboard, or ask the edge?", size=46, bold=True, font=HEAD, color=WHITE, name="title")
text(s, 0.8, 3.6, 11.2, 1.2, "Adaptive edge offloading for small drones: when reinforcement learning beats simple rules, and when it doesn’t",
     size=24, color=SOFT, name="subtitle")
text(s, 0.8, 6.2, 11, 0.5, "Sanbaj Ansari · Abhijeet Pandey · November 2026", size=18, color=SOFT, name="authors")

# 2 problem
s = new_slide("problem", eyebrow="The problem", title="A tiny drone must spot obstacles 10× a second", num=2)
for cx, fill, head, big, bcol, body in [
    (0.6, ON_T, "A · Think onboard", "≈ 35 ms", ON,
     "A small model on the drone’s own chip. Always on time, but less accurate (we first assumed 75%)."),
    (6.85, OFF_T, "B · Offload to the edge", "48 ms – 1.4 s", OFF,
     "Send the image over WiFi to a nearby server with a big model. Accurate (about 95%), but only useful if the answer comes back in time."),
]:
    card(s, cx, 1.8, 5.9, 3.7, fill)
    text(s, cx + 0.35, 2.05, 5.2, 0.5, head, size=22, bold=True, font=HEAD, name="card title")
    text(s, cx + 0.35, 2.65, 5.2, 0.8, big, size=40, bold=True, color=bcol, name="card number")
    text(s, cx + 0.35, 3.6, 5.2, 1.6, body, size=17, color=MUTED, name="card body")
text(s, 0.6, 5.85, 12.1, 0.9, "For every image: which one? The drone can’t see how good the WiFi is right now. It only gets indirect clues.",
     size=18, color=MUTED, name="takeaway")

# 3 budget
s = new_slide("budget", eyebrow="The deadline", title="A late answer is worth nothing", num=3)
X0, MS = 3.3, 0.045
dl = X0 + 100 * MS
rect(s, dl - 0.02, 1.75, 0.04, 3.75, BAD, name="deadline line")
text(s, dl + 0.1, 1.7, 3, 0.35, "deadline: 100 ms", size=14, bold=True, color=BAD, name="deadline label")
rows = [("Onboard", [(35, ON)], "35 ms · on time", INK),
        ("Offload, good WiFi", [(8, RULE), (28, OFF), (12, "3BA7A0")], "48 ms · on time", INK),
        ("Offload, weak WiFi", [(8, RULE), (77, OFF), (12, "3BA7A0")], "97 ms · just in time", INK),
        ("Offload, bad WiFi", [(8, RULE), (150, OFF), (12, "3BA7A0")], "170 ms · late", BAD)]
for i, (lab, segs, res, rc) in enumerate(rows):
    yy = 2.2 + i * 0.8
    text(s, 0.6, yy, 2.6, 0.5, lab, size=16, anchor=MSO_ANCHOR.MIDDLE, name="row label")
    xx = X0
    for ms, c in segs:
        rect(s, xx, yy, ms * MS, 0.5, c, name="latency segment")
        xx += ms * MS
    text(s, xx + 0.15, yy, 2.6, 0.5, res, size=16, bold=(rc == BAD), color=rc, anchor=MSO_ANCHOR.MIDDLE, name="row result")
for i, (c, lab) in enumerate([(RULE, "prepare image 8 ms"), (OFF, "WiFi there and back"), ("3BA7A0", "big model 12 ms")]):
    rect(s, 0.6 + i * 3.4, 5.95, 0.3, 0.3, c, name="legend swatch")
    text(s, 1.0 + i * 3.4, 5.9, 2.9, 0.4, lab, size=14, color=MUTED, name="legend label")

# 4 scoring
s = new_slide("scoring", bg=ALT, eyebrow="How we keep score · who competes", title="One number per method: average points per image", num=4)
text(s, 0.6, 1.8, 4.2, 1.7, [[("+1  ", {"bold": True, "color": PPO}), ("on time and correct", {})],
                             [("  0  ", {"bold": True}), ("on time, wrong", {})],
                             [("−1  ", {"bold": True, "color": BAD}), ("late or lost", {})]], size=22, name="reward")
text(s, 0.6, 3.6, 4.2, 1.6, "Always onboard ≈ 0.75 (the floor)\nPerfect WiFi, always offload ≈ 0.95 (the ceiling)\n+0.01 = one more good answer per 100 images",
     size=14, color=MUTED, name="score range")
table(s, 5.1, 1.8, 7.6, [
    ["Method", "How it decides"],
    ["Always onboard / offload", "Never / always offloads"],
    ["Ping rule", "Offload if the last ping was fast"],
    ["Probe rule", "Ping fine AND last offload fast; back off after a slow one"],
    ["RSSI · map rules", "Signal strong enough · never at known bad spots"],
    ["PPO (learner)", "64-64 neural network trained by trial and error"],
    ["Oracle (cheater)", "Sees the true WiFi: best possible score"],
], [2.6, 5.0], size=13, row_h=0.5, name="methods table")
text(s, 0.6, 5.85, 12.1, 0.8, "Fair testing: rules tuned and PPO trained on different random flights than the test; every method sees the same flights; "
     "3 PPO training runs; paired 95% confidence intervals.", size=14, color=MUTED, name="fair testing")

# 5 roadmap
s = new_slide("roadmap", eyebrow="Roadmap", title="Six steps, each one more realistic", num=5)
steps = [("Oct 25 · Stage 1", "Simple simulator", "Made-up WiFi patterns and hidden slow-downs (Gymnasium + PPO)", ON_T),
         ("Oct 28 · Stage 2", "Isaac Lab arena", "3D drone on patrol; WiFi set by walls, distance and interference zones", ON_T),
         ("Nov 15 · Real WiFi", "ESP32 recordings", "13-spot map of an apartment plus a 3-loop walking “flight”", OFF_T),
         ("Nov 15", "Replay + made-up worlds", "Real traces in the simulator; random apartments built from them", OFF_T),
         ("Nov 25", "Apartment in Isaac", "Train in the rebuilt apartment, test on the recorded walk", PPO_T),
         ("Nov 25", "Teams + real accuracy", "3 drones share one WiFi; camera models measured", PPO_T)]
for i, (d, t_, b, f) in enumerate(steps):
    cx, cy = 0.6 + (i % 3) * 4.1, 1.75 + (i // 3) * 2.5
    card(s, cx, cy, 3.9, 2.25, f)
    text(s, cx + 0.3, cy + 0.2, 3.3, 0.35, f"{i + 1} · {d}", size=13, color=MUTED, name="step date")
    text(s, cx + 0.3, cy + 0.6, 3.4, 0.5, t_, size=18, bold=True, font=HEAD, name="step title")
    text(s, cx + 0.3, cy + 1.15, 3.3, 0.95, b, size=14, color=MUTED, name="step body")

# 6 stage 1
s = new_slide("stage1", eyebrow="Stage 1 · simple simulator", title="PPO learns well, but a good rule is just as good", num=6)
text(s, 0.6, 1.6, 7.9, 0.4, "With hidden slow-downs (ping looks fine, photo is 3× slower) · score per image",
     size=13, color=MUTED, name="chart caption")
column_chart(s, 0.6, 2.0, 7.9, 4.7, ["Always\noffload", "Always\nonboard", "Ping\nrule", "Probe\nrule", "PPO", "Oracle"],
             [0.684, 0.744, 0.722, 0.830, 0.838, 0.909], [OFF, ON, RULE, RULE, PPO, ORC], 0.6, 0.95, name="stage 1 chart")
for i, (h_, b) in enumerate([("Clean WiFi", "PPO 0.905 = oracle 0.905, but the ping rule scores 0.906."),
                             ("Hidden slow-downs", "Ping rule breaks (0.722); probe rule 0.830 ≈ PPO 0.838."),
                             ("New networks", "A rule re-tuned to each network beat or tied PPO on all 14 (PPO up to −0.042).")]):
    text(s, 8.9, 1.9 + i * 1.6, 3.8, 0.45, h_, size=20, bold=True, font=HEAD, name="finding title")
    text(s, 8.9, 2.4 + i * 1.6, 3.8, 0.95, b, size=15, color=MUTED, name="finding body")

# 7 isaac
s = new_slide("isaac", bg=ALT, eyebrow="Stage 2 · Isaac Lab arena", title="Learning wins when WiFi depends on place", num=7)
table(s, 0.6, 1.75, 12.1, [
    ["Round", "Setting", "Best rule", "PPO", "Oracle"],
    ["1", "Walls + hidden slow-downs", "0.768", "0.762–0.768", "0.809"],
    ["2", "+ 3 interference zones (ping looks normal)", "0.758", "0.750, all onboard", "0.789"],
    ["3", "Zones only, PPO gets raw x, y", "0.762", "0.750–0.758", "0.796"],
    ["4", "Zones only, x, y as Fourier “waves”", "0.762", "0.792 (3/3 runs)", "0.796"],
], [1.0, 5.3, 1.8, 2.4, 1.6], size=15, row_h=0.55, fills={4: PPO_T}, colors={(4, 3): PPO}, name="rounds table")
text(s, 0.6, 5.0, 3.0, 1.1, "+0.030", size=54, bold=True, font=HEAD, color=PPO, name="big number")
text(s, 3.7, 5.0, 9.0, 1.5, "First clear win: 88% of the rule-to-oracle gap closed, over rules that only knew the zones. Later stress "
     "tests (slide 15): a rule given the full map does slightly better, and a moved zone breaks PPO.",
     size=15, color=MUTED, name="caveats")

# 8 esp32
s = new_slide("esp32", bg=INK, eyebrow="Real WiFi · ESP32 recorder", title="We measured real WiFi in an apartment", num=8, dark=True)
text(s, 0.6, 1.8, 6.2, 1.0, "An ESP32 WiFi board stood in for the drone; the laptop ran a hotspot and played the edge server.",
     size=18, color=SOFT, name="setup")
text(s, 0.6, 3.0, 6.2, 3.2, "10× per second: ping, 12 KB “photo” send time, signal strength (RSSI)\n"
     "Map: 13 spots, desk to patio (11 m, several walls)\n"
     "“Flight”: route walked 3 times, ~15 min, 8,993 samples, none lost", size=16, color=SOFT, name="setup list")
text(s, 7.3, 1.8, 5.4, 1.0, "≈ 3 ms", size=54, bold=True, font=HEAD, color="8FB4F2", name="ping number")
text(s, 7.3, 2.85, 5.4, 0.4, "ping, at every single spot", size=15, color=SOFT, name="ping label")
text(s, 7.3, 3.7, 5.4, 1.0, "12 ms → 1.4 s", size=54, bold=True, font=HEAD, color="F0A06A", name="send number")
text(s, 7.3, 4.75, 5.4, 0.7, "photo send time: desk → worst moment near the patio", size=15, color=SOFT, name="send label")

# 9 trace
s = new_slide("trace", eyebrow="The recorded walk · real data", title="Pings stay flat while photo sends spike", num=9)
tr = json.load(open(os.path.join(ROOT, "explainer_video", "data", "flight_trace.json")))
xy = XyChartData()
sx = xy.add_series("photo send time (slowest per second, cut at 200 ms)")
for t_, v in zip(tr["t"][::2], [max(tr["xfer"][i:i + 2]) for i in range(0, len(tr["t"]), 2)]):
    sx.add_data_point(t_ / 60, min(v, 200))
sp = xy.add_series("ping")
for t_, v in zip(tr["t"][::6], tr["ping"][::6]):
    sp.add_data_point(t_ / 60, v)
sd = xy.add_series("100 ms deadline")
sd.add_data_point(0, 100)
sd.add_data_point(15.1, 100)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(0.6), Inches(1.6), Inches(12.1), Inches(4.5), xy)
gf.name = "trace chart"
ch = gf.chart
ch.font.name = BODY
ch.has_legend = True
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(12)
from pptx.enum.chart import XL_LEGEND_POSITION
ch.legend.position = XL_LEGEND_POSITION.TOP
for ser, c, wd in zip(ch.plots[0].series, [OFF, ON, BAD], [1.25, 2.5, 2.0]):
    ser.format.line.color.rgb = rgb(c)
    ser.format.line.width = Pt(wd)
    ser.smooth = False
from pptx.enum.dml import MSO_LINE_DASH_STYLE
ch.plots[0].series[2].format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
va, ca = ch.value_axis, ch.category_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0, 200, 50
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = rgb("E2E6EC")
va.has_title = True
va.axis_title.text_frame.text = "milliseconds"
ca.minimum_scale, ca.maximum_scale, ca.major_unit = 0, 15, 5
ca.has_title = True
ca.axis_title.text_frame.text = "minutes into the walk"
for ax in (va, ca):
    style_axis_text(ax, 11)
    ax.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    ax.axis_title.text_frame.paragraphs[0].runs[0].font.color.rgb = rgb(MUTED)
text(s, 0.6, 6.25, 12.1, 0.65, "Spikes repeat at the same place each loop: 92% of sends over 100 ms happened between the sofa and the patio. "
     "Clue vs send time (correlation): ping 0.14 · RSSI 0.36 · location 0.40.", size=14, color=MUTED, name="trace caption")

# 10 replay
s = new_slide("replay", bg=ALT, eyebrow="Replaying real WiFi · 60 ms deadline", title="Real walk: a signal-strength rule ties PPO", num=10)
text(s, 0.6, 1.6, 8.4, 0.4, "Trained and tuned on the 13-spot map; tested on the recorded walk · score per image",
     size=13, color=MUTED, name="chart caption")
column_chart(s, 0.6, 2.0, 8.4, 4.5, ["Always\noffload", "Always\nonboard", "Probe\nrule", "Map\nrule", "RSSI\nrule", "PPO +\nRSSI", "Oracle*"],
             [0.736, 0.749, 0.850, 0.851, 0.868, 0.8625, 0.927], [OFF, ON, RULE, RULE, RULE, PPO, ORC], 0.6, 0.95,
             labels=[None, None, None, None, None, "0.853–0.872", None], name="replay chart")
for i, (h_, b) in enumerate([("RSSI rule", "Offload if signal > −77 dBm. Best rule."),
                             ("PPO, 3 runs", "0.872, 0.870, 0.853: two slightly ahead, one behind. A tie."),
                             ("At 100 ms", "Little to gain: always offload 0.911, best rule 0.925.")]):
    text(s, 9.3, 1.9 + i * 1.5, 3.4, 0.45, h_, size=20, bold=True, font=HEAD, name="finding title")
    text(s, 9.3, 2.4 + i * 1.5, 3.4, 0.9, b, size=15, color=MUTED, name="finding body")
text(s, 0.6, 6.55, 8.4, 0.35, "*Hindsight oracle: knows each photo’s actual send time.", size=12, color=MUTED, name="footnote")

# 11 generated
s = new_slide("generated", eyebrow="Made-up apartments · 60 ms deadline", title="Made-up worlds made PPO too careful", num=11)
text(s, 0.6, 1.6, 12.1, 0.4, "PPO minus the best rule, 3 training runs each", size=13, color=MUTED, name="chart caption")
margin_chart(s, 0.6, 1.95, 12.1, 2.1, ["New made-up apartments", "The real recorded walk"], [0.0125, -0.0095], [PPO, BAD],
             ["+0.012 to +0.013", "−0.006 to −0.013"], 0.02)
for cx, big, col, body in [(0.6, "50% vs 89%", OFF, "How often PPO offloaded on the real walk, versus the hindsight oracle: far too cautious."),
                           (6.85, "−62 vs −77 dBm", ON, "The best signal cut-off in made-up worlds versus the real apartment. Calibration is place-specific.")]:
    card(s, cx, 4.35, 5.9, 2.35, ALT)
    text(s, cx + 0.35, 4.55, 5.2, 0.8, big, size=36, bold=True, font=HEAD, color=col, name="stat")
    text(s, cx + 0.35, 5.4, 5.2, 1.1, body, size=16, color=MUTED, name="stat body")

# 12 apartment
s = new_slide("apartment", bg=ALT, eyebrow="Real apartment rebuilt in Isaac Lab · 60 ms", title="Calibrate to the place, then learn", num=12)
text(s, 0.6, 1.55, 12.1, 0.7, "Trained in the simulated apartment (WiFi replayed from the nearest recorded spot), then tested on the real walk "
     "against the RSSI rule (0.867).", size=16, color=MUTED, name="setup")
margin_chart(s, 0.6, 2.3, 12.1, 3.4, ["PPO, ping clues only", "PPO + position", "PPO + RSSI + position", "PPO + RSSI"],
             [-0.0465, -0.0315, -0.002, 0.0045], [BAD, BAD, BAD, PPO],
             ["−0.045 to −0.048", "−0.026 to −0.037", "−0.001 to −0.003", "+0.004 to +0.005 (3/3)"], 0.06)
text(s, 0.6, 5.85, 12.1, 0.95, "Memorised positions didn’t transfer to the real walk. Also tried: pre-training on made-up worlds (small help, "
     "not better), more realistic made-up worlds (still too careful), 100 ms deadline (+0.001 to +0.002).",
     size=14, color=MUTED, name="also tried")

# 13 teams
s = new_slide("teams", bg=OFF, eyebrow="Teams of 3 drones · one WiFi · one server",
              title="Coordination is where learning clearly pays off", num=13, title_color=INK)
for sh in s.shapes:
    if sh.name in ("eyebrow", "page number"):
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                r.font.color.rgb = rgb(INK)
text(s, 0.6, 1.75, 4.6, 1.3, "+0.008", size=72, bold=True, font=HEAD, color=INK, name="big number")
text(s, 0.6, 3.1, 4.6, 2.0, "Teams of 3: teammate-aware PPO beats every team rule, 3/3 runs, at both deadlines. With 5 drones: +0.022 (slide 16).",
     size=18, color=INK, name="big number label")
table(s, 5.5, 1.85, 7.2, [
    ["Real walk, vs best team rule", "100 ms", "60 ms"],
    ["PPO + RSSI", "−0.002 to −0.003", "−0.010 to −0.013"],
    ["PPO + RSSI + teammates", "+0.004 to +0.008", "+0.006 to +0.007"],
    ["Always offload (score)", "0.36 (road jams)", "−0.61"],
], [3.0, 2.1, 2.1], size=15, row_h=0.6, fills={2: PPO_T}, colors={(2, 1): PPO, (2, 2): PPO}, name="teams table")
text(s, 0.6, 5.55, 12.1, 1.1, "Photos share one road: when everyone offloads, everyone is late. PPO’s one extra input, the share of teammates "
     "who offloaded last tick, is what makes it win.", size=18, color=INK, name="explanation")

# 14 accuracy
s = new_slide("accuracy", eyebrow="Checking our biggest guess", title="The onboard model is far better than we assumed", num=14)
table(s, 0.6, 1.8, 7.8, [
    ["Accuracy on new rendered frames", "Normal scenes", "Hard scenes"],
    ["Guess the most common answer", "60.2%", "42.6%"],
    ["Onboard-sized model", "93.4%", "84.6%"],
    ["Edge model", "95.4%", "89.5%"],
    ["Gap (edge − onboard)", "2.0 points", "4.9 points"],
], [3.8, 2.0, 2.0], size=15, row_h=0.55, fills={4: ON_T}, name="accuracy table")
text(s, 8.9, 1.8, 3.8, 1.2, "2–5", size=66, bold=True, font=HEAD, color=ON, name="big number")
text(s, 8.9, 3.05, 3.8, 1.0, "points of real accuracy gap, not the 20 we assumed (75% vs 95%).", size=16, color=MUTED, name="big number label")
text(s, 0.6, 5.2, 12.1, 1.1, "With these numbers the stakes shrink: always-onboard is only 0.006 below the best rule, and PPO ≈ the tuned "
     "RSSI rule (+0.001 to +0.003 on the normal real walk).", size=18, color=MUTED, name="takeaway")

# 15 stress tests
s = new_slide("stress", eyebrow="Stress tests · Isaac arena", title="The learned-map win is real, but fragile", num=15)
Y, N, U = "1C6E48", "A8332E", "8A5A00"
table(s, 0.6, 1.75, 12.1, [
    ["Check", "Result", "Verdict"],
    ["Give a rule the full WiFi map", "Rule 0.795 vs PPO 0.792 (oracle 0.796)", "Rule wins"],
    ["Move one zone after training", "PPO 0.713, below always-onboard 0.750", "PPO breaks"],
    ["Hidden slow-downs back on", "PPO 0.761–0.762 vs best rule 0.758", "Small win (+0.003, 3/3)"],
], [4.2, 4.8, 3.1], size=16, row_h=0.65, colors={(1, 2): N, (2, 2): N, (3, 2): Y}, name="stress table")
text(s, 0.6, 4.75, 12.1, 1.4, "PPO’s value here is learning the map by itself, without a survey. It doesn’t beat a rule that is handed "
     "the map, and its memorised map fails if the layout changes.", size=20, color=MUTED, name="takeaway")

# 16 bigger teams
s = new_slide("teams5", bg=ALT, eyebrow="Bigger teams · real accuracy · recorded walk",
              title="Bigger teams, bigger gains from learning", num=16)
text(s, 0.6, 1.55, 12.1, 0.4, "Teammate-aware PPO minus the best team rule, real walk, 3 training runs each", size=13, color=MUTED,
     name="chart caption")
margin_chart(s, 0.6, 1.95, 12.1, 3.9, ["3 drones, 100 ms", "3 drones, measured accuracy", "5 drones, 100 ms", "5 drones, 60 ms"],
             [0.006, 0.003, 0.0225, -0.0005], [PPO, PPO, PPO, RULE],
             ["+0.004 to +0.008", "+0.001 to +0.005", "+0.022 to +0.023 (3/3)", "−0.005 to +0.004 (tie)"], 0.03)
text(s, 0.6, 6.0, 12.1, 0.8, "With 5 drones at 60 ms, offloading rarely pays even for the oracle (33% of the time), so PPO ties a turn-taking rule.",
     size=15, color=MUTED, name="footnote")

# 17 scorecard
s = new_slide("scorecard", bg=ALT, title="What worked, what didn’t", num=17)
sc = [("PPO learns a near-perfect switch (simple simulator)", "Yes", Y),
      ("PPO beats a well-tuned rule (one drone, ping clues)", "No", N),
      ("Training on random networks beats re-tuning a rule", "No", N),
      ("PPO learns a hidden location map (Isaac, Fourier features)", "Yes, +0.030 over map-less rules", Y),
      ("…beats a rule given the map, or survives a moved zone", "No (0.792 vs 0.795; 0.713)", N),
      ("Pings miss real WiFi slow-downs (ESP32)", "Yes", Y),
      ("PPO trained on made-up worlds transfers to the real walk", "No, too careful", N),
      ("Apartment-trained PPO + RSSI beats the best rule on the real walk", "Yes, small (+0.005)", Y),
      ("Teammate-aware PPO beats team rules, 3 drones (real walk)", "Yes (+0.004–0.008; measured +0.001–0.005)", Y),
      ("Teammate-aware PPO beats team rules, 5 drones, 100 ms", "Yes (+0.022)", Y),
      ("Onboard vs edge accuracy gap is large", "No (2–5 points)", N),
      ("Works on a real flying drone", "Not tested yet", U)]
table(s, 0.6, 1.55, 12.1, [["Claim", "Result"]] + [[a, b] for a, b, _ in sc], [7.6, 4.5], size=13, row_h=0.41,
      colors={(i + 1, 1): c for i, (_, _, c) in enumerate(sc)}, name="scorecard table")

# 18 takeaways
s = new_slide("takeaways", eyebrow="Take-aways", title="Measure first, then learn what rules can’t", num=18)
tk = [("Calibration beats cleverness. ", "A simple rule tuned to the real place is very hard to beat."),
      ("Pings can lie. ", "Sends went 12 ms → 1.4 s while pings stayed at 3 ms. Signal strength is a better clue."),
      ("Learning pays off most on coordination: ", "+0.004 to +0.008 with 3 drones, +0.022 with 5."),
      ("Generalists can be too careful ", "for an easier real place."),
      ("Measure before you optimise: ", "the accuracy gap was 2–5 points, not 20.")]
for i, (a, b) in enumerate(tk):
    yy = 1.75 + i * 0.98
    rect(s, 0.6, yy + 0.05, 0.5, 0.5, ON, MSO_SHAPE.OVAL, name="number circle")
    text(s, 0.6, yy + 0.05, 0.5, 0.5, str(i + 1), size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, name="number")
    text(s, 1.3, yy, 6.7, 0.9, [[(a, {"bold": True}), (b, {"color": MUTED})]], size=16, name="takeaway")
card(s, 8.5, 1.75, 4.2, 4.75, OFF_T)
text(s, 8.85, 2.0, 3.6, 0.5, "Next steps", size=22, bold=True, font=HEAD, name="next steps title")
text(s, 8.85, 2.7, 3.6, 3.6, "Real flights once drone hardware is available\nMore places and recordings\n"
     "Several and mobile ground stations (in progress)\nIsaac’s own camera rendering (blocked by a driver bug)", size=16, color=MUTED,
     name="next steps")

# 19 questions
s = new_slide("questions", bg=INK)
text(s, 0.8, 0.9, 11, 0.4, "THANK YOU", size=14, bold=True, color="8FB4F2", name="eyebrow")
text(s, 0.8, 2.4, 11, 1.3, "Questions?", size=60, bold=True, font=HEAD, color=WHITE, name="title")
text(s, 0.8, 3.8, 11.2, 1.0, "Also available: a 33-minute animated explainer video of the full project, the code, all result tables and notes.",
     size=20, color=SOFT, name="materials")
text(s, 0.8, 6.2, 11, 0.5, "Sanbaj Ansari · Abhijeet Pandey", size=18, color=SOFT, name="authors")

prs.core_properties.title = "Think onboard, or ask the edge? Adaptive edge offloading for small drones"
prs.core_properties.author = "Sanbaj Ansari, Abhijeet Pandey"
prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
print("\n".join(WARN) if WARN else "no overflow warnings")
