"""Shared helpers for the project explainer videos (3b1b manimgl, no LaTeX needed)."""
import json
import os
import textwrap

from manimlib import *

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "Lato"
MONO = "DejaVu Sans Mono"

# One colour per idea, used the same way in every chapter.
C_ONBOARD = BLUE_C      # think on the drone
C_OFFLOAD = ORANGE      # send the photo to the edge server
C_RULE = GREY_B         # hand-written rules
C_PPO = GREEN_C         # the learned policy
C_ORACLE = PURPLE_B     # the cheating upper bound
C_BAD = RED_C
C_GOOD = GREEN_B
C_NOTE = YELLOW_C

READ_WPS = 2.6          # words per second a first-time viewer can comfortably read


def T(text, size=32, color=WHITE, **kw):
    # manimgl 1.7 Text ignores `color=`; fill_color works and keeps t2c highlights.
    return Text(text, font=FONT, font_size=size, fill_color=color, **kw)


_Dot = Dot


def Dot(*args, color=None, **kw):
    # manimgl's Dot ignores `color=`; map it to fill_color.
    if color is not None:
        kw.setdefault("fill_color", color)
    return _Dot(*args, **kw)


def load(name):
    with open(os.path.join(HERE, "data", name)) as f:
        return json.load(f)


class Chapter(Scene):
    """Scene with a subtitle-style narration caption at the bottom.

    say() shows a caption and remembers how long it needs to stay readable;
    animations played meanwhile count towards that time, and the next say()
    (or hold()) waits for whatever is left.
    """

    def setup(self):
        self.caption = None
        self._cap_t0 = 0.0
        self._cap_need = 0.0

    def hold(self, extra=0.0):
        left = self._cap_need - (self.time - self._cap_t0)
        if left + extra > 0:
            self.wait(left + extra)
        self._cap_need = 0.0

    def say(self, text, t2c=None, extra=0.0, width=62):
        self.hold()
        lines = "\n".join(textwrap.wrap(text, width))
        cap = T(lines, size=30, t2c=t2c or {})
        cap.set_max_width(13.2)
        cap.to_edge(DOWN, buff=0.3)
        bg = BackgroundRectangle(cap, fill_opacity=0.85, buff=0.15)
        new = VGroup(bg, cap)
        anims = [FadeIn(new, run_time=0.4)]
        if self.caption is not None:
            anims.append(FadeOut(self.caption, run_time=0.3))
        self.play(*anims)
        self.caption = new
        self._cap_t0 = self.time
        self._cap_need = 1.0 + len(text.split()) / READ_WPS + extra

    def clear_caption(self):
        self.hold()
        if self.caption is not None:
            self.play(FadeOut(self.caption, run_time=0.3))
            self.caption = None

    def clear_all(self, keep=()):
        self.hold()
        mobs = [m for m in self.mobjects if m not in keep]
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=0.6)
        self.caption = None

    def title_card(self, number, title, subtitle=""):
        n = T(f"Chapter {number}", size=30, color=GREY_B)
        t = T(title, size=56)
        g = VGroup(n, t)
        if subtitle:
            g.add(T(subtitle, size=30, color=GREY_A))
        g.arrange(DOWN, buff=0.35)
        line = Line(LEFT * 3, RIGHT * 3, color=C_NOTE).next_to(t, DOWN, buff=0.2)
        self.play(FadeIn(n, shift=DOWN * 0.3), Write(t), run_time=1.2)
        self.play(ShowCreation(line), *( [FadeIn(g[2])] if subtitle else []))
        self.wait(1.6)
        self.play(FadeOut(VGroup(g, line)))

    def heading(self, text, color=WHITE):
        h = T(text, size=38, color=color).to_edge(UP, buff=0.35)
        self.play(FadeIn(h, shift=DOWN * 0.2))
        return h


# ---------------------------------------------------------------- icons

def drone(scale=1.0, color=GREY_A):
    body = RoundedRectangle(width=0.5, height=0.5, corner_radius=0.08)
    body.set_fill(GREY_D, 1).set_stroke(color, 2)
    parts = VGroup()
    for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        p = np.array([dx * 0.55, dy * 0.55, 0])
        arm = Line(ORIGIN, p, stroke_width=4, color=color)
        rotor = Circle(radius=0.27).move_to(p)
        rotor.set_stroke(color, 2).set_fill(color, 0.15)
        parts.add(arm, rotor)
    cam = Dot(radius=0.07, color=C_NOTE).move_to(body.get_top() + DOWN * 0.1)
    g = VGroup(parts, body, cam)
    g.scale(scale)
    return g


def server(scale=1.0, color=TEAL_C):
    boxes = VGroup(*[
        RoundedRectangle(width=1.3, height=0.42, corner_radius=0.06)
        .set_fill(GREY_E, 1).set_stroke(color, 2)
        for _ in range(3)
    ]).arrange(DOWN, buff=0.06)
    lights = VGroup(*[Dot(radius=0.05, color=GREEN_B).move_to(b.get_right() + LEFT * 0.2) for b in boxes])
    slots = VGroup(*[Line(LEFT * 0.35, RIGHT * 0.2, color=GREY_B, stroke_width=2).move_to(b.get_center() + LEFT * 0.15) for b in boxes])
    return VGroup(boxes, lights, slots).scale(scale)


def wifi(scale=1.0, color=WHITE, bars=3):
    arcs = VGroup()
    for i in range(3):
        a = Arc(start_angle=PI / 4, angle=PI / 2, radius=0.25 + 0.22 * i)
        a.set_stroke(color if i < bars else GREY_D, 5)
        arcs.add(a)
    dot = Dot(radius=0.07, color=color)
    arcs.move_to(dot.get_center() + UP * 0.35)
    for a in arcs:
        a.shift(DOWN * (a.get_bottom()[1] - dot.get_center()[1]) * 0)
    g = VGroup(dot, arcs)
    # Arcs share the dot as their centre.
    for i, a in enumerate(arcs):
        a.move_arc_center_to(dot.get_center())
    return g.scale(scale)


def chip(label="tiny\nchip", scale=1.0, color=BLUE_B):
    sq = Square(0.9).set_fill(GREY_E, 1).set_stroke(color, 2)
    pins = VGroup()
    for k in range(4):
        for side in [UP, DOWN, LEFT, RIGHT]:
            off = (k - 1.5) * 0.2
            perp = np.array([side[1], side[0], 0])
            pin = Line(ORIGIN, side * 0.15, stroke_width=3, color=GREY_B)
            pin.move_to(side * 0.52 + perp * off)
            pins.add(pin)
    t = T(label, size=18, color=color).move_to(sq)
    return VGroup(pins, sq, t).scale(scale)


def photo(scale=1.0):
    fr = Rectangle(width=0.9, height=0.7).set_fill(GREY_D, 1).set_stroke(WHITE, 2)
    sun = Dot(radius=0.08, color=C_NOTE).move_to(fr.get_corner(UR) + DL * 0.18)
    m = Polygon([-0.4, -0.3, 0], [-0.1, 0.05, 0], [0.1, -0.12, 0], [0.25, 0.0, 0], [0.4, -0.3, 0])
    m.set_fill(GREY_B, 1).set_stroke(width=0)
    return VGroup(fr, m, sun).scale(scale)


def boxed(mob, color=GREY_B, buff=0.25):
    r = SurroundingRectangle(mob, buff=buff, color=color)
    r.round_corners(0.12) if hasattr(r, "round_corners") else None
    return VGroup(r, mob)


def card(title, body, color=WHITE, width=4.0, title_size=30, body_size=24):
    t = T(title, size=title_size, color=color)
    b = T("\n".join(textwrap.wrap(body, 30)), size=body_size, color=GREY_A)
    g = VGroup(t, b).arrange(DOWN, buff=0.2)
    g.set_max_width(width - 0.4)
    r = RoundedRectangle(width=width, height=g.get_height() + 0.6, corner_radius=0.15)
    r.set_stroke(color, 2).set_fill(BLACK, 0.6)
    g.move_to(r)
    return VGroup(r, g)


# ---------------------------------------------------------------- charts

def bar_chart(items, vmin, vmax, height=3.6, width=11.0, bar_w=0.75, fmt="{:.3f}",
              label_size=20, value_size=22, note=None):
    """Vertical bars. items: (label, value, colour). Baseline sits at y=0 of the group."""
    n = len(items)
    gap = width / n
    base = Line(LEFT * width / 2, RIGHT * width / 2, color=GREY_B)
    bars, labels, values = VGroup(), VGroup(), VGroup()
    for i, (lab, v, col) in enumerate(items):
        x = -width / 2 + gap * (i + 0.5)
        h = max(0.04, (min(v, vmax) - vmin) / (vmax - vmin) * height)
        r = Rectangle(width=bar_w, height=h).set_fill(col, 1).set_stroke(width=0)
        r.move_to([x, h / 2, 0])
        lt = T(lab, size=label_size, color=GREY_A)
        lt.set_max_width(gap * 0.95)
        lt.next_to([x, 0, 0], DOWN, buff=0.15)
        vt = T(fmt.format(v) if isinstance(v, float) else str(v), size=value_size)
        vt.next_to(r, UP, buff=0.08)
        bars.add(r)
        labels.add(lt)
        values.add(vt)
    g = VGroup(base, bars, labels, values)
    note_text = note if note is not None else f"score per tick (bars start at {vmin:.2f})"
    nt = T(note_text, size=18, color=GREY_B).next_to(base, UP, buff=height + 0.6).to_edge(LEFT, buff=0.6)
    g.add(nt)
    g.bars, g.labels, g.values, g.note = bars, labels, values, nt
    return g


def grow_chart(scene, chart, lag=0.15, run_time=2.0):
    scene.play(ShowCreation(chart[0]), FadeIn(chart.labels), FadeIn(chart.note))
    scene.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in chart.bars], lag_ratio=lag), run_time=run_time)
    scene.play(LaggedStart(*[FadeIn(v, shift=UP * 0.1) for v in chart.values], lag_ratio=lag * 0.5))


def margin_chart(items, scale_max, width=9.0, row_h=0.62, label_w=4.2, label_size=21):
    """Horizontal bars of 'PPO minus best rule'. items: (label, lo, hi, colour, text).
    The bar goes to the mid value; a thin line spans lo..hi (spread over seeds)."""
    rows = VGroup()
    unit = (width / 2) / scale_max
    for i, (lab, lo, hi, col, txt) in enumerate(items):
        y = -i * row_h
        mid = (lo + hi) / 2
        bar = Rectangle(width=max(0.03, abs(mid) * unit), height=row_h * 0.6)
        bar.set_fill(col, 0.9).set_stroke(width=0)
        bar.move_to([mid * unit / 2, y, 0])
        rng = Line([lo * unit, y, 0], [hi * unit, y, 0], stroke_width=3, color=WHITE)
        lt = T(lab, size=label_size, color=GREY_A)
        lt.set_max_width(label_w)
        lt.move_to([-width / 2 - 0.25 - lt.get_width() / 2, y, 0])
        vt = T(txt, size=label_size, color=col)
        if mid >= 0:
            vt.next_to(VGroup(bar, rng), RIGHT, buff=0.15)
        else:  # keep it clear of the row label on the left
            vt.next_to([0, y, 0], RIGHT, buff=0.15)
        rows.add(VGroup(lt, bar, rng, vt))
    top = row_h * 0.6
    bottom = -(len(items) - 1) * row_h - row_h * 0.6
    zero = DashedLine([0, top, 0], [0, bottom, 0], color=WHITE)
    zl = T("0 = ties the best rule", size=18, color=GREY_B).next_to(zero, UP, buff=0.1)
    left = T("← PPO worse", size=18, color=C_BAD)
    left.move_to([-0.6 - left.get_width() / 2 - zl.get_width() / 2, top + 0.25, 0])
    right = T("PPO better →", size=18, color=C_GOOD)
    right.move_to([0.6 + right.get_width() / 2 + zl.get_width() / 2, top + 0.25, 0])
    g = VGroup(zero, zl, left, right, rows)
    g.rows = rows
    return g


def show_margin_chart(scene, chart, run_time=2.5):
    scene.play(ShowCreation(chart[0]), FadeIn(chart[1]), FadeIn(chart[2]), FadeIn(chart[3]))
    for row in chart.rows:
        row[1].stretch(0.001, 0, about_point=np.array([0, row[1].get_center()[1], 0]))
    anims = []
    for row in chart.rows:
        bar = row[1]
        anims.append(Succession(
            FadeIn(row[0], run_time=0.3),
            AnimationGroup(bar.animate.stretch(1000, 0, about_point=np.array([0, bar.get_center()[1], 0])),
                           ShowCreation(row[2]), FadeIn(row[3])),
        ))
    scene.play(LaggedStart(*anims, lag_ratio=0.3), run_time=run_time)


def table(rows, col_w, size=22, header_color=C_NOTE, row_h=0.5, colors=None):
    """rows: list of lists of str; first row is the header."""
    g = VGroup()
    for i, row in enumerate(rows):
        x = 0
        line = VGroup()
        for j, cell in enumerate(row):
            col = header_color if i == 0 else (colors[i][j] if colors and colors[i] and colors[i][j] else WHITE)
            t = T(cell, size=size, color=col)
            t.set_max_width(col_w[j] - 0.15)
            t.move_to([x + col_w[j] / 2, -i * row_h, 0])
            if j == 0:
                t.move_to([x + 0.1 + t.get_width() / 2, -i * row_h, 0])
            line.add(t)
            x += col_w[j]
        g.add(line)
    total = sum(col_w)
    rule = Line([0, -row_h / 2, 0], [total, -row_h / 2, 0], color=GREY_B, stroke_width=2)
    g.add(rule)
    g.move_to(ORIGIN)
    return g


def latency_bar(segments, ms_scale=0.055, h=0.45):
    """segments: list of (ms, colour, label). Returns a horizontal stacked bar starting at x=0."""
    g = VGroup()
    x = 0
    for ms, col, lab in segments:
        w = ms * ms_scale
        r = Rectangle(width=w, height=h).set_fill(col, 1).set_stroke(BLACK, 1)
        r.move_to([x + w / 2, 0, 0])
        g.add(r)
        if lab:
            t = T(lab, size=16, color=BLACK if col in (C_NOTE, GREY_B, TEAL_B) else WHITE)
            if t.get_width() < w - 0.05:
                t.move_to(r)
                g.add(t)
        x += w
    return g
