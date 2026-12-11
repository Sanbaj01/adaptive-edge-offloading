import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


def offload_ms(q):
    """Illustrative fit through the model's anchor points (48 ms at q=1, ~97 ms at q=0.6)."""
    return 20 + 28 / max(q, 0.05) ** 2


class C06_Stage1(Chapter):
    def construct(self):
        self.title_card(6, "Stage 1: a simple simulator", "Fake WiFi, real decisions")

        h = self.heading("A pretend WiFi with one hidden dial: link quality q")
        self.say("Before touching any hardware, we built a simple simulator in Python (with a toolkit called Gymnasium). "
                 "It pretends to be the drone, the WiFi and the server.")
        q = ValueTracker(1.0)
        dial_line = Line(LEFT * 3, RIGHT * 3, color=GREY_B).shift(UP * 1.6)
        lab0 = T("0  (no signal)", size=20, color=C_BAD).next_to(dial_line, DOWN, buff=0.15).align_to(dial_line, LEFT)
        lab1 = T("1  (perfect)", size=20, color=C_GOOD).next_to(dial_line, DOWN, buff=0.15).align_to(dial_line, RIGHT)
        knob = always_redraw(lambda: Dot(dial_line.point_from_proportion(q.get_value()), radius=0.14,
                                         color=interpolate_color(C_BAD, C_GOOD, q.get_value())))
        qlab = always_redraw(lambda: T(f"q = {q.get_value():.2f}", size=28).next_to(knob, UP, buff=0.15))
        self.play(ShowCreation(dial_line), FadeIn(lab0), FadeIn(lab1), FadeIn(knob), FadeIn(qlab))
        self.say("Its WiFi has one hidden dial, the link quality q, from 0 (no signal) to 1 (perfect). "
                 "The drone never sees q. It only sees its side effects.")

        scale = 0.05
        origin = np.array([-5.0, -0.6, 0])
        dl = DashedLine(origin + RIGHT * 100 * scale + UP * 0.8, origin + RIGHT * 100 * scale + DOWN * 0.8, color=C_BAD)
        dll = T("deadline", size=20, color=C_BAD).next_to(dl, UP, buff=0.05)

        def bar():
            ms = offload_ms(q.get_value())
            w = min(ms, 200) * scale
            r = Rectangle(width=w, height=0.5).set_fill(C_OFFLOAD if ms <= 100 else C_BAD, 1).set_stroke(width=0)
            r.move_to(origin + RIGHT * w / 2)
            t = T(f"offload takes ≈ {ms:.0f} ms" + ("" if ms <= 100 else "  → late"), size=24,
                  color=WHITE if ms <= 100 else C_BAD).next_to(r, DOWN, buff=0.15).align_to(r, LEFT)
            return VGroup(r, t)

        b = always_redraw(bar)
        ping = always_redraw(lambda: T(
            f"ping ≈ {4 + 60 * (1 - q.get_value()) ** 2:.0f} ms     WiFi speed ≈ {4 * q.get_value() ** 1.5:.1f} Mbit/s     "
            f"lost packets ≈ {35 * (1 - q.get_value()) ** 2:.0f}%", size=22, color=GREY_A).move_to(DOWN * 2.0))
        self.play(FadeIn(b), ShowCreation(dl), FadeIn(dll), FadeIn(ping))
        self.say("As q goes down, three things get worse: the WiFi gets slower, pings take longer, and more pieces of the "
                 "photo get lost and must be re-sent.")
        self.play(q.animate.set_value(0.6), run_time=3)
        self.say("At q = 0.6 an offload already takes almost the whole 100 ms.")
        self.play(q.animate.set_value(0.35), run_time=2.5)
        self.say("Below that it is simply too late. So the drone must guess q from the clues it can see.",
                 t2c={"too late": C_BAD})
        self.play(q.animate.set_value(1.0), run_time=1.5)
        self.clear_all()

        # Link patterns
        h = self.heading("Four kinds of made-up flights")
        axes_list = VGroup()
        pats = [
            ("good", lambda t: 0.9 + 0.03 * np.sin(t * 3)),
            ("degrading (flying away)", lambda t: 1 - 0.95 * t / 10),
            ("intermittent (blocked on/off)", lambda t: 0.9 if int(t / 1.6) % 2 == 0 else 0.15),
            ("random walk", lambda t: 0.55 + 0.25 * np.sin(t * 0.9) + 0.12 * np.sin(t * 2.7 + 1)),
        ]
        for name, f in pats:
            ax = Axes(x_range=(0, 10, 5), y_range=(0, 1, 0.5), width=5.2, height=1.6,
                      axis_config={"include_tip": False, "include_ticks": False, "stroke_color": GREY_B})
            g = ax.get_graph(f, x_range=(0, 10, 0.02), color=C_NOTE)
            if "intermittent" in name:
                g.make_jagged()
            nm = T(name, size=22).next_to(ax, UP, buff=0.1)
            ql = T("q", size=20, color=GREY_B).next_to(ax, LEFT, buff=0.1)
            axes_list.add(VGroup(ax, g, nm, ql))
        axes_list.arrange_in_grid(2, 2, h_buff=0.8, v_buff=0.5).next_to(h, DOWN, buff=0.4)
        self.play(LaggedStart(*[FadeIn(a[0]) for a in axes_list], lag_ratio=0.2),
                  LaggedStart(*[FadeIn(a[2]) for a in axes_list], lag_ratio=0.2),
                  LaggedStart(*[FadeIn(a[3]) for a in axes_list], lag_ratio=0.2))
        self.play(LaggedStart(*[ShowCreation(a[1]) for a in axes_list], lag_ratio=0.3), run_time=3)
        self.say("We invented four kinds of flights. Good WiFi all the time; WiFi that slowly fades as the drone flies away; "
                 "WiFi that flips on and off as walls block it; and WiFi that wanders randomly.")
        self.say("PPO trains on a mix of all four. Then everyone is tested on new flights it has never seen.")
        self.clear_all()

        # Result 1
        h = self.heading("Result 1: on-and-off WiFi (no hidden surprises)")
        chart = bar_chart([
            ("Always\noffload", 0.644, C_OFFLOAD),
            ("Always\nonboard", 0.748, C_ONBOARD),
            ("Ping rule", 0.906, C_RULE),
            ("Probe rule", 0.900, C_RULE),
            ("PPO", 0.905, C_PPO),
            ("Oracle\n(cheater)", 0.905, C_ORACLE),
        ], vmin=0.6, vmax=0.95, height=3.6, width=11).shift(DOWN * 1.6)
        grow_chart(self, chart)
        self.say("Good news first: PPO learned to switch at the right moments. It scores 0.905, the same as the cheating oracle.",
                 t2c={"0.905": C_PPO})
        self.play(FlashAround(chart.values[2]))
        self.say("But the simple ping rule scores just as well: 0.906. When bad WiFi shows up in the ping, "
                 "you do not need machine learning to notice it.", t2c={"0.906": C_RULE})
        self.say("This was true on every pattern: the ping rule was always within about 0.01 of PPO.")
        self.clear_all()

        # Hidden drops
        h = self.heading("Making it harder: hidden slow-downs")
        d = drone(0.8).shift(LEFT * 4.5 + UP * 0.6)
        s = server(0.7).shift(RIGHT * 4.5 + UP * 0.6)
        pipe = Rectangle(width=7.4, height=0.6).set_fill(C_OFFLOAD, 0.6).set_stroke(width=0).move_to(UP * 0.6)
        self.play(FadeIn(d), FadeIn(s), ShowCreation(pipe))
        self.say("Real WiFi has a nastier problem. When other devices are busy (say, a neighbour streaming video), "
                 "the channel gets crowded.")
        thin = Rectangle(width=7.4, height=0.12).set_fill(C_OFFLOAD, 0.8).set_stroke(width=0).move_to(UP * 0.6)
        ping = Dot(color=C_NOTE).move_to(d.get_right())
        self.play(Transform(pipe, thin))
        self.play(ping.animate.move_to(s.get_left()), run_time=0.6)
        self.play(ping.animate.move_to(d.get_right()), run_time=0.6)
        ok = T("ping: still fast!", size=26, color=C_NOTE).shift(DOWN * 0.4)
        bad = T("big photo: 3× slower", size=26, color=C_BAD).shift(DOWN * 1.0)
        self.play(FadeIn(ok), FadeIn(bad))
        self.say("Then a tiny ping still gets through quickly, but a big photo crawls. The ping says 'all fine', "
                 "while offloading would be late. We call these hidden drops.", t2c={"hidden drops": C_BAD})
        self.say("In the simulator, the WiFi speed randomly drops to 30% for about a second at a time, "
                 "about 16% of the time, and the ping does not change.")
        self.clear_all()

        h = self.heading("Result 2: with hidden drops (good-WiFi flights)")
        chart = bar_chart([
            ("Always\noffload", 0.684, C_OFFLOAD),
            ("Always\nonboard", 0.744, C_ONBOARD),
            ("Ping rule", 0.722, C_RULE),
            ("Probe rule", 0.830, C_RULE),
            ("PPO", 0.838, C_PPO),
            ("Oracle", 0.909, C_ORACLE),
        ], vmin=0.6, vmax=0.95, height=3.6, width=11).shift(DOWN * 1.6)
        grow_chart(self, chart)
        self.say("Now the ping rule falls apart: 0.722, worse than never offloading at all, because the ping lies.",
                 t2c={"0.722": C_BAD})
        self.say("The probe rule, which also watches how long the last photo took, still works: 0.830. "
                 "PPO gets 0.838. Very close. PPO had found roughly the same trick.", t2c={"0.830": C_RULE, "0.838": C_PPO})
        self.say("With even stronger drops, PPO gave up and almost always stayed onboard. "
                 "So far: RL works, but a well-designed rule is about as good.")
        self.clear_all()

        # Generalization
        h = self.heading("Result 3: what if the real WiFi differs from training?")
        self.say("A common argument for learning: train PPO on lots of random networks, and it should cope with "
                 "whatever the real network turns out to be. We tested this on 14 different networks.")
        left = card("vs. a rule tuned on the same random mix",
                    "PPO ahead or tied on 13 of 14 networks (e.g. +0.055 on very slow WiFi)", C_GOOD, 5.6, 26, 24)
        right = card("vs. a rule re-tuned to each network",
                     "PPO never clearly wins. It loses by up to 0.042", C_BAD, 5.6, 26, 24)
        VGroup(left, right).arrange(RIGHT, buff=0.6).shift(UP * 1.0)
        self.play(FadeIn(left, shift=UP * 0.2))
        self.say("Against a rule tuned on the same random mix, PPO was ahead or tied on 13 of the 14.")
        self.play(FadeIn(right, shift=UP * 0.2))
        self.say("But a rule simply re-tuned to the actual network (just picking a new cutoff number) beat or tied PPO every time.")
        self.play(VGroup(left, right).animate.scale(0.75).to_edge(UP, buff=1.1))
        chart = margin_chart([
            ("Lower base ping (2 ms)", -0.042, -0.042, C_BAD, "−0.042"),
            ("Very slow WiFi (2 Mbit/s)", -0.042, -0.042, C_BAD, "−0.042"),
            ("Base ping 12 ms", -0.030, -0.030, C_BAD, "−0.030"),
            ("More frequent drops", -0.028, -0.028, C_BAD, "−0.028"),
            ("No drops", 0.004, 0.004, C_GOOD, "+0.004 (tie)"),
            ("Milder drops", 0.005, 0.005, C_GOOD, "+0.005 (tie)"),
        ], scale_max=0.05, width=6.5, row_h=0.42, label_size=19).shift(DOWN * 0.2 + RIGHT * 1.6)
        show_margin_chart(self, chart)
        self.say("Here is PPO minus the re-tuned rule on some of the networks. Left of the dashed line means PPO lost. "
                 "Giving PPO a memory of the last 8 ticks did not fix it.")
        self.clear_all()

        lesson = VGroup(
            T("Lesson 1", size=30, color=C_NOTE),
            T("Calibrating to the real network matters\nmore than which method you use.", size=40),
            T("For one drone and ping-only clues, RL ≈ a good rule.\nRL needs a richer problem to clearly win.", size=28, color=GREY_A),
        ).arrange(DOWN, buff=0.5)
        self.play(FadeIn(lesson[0]), Write(lesson[1]))
        self.play(FadeIn(lesson[2]))
        self.say("Our first lesson: tuning to the real network matters more than the method. "
                 "So we needed a richer, more realistic problem.")
        self.clear_all()


# ------------------------------------------------------------------ Isaac arena

ARENA = 30.0
S = 0.16  # screen units per metre
WALLS = [[10, 11, 4, 13], [18, 19, 17, 27], [22, 26, 6, 10]]
ZONES = [[4, 9, 2.5], [15, 22, 2.5], [9, 15, 2.0]]
BASE = (1, 15)
PATROL = [(4, 15), (4, 3), (14, 2), (28, 3), (28, 28), (15, 28), (15, 15), (4, 15)]


def a2s(x, y, center):
    return center + np.array([(x - ARENA / 2) * S, (y - ARENA / 2) * S, 0])


def arena(center):
    g = VGroup()
    floor = Square(ARENA * S).move_to(center).set_stroke(GREY_B, 2).set_fill(GREY_E, 0.6)
    g.add(floor)
    walls = VGroup()
    for x0, x1, y0, y1 in WALLS:
        r = Rectangle(width=(x1 - x0) * S, height=(y1 - y0) * S).set_fill(GREY_A, 1).set_stroke(width=0)
        r.move_to(a2s((x0 + x1) / 2, (y0 + y1) / 2, center))
        walls.add(r)
    base = VGroup(Triangle().scale(0.18).set_fill(TEAL_C, 1).set_stroke(width=0)).move_to(a2s(*BASE, center))
    zones = VGroup(*[Circle(radius=r * S).move_to(a2s(x, y, center)).set_stroke(C_BAD, 2).set_fill(C_BAD, 0.25)
                     for x, y, r in ZONES])
    path = VMobject().set_points_as_corners([a2s(x, y, center) for x, y in PATROL])
    path.set_stroke(C_NOTE, 2, opacity=0.6)
    g.add(walls, base, zones, path)
    g.floor, g.walls, g.base, g.zones, g.path = floor, walls, base, zones, path
    return g


class C07_Isaac(Chapter):
    def construct(self):
        self.title_card(7, "Stage 2: a 3D physics simulator", "NVIDIA Isaac Lab")
        h = self.heading("A real drone model flying a patrol")
        center = LEFT * 3.2 + UP * 0.1
        ar = arena(center)
        self.play(FadeIn(ar.floor))
        self.say("Next we moved to Isaac Lab, a professional robot simulator from NVIDIA. It simulates a real Crazyflie "
                 "with real physics, and can run hundreds of drones at once on a graphics card.")
        self.play(FadeIn(ar.base), FadeIn(ar.walls))
        bl = T("WiFi base station", size=20, color=TEAL_C).next_to(ar.floor, UP, buff=0.1).align_to(ar.floor, LEFT)
        bl_arrow = Arrow(bl.get_bottom() + RIGHT * 0.2, ar.base.get_top(), buff=0.05, thickness=2)
        bl = VGroup(bl, bl_arrow)
        self.play(FadeIn(bl))
        self.say("The arena is 30 by 30 metres, seen here from above. The triangle is the WiFi base station; "
                 "the grey blocks are 3-metre walls.")
        expl = VGroup(
            T("Link quality depends on:", size=24, color=C_NOTE),
            T("• distance to the base station", size=22),
            T("• how many walls are in between", size=22),
            T("  (each wall cuts it to 55%)", size=20, color=GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).shift(RIGHT * 3.6 + UP * 1.2)
        self.play(FadeIn(expl))
        self.say("Now the WiFi quality is not invented by a pattern: it comes from where the drone is. "
                 "Far away or behind a wall means weaker WiFi.")
        self.play(ShowCreation(ar.path), run_time=2)
        dr = drone(0.18).move_to(ar.path.get_start())
        self.play(FadeIn(dr))
        self.play(MoveAlongPath(dr, ar.path), run_time=7, rate_func=linear)
        self.say("The drone flies a fixed patrol route (the yellow loop) at 1 to 2 metres per second. "
                 "Its flying is scripted; only the onboard-or-offload decision is learned.")
        self.say("We train with 512 drones flying at once, which makes training take minutes instead of days.")
        self.clear_all(keep=[])

        # Round 1
        h = self.heading("Round 1: walls + hidden drops")
        chart = bar_chart([("Probe rule", 0.768, C_RULE), ("PPO\n(3 runs)", 0.765, C_PPO), ("Oracle", 0.809, C_ORACLE)],
                          vmin=0.70, vmax=0.82, width=7, height=3.4).shift(DOWN * 1.5)
        chart.values[1].become(T("0.762–0.768", size=22).next_to(chart.bars[1], UP, buff=0.08))
        grow_chart(self, chart)
        self.say("Round 1: a tie. The probe rule scores 0.768 and PPO 0.762 to 0.768.")
        self.say("Why? Walls slow the ping too, so the ping already reveals them. Knowing the drone's position added nothing.")
        self.clear_all()

        # Zones
        h = self.heading("Adding 'interference zones'")
        center = LEFT * 3.2 + UP * 0.1
        ar = arena(center)
        self.play(FadeIn(VGroup(ar.floor, ar.walls, ar.base, ar.path)))
        self.play(LaggedStartMap(GrowFromCenter, ar.zones, lag_ratio=0.3))
        zt = VGroup(
            T("Inside a red zone:", size=24, color=C_BAD),
            T("photos travel at 30% speed", size=22),
            T("but the ping looks normal", size=22),
            T("(like standing next to a microwave)", size=20, color=GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).shift(RIGHT * 3.6 + UP * 1.0)
        self.play(FadeIn(zt))
        self.say("To give learning a real chance, we added three interference zones (red circles). Inside them, photos travel "
                 "at 30% speed but the ping looks perfectly normal. Pings cannot reveal them.")
        self.say("The only way to know is to remember where they are. A rule can't know that unless someone tells it, "
                 "but a learner could discover it from experience.")
        self.clear_all()

        # rounds 2-4 overview
        h = self.heading("Rounds 2–4: three attempts")
        rows = VGroup(
            VGroup(T("Round 2", size=28, color=C_NOTE), T("zones + hidden drops still on", size=26),
                   T("everyone gives up: always onboard (0.750)", size=24, color=GREY_A)),
            VGroup(T("Round 3", size=28, color=C_NOTE), T("zones only, PPO also told x, y position", size=26),
                   T("PPO 0.750–0.758 vs rule 0.762: can't 'see' the zones", size=24, color=GREY_A)),
            VGroup(T("Round 4", size=28, color=C_NOTE), T("same, but position given as 'waves'", size=26),
                   T("PPO 0.792 vs rule 0.762: first clear win!", size=24, color=C_GOOD)),
        )
        for r in rows:
            r.arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.4).next_to(h, DOWN, buff=0.5)
        self.play(FadeIn(rows[0], shift=RIGHT * 0.2))
        self.say("Round 2, with hidden drops still on: every PPO run, and every rule, ended up always thinking onboard.")
        self.say("At first this looked like a failure. But a separate check confirmed that, on average, offloading really "
                 "did lose points in that setting. Staying onboard was the correct answer, not a bug.")
        self.play(FadeIn(rows[1], shift=RIGHT * 0.2))
        self.say("Round 3: we switched the hidden drops off and also told PPO its x and y position. Still no luck.")
        self.play(FadeIn(rows[2], shift=RIGHT * 0.2))
        self.say("Round 4 used the same setting, but described the position differently, and that changed everything. "
                 "Let's see why.")
        self.clear_all()

        # Why raw x,y fails and Fourier features
        h = self.heading("Why plain x, y wasn't enough")
        line = NumberLine(x_range=(0, 30, 5), width=10, include_numbers=False, color=GREY_B).shift(UP * 2.0)
        nums = VGroup(*[T(str(v), size=18, color=GREY_B).next_to(line.n2p(v), DOWN, buff=0.15) for v in range(0, 31, 5)])
        zone_seg = Line(line.n2p(6.5), line.n2p(11.5), stroke_width=14, color=C_BAD).set_opacity(0.6)
        zl = T("zone", size=20, color=C_BAD).next_to(zone_seg, UP, buff=0.1)
        xl = T("x position (metres)", size=20, color=GREY_B).next_to(line, LEFT, buff=0.2)
        self.play(ShowCreation(line), FadeIn(nums), FadeIn(xl))
        self.play(ShowCreation(zone_seg), FadeIn(zl))
        self.say("A small network sees x as one number that grows smoothly. To mark a small zone, it must carve out "
                 "'between 6.5 and 11.5, but not outside': hard for a small network learning from noisy rewards.")
        self.say("The trick, borrowed from graphics and language models, is called Fourier features: "
                 "describe each position with waves of different sizes.")
        xs = ValueTracker(3)
        waves = VGroup()
        wave_axes = []
        for i, k in enumerate([1, 2, 4, 8]):
            ax = Axes(x_range=(0, 30, 30), y_range=(-1, 1, 1), width=10, height=0.7,
                      axis_config={"include_tip": False, "include_ticks": False, "stroke_opacity": 0})
            ax.move_to(line.get_center() + DOWN * (1.0 + 0.8 * i))
            g = ax.get_graph(lambda x, k=k: np.sin(2 * PI * k * x / 30), x_range=(0, 30, 0.05),
                             color=[BLUE_B, TEAL_B, GREEN_B, C_NOTE][i])
            lab = T(f"{k} wave{'s' if k > 1 else ''}", size=18, color=GREY_B).next_to(ax, LEFT, buff=0.2)
            waves.add(VGroup(g, lab))
            wave_axes.append(ax)
        self.play(LaggedStart(*[ShowCreation(w[0]) for w in waves], lag_ratio=0.3), FadeIn(VGroup(*[w[1] for w in waves])), run_time=3)
        cursor = always_redraw(lambda: DashedLine(line.n2p(xs.get_value()) + UP * 0.3,
                                                  wave_axes[-1].c2p(xs.get_value(), -1.2), color=WHITE))
        dots = always_redraw(lambda: VGroup(*[
            Dot(ax.c2p(xs.get_value(), np.sin(2 * PI * k * xs.get_value() / 30)), radius=0.08, color=WHITE)
            for ax, k in zip(wave_axes, [1, 2, 4, 8])]))
        self.play(FadeIn(cursor), FadeIn(dots))
        self.play(xs.animate.set_value(27), run_time=6, rate_func=there_and_back)
        self.say("Instead of one number, the drone's position becomes the readings of these waves: slow waves say "
                 "roughly where you are, fast waves give the fine detail. Like a ruler with both metre and centimetre marks.")
        self.say("With 16 such readings (sine and cosine waves for x and y), small zones become easy for the network to pick out.")
        self.clear_all()

        h = self.heading("Round 4: the first clear win for learning")
        chart = bar_chart([
            ("Always\nonboard", 0.750, C_ONBOARD),
            ("Probe rule", 0.762, C_RULE),
            ("Zone rule\n(knows the zones)", 0.762, C_RULE),
            ("PPO, plain x,y", 0.754, C_PPO),
            ("PPO, waves", 0.792, C_PPO),
            ("Oracle", 0.796, C_ORACLE),
        ], vmin=0.70, vmax=0.80, height=3.6, width=11).shift(DOWN * 1.6)
        chart.values[3].become(T("0.750–0.758", size=20).next_to(chart.bars[3], UP, buff=0.08))
        grow_chart(self, chart)
        self.play(FlashAround(chart.values[4]))
        self.say("PPO with wave features scored 0.792 on all three training runs. The best rule got 0.762, "
                 "and the cheating oracle 0.796.", t2c={"0.792": C_PPO})
        self.say("That is a gain of +0.030, and it closes about 88% of the gap between the best rule and the oracle. "
                 "Inside the zones, PPO scored 0.750 while the probe rule fell to 0.597.")
        self.clear_all()

        h = self.heading("But be honest: the caveats", color=C_NOTE)
        cav = VGroup(
            T("• The zone rule only knew the zones, not the full WiFi map.\n   A rule given the full map would probably match PPO.", size=24),
            T("• The layout never changed, so PPO simply memorised it.", size=24),
            T("• The zones were invented by us.", size=24),
            T("• With hidden drops switched back on, the win disappears.", size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).next_to(h, DOWN, buff=0.5)
        self.play(LaggedStartMap(FadeIn, cav, lag_ratio=0.4), run_time=2.5)
        self.say("A first win, with caveats: the arena and zones were made up, the layout never changed, and the win vanished "
                 "when the hidden drops came back. PPO's real advantage was learning a map from experience.")
        self.say("We put these caveats to a proper test later, in chapter 13.")
        self.say("The obvious next question: what does real WiFi actually look like? Time to measure it.")
        self.clear_all()
