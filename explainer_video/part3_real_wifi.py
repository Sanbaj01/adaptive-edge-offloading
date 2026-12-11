import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

SPOTS = load("spots.json")
TRACE = load("flight_trace.json")
NICE = {
    "desk": "desk (laptop)", "closet_corner": "closet", "center_bed": "bed", "window_corner": "window",
    "door_corner": "bedroom door", "outside_door": "hall", "outside_island": "kitchen island",
    "outside_main_door": "main door", "outside_pantry_corner": "pantry", "outside_door_stive": "stove",
    "outside_tv_table": "TV table", "outside_sofa": "sofa", "Outside_patio": "patio",
}
ROUTE = ["desk", "center_bed", "window_corner", "door_corner", "closet_corner", "outside_door", "outside_island",
         "outside_door_stive", "outside_pantry_corner", "outside_sofa", "Outside_patio", "outside_tv_table",
         "outside_main_door", "desk"]


def xfer_color(ms):
    a = np.clip((ms - 12) / (50 - 12), 0, 1)
    return interpolate_color(C_GOOD, C_BAD, a)


def floor_map(center, scale=0.52, labels=True):
    """Spots in metres (x east, y south) → screen."""
    def m2s(x, y):
        return center + np.array([(x - 2.5) * scale, -(y - 4.3) * scale + 0.35, 0])
    dots, labs = VGroup(), VGroup()
    for k, v in SPOTS.items():
        d = Dot(m2s(*v["xy"]), radius=0.13, color=xfer_color(v["xfer"]))
        dots.add(d)
        if labels:
            side = {"door_corner": DOWN, "outside_door": UP}.get(k, RIGHT if v["xy"][0] < 6 else LEFT)
            t = T(NICE[k], size=15, color=GREY_A).next_to(d, side, buff=0.08)
            labs.add(t)
    g = VGroup(dots, labs)
    g.m2s = m2s
    return g


def esp32_icon(scale=1.0):
    board = RoundedRectangle(width=1.0, height=1.6, corner_radius=0.06).set_fill("#1a3d6b", 1).set_stroke(GREY_B, 2)
    can = Rectangle(width=0.7, height=0.55).set_fill(GREY_C, 1).set_stroke(width=0).move_to(board.get_top() + DOWN * 0.55)
    ant = VMobject().set_points_as_corners([
        board.get_top() + DOWN * 0.12 + LEFT * 0.3, board.get_top() + DOWN * 0.12 + RIGHT * 0.3,
        board.get_top() + DOWN * 0.2 + RIGHT * 0.3, board.get_top() + DOWN * 0.2 + LEFT * 0.2]).set_stroke(C_NOTE, 3)
    usb = Rectangle(width=0.35, height=0.15).set_fill(GREY_B, 1).set_stroke(width=0).move_to(board.get_bottom() + UP * 0.08)
    t = T("ESP32", size=16).move_to(board.get_center() + DOWN * 0.35)
    return VGroup(board, can, ant, usb, t).scale(scale)


def laptop_icon(scale=1.0):
    scr = RoundedRectangle(width=1.6, height=1.0, corner_radius=0.05).set_fill(GREY_E, 1).set_stroke(GREY_B, 2)
    base = Polygon([-1.0, 0, 0], [1.0, 0, 0], [0.85, 0.15, 0], [-0.85, 0.15, 0]).set_fill(GREY_C, 1).set_stroke(width=0)
    base.next_to(scr, DOWN, buff=0.0)
    return VGroup(scr, base).scale(scale)


class C08_ESP32(Chapter):
    def construct(self):
        self.title_card(8, "Measuring real WiFi", "with a $5 chip, in a real apartment")

        h = self.heading("The recorder")
        e = esp32_icon(1.3).shift(LEFT * 4 + UP * 0.5)
        lt = laptop_icon(1.3).shift(RIGHT * 4 + UP * 0.5)
        el = T("ESP32 WiFi board\n(stands in for the drone)", size=22, color=GREY_A).next_to(e, DOWN, buff=0.3)
        ll = T("laptop: WiFi hotspot\n+ plays the edge server", size=22, color=GREY_A).next_to(lt, DOWN, buff=0.3)
        self.play(FadeIn(e), FadeIn(el))
        self.say("Real hardware was not available for flying, so we measured real WiFi with an ESP32: a cheap, "
                 "matchbox-sized board with a WiFi chip, similar in spirit to the drone's radio.")
        self.play(FadeIn(lt), FadeIn(ll))
        self.say("The laptop created its own WiFi hotspot (on the quietest channel) and played the role of the edge server.")
        msgs = VGroup(
            T("10 times per second:", size=24, color=C_NOTE),
            T("1. send a ping", size=22),
            T("2. send 12 KB (the size of one camera photo)\n    and time it", size=22),
            T("3. read the signal strength (RSSI)", size=22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to(UP * 0.4)
        self.play(FadeIn(msgs))
        for _ in range(2):
            p = photo(0.35).move_to(e.get_right() + RIGHT * 0.3 + DOWN * 1.4)
            self.play(p.animate.move_to(lt.get_left() + LEFT * 0.3 + DOWN * 1.4), run_time=0.8)
            self.play(FadeOut(p), run_time=0.2)
        self.say("Ten times per second, the board sent a ping, sent a photo-sized 12 KB chunk of data and timed it, "
                 "and logged the signal strength. The firmware and the recording server were written for this project.")
        self.clear_all()

        h = self.heading("Step 1: a map of 13 spots")
        fm = floor_map(LEFT * 2.6 + DOWN * 0.3)
        self.play(LaggedStartMap(GrowFromCenter, fm[0], lag_ratio=0.1), run_time=2)
        self.play(FadeIn(fm[1]))
        self.say("First, we stood at 13 spots around the apartment, from the desk to the patio outside, "
                 "and recorded for a while at each one.")
        leg = VGroup(
            T("median time to send one photo", size=22, color=C_NOTE),
            VGroup(Dot(color=C_GOOD), T("12 ms (desk)", size=20)).arrange(RIGHT),
            VGroup(Dot(color=xfer_color(30)), T("≈ 30 ms (stove)", size=20)).arrange(RIGHT),
            VGroup(Dot(color=C_BAD), T("≈ 53 ms (patio)", size=20)).arrange(RIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).shift(RIGHT * 4 + UP * 0.8)
        self.play(FadeIn(leg))
        self.say("The colour shows how long sending one photo usually took: green is fast (12 ms at the desk), "
                 "red is slow (over 50 ms on the patio, 11 metres and several walls away).")
        ping_note = T("ping: ≈ 3 ms at EVERY spot", size=26, color=C_NOTE).shift(RIGHT * 4 + DOWN * 1.2)
        self.play(Write(ping_note))
        self.say("And the ping? About 3 milliseconds at every single spot. This is the hidden slow-down from our simulator, "
                 "now seen in real life: the ping looks fine while big data crawls.", t2c={"3 milliseconds": C_NOTE})
        self.clear_all()

        h = self.heading("Step 2: a 'flight' — walking the route 3 times")
        fm = floor_map(LEFT * 2.6 + DOWN * 0.3, labels=False)
        self.play(FadeIn(fm[0]))
        path = VMobject().set_points_as_corners([fm.m2s(*SPOTS[k]["xy"]) for k in ROUTE]).set_stroke(C_NOTE, 3)
        walker = esp32_icon(0.18).move_to(path.get_start())
        self.play(ShowCreation(path), run_time=3)
        self.play(FadeIn(walker))
        self.play(MoveAlongPath(walker, path), run_time=6, rate_func=linear)
        txt = VGroup(
            T("3 loops, about 15 minutes", size=24),
            T("board held at chest height", size=24),
            T("8,993 measurements, none lost", size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).shift(RIGHT * 4 + UP * 0.6)
        self.play(FadeIn(txt))
        self.say("Then, to imitate a drone patrol, we walked the whole route three times while recording. "
                 "This walk is our 'recorded flight', the final exam for every method.")
        self.say("Note: it is a person walking, not a drone flying. That is one of our caveats.")
        self.clear_all()

        # trace plot
        h = self.heading("The real recording")
        ax = Axes(x_range=(0, 900, 100), y_range=(0, 200, 50), width=11.5, height=3.8,
                  axis_config={"include_tip": False, "stroke_color": GREY_B}).shift(UP * 0.1)
        ylabs = VGroup(*[T(f"{v}", size=18, color=GREY_B).next_to(ax.c2p(0, v), LEFT, buff=0.15) for v in range(0, 201, 50)])
        xlabs = VGroup(*[T(f"{v}", size=18, color=GREY_B).next_to(ax.c2p(v, 0), DOWN, buff=0.15) for v in range(0, 700, 300)])
        yt = T("ms", size=20, color=GREY_B).next_to(ax.c2p(0, 200), UP, buff=0.1)
        xt = T("seconds into the walk", size=20, color=GREY_B).next_to(ax.c2p(900, 0), DOWN, buff=0.15).align_to(ax, RIGHT)
        self.play(ShowCreation(ax), FadeIn(ylabs), FadeIn(xlabs), FadeIn(yt), FadeIn(xt))
        t = np.array(TRACE["t"])
        xf = np.clip(np.array(TRACE["xfer"]), 0, 200)
        pg = np.array(TRACE["ping"])
        xline = VMobject().set_points_as_corners([ax.c2p(a, b) for a, b in zip(t, xf)]).set_stroke(C_OFFLOAD, 1.5)
        pline = VMobject().set_points_as_corners([ax.c2p(a, b) for a, b in zip(t, pg)]).set_stroke(BLUE_B, 3)
        pl = T("ping", size=22, color=BLUE_B).next_to(ax.c2p(900, 5), UP + LEFT, buff=0.1)
        xl = T("time to send one photo (slowest each second)", size=22, color=C_OFFLOAD).to_corner(UR, buff=0.5).shift(DOWN * 0.6)
        self.play(ShowCreation(pline), FadeIn(pl), run_time=3)
        self.say("Here is the real data. The blue line is the ping: flat, around 3 ms, for the whole walk.")
        self.play(ShowCreation(xline), FadeIn(xl), run_time=6)
        dl = DashedLine(ax.c2p(0, 100), ax.c2p(900, 100), color=C_BAD)
        dlt = T("100 ms deadline", size=18, color=C_BAD).next_to(ax.c2p(0, 100), UP + RIGHT, buff=0.05)
        self.play(ShowCreation(dl), FadeIn(dlt))
        self.say("The orange line is the time to send a photo. Usually it is fast, but it spikes past the deadline again "
                 "and again, at the same places on every loop: between the sofa and the patio.")
        worst = T("worst: 1.4 seconds", size=22, color=C_BAD).move_to(ax.c2p(450, 185))
        self.play(FadeIn(worst))
        self.say("92% of the really slow transfers happened in that sofa-to-patio stretch. The worst one took 1.4 seconds. "
                 "And the map from step 1 predicted the walk well: the three loops looked alike.")
        self.clear_all()

        h = self.heading("Which clue best predicts a slow photo?")
        self.say("Which clue tells you best that the next photo will be slow? We measured the correlation: "
                 "0 means 'no relation at all', 1 means 'predicts perfectly'.")
        chart = bar_chart([
            ("ping", 0.14, BLUE_B),
            ("signal strength\n(RSSI)", 0.36, C_GOOD),
            ("map\n(where am I?)", 0.40, TEAL_B),
            ("average of last\n10 photos", 0.47, C_OFFLOAD),
        ], vmin=0.0, vmax=0.5, height=3.4, width=9, fmt="{:.2f}", note="correlation with photo send time").shift(DOWN * 1.4)
        grow_chart(self, chart)
        self.say("The ping is almost useless (0.14). Signal strength, location, and recent history are all much better clues. "
                 "No single clue is perfect: WiFi is noisy.")
        self.clear_all()


class C09_Replay(Chapter):
    def construct(self):
        self.title_card(9, "Replaying real WiFi", "and inventing new apartments")
        h = self.heading("Practice on the map, exam on the walk")
        a = card("Map recordings", "13 spots, standing still", TEAL_B, 4.0)
        b = card("Recorded walk", "3 loops, never used for training", C_NOTE, 4.0)
        a.shift(LEFT * 3.5 + UP * 1.6)
        b.shift(RIGHT * 3.5 + UP * 1.6)
        aa = T("→ train PPO, tune the rules", size=24, color=TEAL_B).next_to(a, DOWN, buff=0.3)
        bb = T("→ final test for everyone", size=24, color=C_NOTE).next_to(b, DOWN, buff=0.3)
        self.play(FadeIn(a), FadeIn(aa))
        self.play(FadeIn(b), FadeIn(bb))
        self.say("We fed the real recordings into the simulator. A photo now takes exactly as long as it did in real life: "
                 "8 ms to prepare, the measured send time, plus 12 ms for the big model.")
        self.say("Everything learns from the 13-spot map only. The recorded walk is kept aside as a fair final exam.")
        new = card("Two new contestants", "RSSI rule: offload if the signal is stronger than a tuned level.  "
                   "Map rule: never offload at spots where offloading usually loses.", C_RULE, 9).shift(DOWN * 1.0)
        self.play(FadeIn(new))
        self.say("Two new rules join: the RSSI rule, which offloads when the signal is strong enough, and the map rule, "
                 "which knows which spots are bad. PPO also gets signal strength as an input.")
        self.say("The oracle here is a 'hindsight' oracle: it knows how long this exact photo will take. "
                 "That is a very generous upper bound.")
        self.clear_all()

        h = self.heading("Deadline 100 ms: almost nothing to gain")
        chart = bar_chart([
            ("Always\noffload", 0.911, C_OFFLOAD),
            ("Best rule\n(map)", 0.925, C_RULE),
            ("PPO", 0.921, C_PPO),
            ("Oracle", 0.945, C_ORACLE),
        ], vmin=0.85, vmax=0.95, height=3.4, width=8).shift(DOWN * 1.5)
        chart.values[2].become(T("0.918–0.925", size=22).next_to(chart.bars[2], UP, buff=0.08))
        grow_chart(self, chart)
        self.say("With a 100 ms deadline, the real WiFi is good enough almost everywhere. Even always offloading scores 0.911. "
                 "PPO ties the best rule. There is little room for anyone to shine.")
        self.say("So we made the deadline stricter, 60 ms, as a faster drone would need. Now the bad spots really matter.")
        self.clear_all()

        h = self.heading("Deadline 60 ms on the real walk")
        chart = bar_chart([
            ("Always\noffload", 0.736, C_OFFLOAD),
            ("Always\nonboard", 0.749, C_ONBOARD),
            ("Probe\nrule", 0.850, C_RULE),
            ("Map\nrule", 0.851, C_RULE),
            ("RSSI rule\n(> −77 dBm)", 0.868, C_RULE),
            ("PPO +\nposition", 0.847, C_PPO),
            ("PPO +\nRSSI", 0.865, C_PPO),
            ("Oracle", 0.927, C_ORACLE),
        ], vmin=0.70, vmax=0.94, height=3.6, width=12.5, label_size=18).shift(DOWN * 1.6)
        chart.values[5].become(T("0.838–0.855", size=18).next_to(chart.bars[5], UP, buff=0.08))
        chart.values[6].become(T("0.853–0.872", size=18).next_to(chart.bars[6], UP, buff=0.08))
        grow_chart(self, chart)
        self.play(FlashAround(chart.values[4]))
        self.say("At 60 ms the winner among rules is the simplest one with the right clue: offload whenever the signal is "
                 "stronger than −77 dBm. It scores 0.868.", t2c={"−77 dBm": C_NOTE})
        self.say("PPO with signal strength scored 0.872, 0.870 and 0.853 on its three runs: two slightly better, one clearly worse. "
                 "That is a tie, not a win.")
        self.say("Lesson: signal strength is a better clue than ping or position. And once a rule uses the right clue "
                 "and is tuned to this place, PPO has little left to add.")
        self.clear_all()

        # Generated worlds
        h = self.heading("Idea: invent many new apartments")
        self.say("A worry: maybe PPO just memorised 'patio = bad'. So we built a generator of random apartments, using "
                 "statistics fitted to our recordings.")
        rng = np.random.default_rng(3)
        worlds = VGroup()
        kinds = [("slow", C_OFFLOAD), ("hidden", C_BAD), ("bursty", PINK), ("dead", GREY_D), ("good", C_GOOD)]
        for i in range(4):
            fr = Square(2.3).set_stroke(GREY_B, 2).set_fill(GREY_E, 0.6)
            g = VGroup(fr)
            base = Triangle().scale(0.12).set_fill(TEAL_C, 1).set_stroke(width=0).move_to(fr.get_center() + rng.uniform(-0.8, 0.8, 3) * [1, 1, 0])
            for _ in range(rng.integers(2, 4)):
                w = Rectangle(width=rng.uniform(0.05, 0.9), height=0.06).set_fill(GREY_A, 1).set_stroke(width=0)
                if rng.random() < 0.5:
                    w.rotate(PI / 2)
                w.move_to(fr.get_center() + rng.uniform(-0.8, 0.8, 3) * [1, 1, 0])
                g.add(w)
            for _ in range(rng.integers(1, 4)):
                k, c = kinds[rng.integers(0, 5)]
                g.add(Circle(radius=rng.uniform(0.2, 0.45)).set_stroke(c, 2).set_fill(c, 0.3)
                      .move_to(fr.get_center() + rng.uniform(-0.7, 0.7, 3) * [1, 1, 0]))
            g.add(base)
            worlds.add(g)
        worlds.arrange(RIGHT, buff=0.4).shift(UP * 0.7)
        self.play(LaggedStartMap(FadeIn, worlds, lag_ratio=0.3), run_time=2)
        leg = VGroup(*[VGroup(Dot(color=c), T(k, size=20)).arrange(RIGHT, buff=0.1) for k, c in kinds]).arrange(RIGHT, buff=0.5)
        leg.next_to(worlds, DOWN, buff=0.4)
        self.play(FadeIn(leg))
        self.say("Each made-up apartment has random walls and random trouble areas: slow, hidden (bad send time, normal signal), "
                 "bursty, dead, or extra good. Sometimes the whole network slows down for a while.")
        self.say("PPO trained on thousands of these, so it can't memorise any one layout. It has to learn general habits.")
        self.clear_all()

        h = self.heading("Result: wins in made-up worlds, not in the real one")
        chart = margin_chart([
            ("New made-up apartments", 0.012, 0.013, C_GOOD, "+0.012 to +0.013"),
            ("Real walk", -0.013, -0.006, C_BAD, "−0.006 to −0.013"),
        ], scale_max=0.02, width=7, row_h=1.0, label_size=24).shift(UP * 0.6 + RIGHT * 1.2)
        show_margin_chart(self, chart)
        self.say("On new made-up apartments, PPO beat the best rule on all three runs, by about +0.013. "
                 "Learning helps when there are hidden, varied trouble spots.")
        self.say("But on the real walk it lost to the rules. It had become too cautious: it offloaded only about 50% of the time, "
                 "while the hindsight oracle offloads 89%.")
        cal = T("RSSI cut-off learned in made-up worlds: −62 dBm.   In the real apartment: −77 dBm.", size=24, color=C_NOTE).shift(DOWN * 1.6)
        self.play(FadeIn(cal))
        self.say("Even the right signal level differs between places. Our real apartment turned out to be a fairly easy one; "
                 "habits learned in harder worlds were too careful for it.")
        self.clear_all()


class C10_IsaacApartment(Chapter):
    def construct(self):
        self.title_card(10, "The real apartment inside Isaac Lab")
        h = self.heading("Rebuilding the apartment in the simulator")
        fm = floor_map(LEFT * 3 + DOWN * 0.3)
        self.play(FadeIn(fm))
        expl = VGroup(
            T("• walls from the real floor plan", size=24),
            T("• drone patrols the walk's route", size=24),
            T("• at each moment, WiFi is replayed\n   from the nearest recorded spot", size=24),
            T("• 512 drones learn in parallel", size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).shift(RIGHT * 3.6 + UP * 0.4)
        self.play(LaggedStartMap(FadeIn, expl, lag_ratio=0.3), run_time=2)
        self.say("Back to Isaac Lab, now with the real apartment. The simulated drone patrols the route we walked, and at each "
                 "moment its WiFi is replayed from the recording of the nearest spot.")
        self.say("A sanity check passed: the simple baselines and the oracle scored almost the same in this simulator "
                 "as on the real walk.")
        self.clear_all()

        h = self.heading("Inside the simulator (60 ms deadline)")
        chart = bar_chart([
            ("Always\nonboard", 0.750, C_ONBOARD),
            ("Probe\nrule", 0.839, C_RULE),
            ("Map\nrule", 0.859, C_RULE),
            ("RSSI\nrule", 0.861, C_RULE),
            ("PPO\nping only", 0.844, C_PPO),
            ("PPO +\nposition", 0.857, C_PPO),
            ("PPO +\nRSSI", 0.861, C_PPO),
            ("PPO +\nRSSI + pos.", 0.866, C_PPO),
            ("Oracle", 0.931, C_ORACLE),
        ], vmin=0.70, vmax=0.94, height=3.6, width=12.8, label_size=17, value_size=19).shift(DOWN * 1.6)
        chart.values[4].become(T("0.841–0.847", size=16).next_to(chart.bars[4], UP, buff=0.08))
        chart.values[5].become(T("0.855–0.859", size=16).next_to(chart.bars[5], UP, buff=0.08))
        chart.values[7].become(T("0.866–0.867", size=16).next_to(chart.bars[7], UP, buff=0.08))
        grow_chart(self, chart)
        self.play(FlashAround(chart.values[7]))
        self.say("In the simulated apartment, PPO with both signal strength and position beat the best rule on all 3 runs: "
                 "0.866 versus 0.861. A small but consistent gain of about +0.005.")
        self.say("But training and testing happened in the same simulated apartment. The real question is the recorded walk.")
        self.clear_all()

        h = self.heading("The exam: the real recorded walk")
        chart = margin_chart([
            ("PPO, ping only", -0.048, -0.045, C_BAD, "−0.045 to −0.048"),
            ("PPO + position", -0.037, -0.026, C_BAD, "−0.026 to −0.037"),
            ("PPO + RSSI + position", -0.003, -0.001, C_BAD, "−0.001 to −0.003"),
            ("PPO + RSSI", 0.004, 0.005, C_GOOD, "+0.004 to +0.005"),
        ], scale_max=0.05, width=7.5, row_h=0.8, label_size=22).shift(UP * 0.5 + RIGHT * 1.5)
        sub = T("PPO minus the RSSI rule (0.867) on the real walk, 3 training runs each", size=20, color=GREY_B).next_to(chart, DOWN, buff=0.35)
        show_margin_chart(self, chart)
        self.play(FadeIn(sub))
        self.say("On the real walk, the simulator's winner (signal plus position) lost its edge. Position-based policies "
                 "did worse: what they memorised about positions didn't carry over to the real walk.")
        self.say("Why? In the simulator WiFi jumps suddenly between recorded spots; in reality it changes gradually, "
                 "and the walk's positions were only estimates.")
        self.play(FlashAround(chart.rows[3]))
        self.say("Only PPO with signal strength beat the RSSI rule on the real walk: 0.871 versus 0.867, on all 3 runs. "
                 "Small, but the first consistent win for a learner on real data.", t2c={"0.871": C_PPO})
        self.clear_all()

        h = self.heading("More things we tried (single drone)")
        rows = VGroup(
            VGroup(T("Train on made-up worlds inside Isaac", size=26),
                   T("+0.02 over rules that don't know the map, but a rule that knows each map still wins;\n"
                     "on the real walk: too cautious again (−0.02)", size=21, color=GREY_A)),
            VGroup(T("Pre-train on made-up worlds, then short practice in the apartment", size=26),
                   T("a small help, but not better than plain apartment training", size=21, color=GREY_A)),
            VGroup(T("Made-up worlds that look more like the real one", size=26),
                   T("did not fix the over-caution (−0.02 to −0.04 on the walk)", size=21, color=GREY_A)),
            VGroup(T("Back to the 100 ms deadline", size=26),
                   T("apartment-trained PPO + RSSI still wins, but only by +0.001 to +0.002", size=21, color=GREY_A)),
        )
        for r in rows:
            r.arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.35).next_to(h, DOWN, buff=0.4)
        narr = [
            "We also trained inside Isaac on random made-up worlds. PPO beat every rule that doesn't need a map survey, by about 0.02, "
            "but a rule that knew each world's map still won, and on the real walk PPO was too cautious again.",
            "Pre-training on made-up worlds and then practising briefly in the apartment helped a little, but not more than "
            "just training in the apartment.",
            "Making the made-up worlds more like the real apartment did not cure the over-caution.",
            "And with the easier 100 ms deadline, the apartment-trained PPO still won, but by a hair.",
        ]
        for r, n in zip(rows, narr):
            self.play(FadeIn(r, shift=RIGHT * 0.2), run_time=0.6)
            self.say(n)
        self.clear_all()

        lesson = VGroup(
            T("Lesson 2", size=30, color=C_NOTE),
            T("Calibrate to the place, then learn.", size=44),
            T("A learner trained in the right place, with the right clue (signal strength),\n"
              "can edge past the best rule. A generalist trained elsewhere can't.", size=26, color=GREY_A),
        ).arrange(DOWN, buff=0.5)
        self.play(FadeIn(lesson[0]), Write(lesson[1]))
        self.play(FadeIn(lesson[2]))
        self.say("Lesson 2: calibrate to the place, then learn. And for a single drone, the gains are tiny. "
                 "So where can learning really make a difference?")
        self.clear_all()
