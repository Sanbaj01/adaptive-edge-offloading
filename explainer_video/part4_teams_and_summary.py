import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


class C11_Teams(Chapter):
    def construct(self):
        self.title_card(11, "Teams of drones", "Three drones, one WiFi, one server")
        h = self.heading("Sharing a road")
        drones = VGroup(*[drone(0.5) for _ in range(3)]).arrange(DOWN, buff=0.6).shift(LEFT * 5 + DOWN * 0.2)
        s = server(0.9).shift(RIGHT * 5 + DOWN * 0.2)
        ap = wifi(0.8).shift(RIGHT * 0.5 + UP * 1.5)
        road = Rectangle(width=6.5, height=0.7).set_fill(BLACK, 1).set_stroke(GREY_B, 1).move_to(RIGHT * 0.5 + DOWN * 0.2)
        self.play(FadeIn(drones), FadeIn(s), FadeIn(road), FadeIn(ap))
        self.say("Now imagine a team of three drones sharing one WiFi access point and one edge server. "
                 "The WiFi is like a single-lane road: everyone's photos must squeeze through it.")
        start = road.get_left() + RIGHT * 0.3
        end = road.get_right() + LEFT * 0.3
        p = photo(0.3).move_to(start)
        self.play(FadeIn(p))
        self.play(p.animate.move_to(end), run_time=1.0, rate_func=linear)
        one = T("one photo: fast", size=24, color=C_GOOD).next_to(road, DOWN, buff=0.4)
        self.play(FadeIn(one), FadeOut(p))
        ps = VGroup(*[photo(0.3) for _ in range(3)]).arrange(RIGHT, buff=0.1).move_to(start + RIGHT * 0.5)
        self.play(FadeIn(ps), FadeOut(one))
        self.play(ps.animate.move_to(end + LEFT * 0.5), run_time=3.0, rate_func=linear)
        three = T("three at once: everyone waits for everyone", size=24, color=C_BAD).next_to(road, DOWN, buff=0.4)
        self.play(FadeIn(three), FadeOut(ps))
        self.say("One photo alone travels fast. Three at once share the road, so all of them arrive later, "
                 "and maybe all of them miss the deadline.")
        self.say("Now each drone's best choice depends on what its teammates do. If my teammates are offloading, "
                 "maybe I should think onboard this time.")
        self.clear_all()

        h = self.heading("New contestants for teams")
        cards = VGroup(
            card("Always offload", "Everyone sends every photo. Collapses: 0.36 at 100 ms, −0.61 at 60 ms!", C_OFFLOAD, 4.0),
            card("Team RSSI rule", "Offload if my signal is strong AND few teammates offloaded last time.", C_RULE, 4.0),
            card("Take turns", "Drones offload in turn (when their signal is strong enough).", C_RULE, 4.0),
            card("PPO + teammates", "PPO also sees what share of its teammates offloaded on the last tick.", C_PPO, 4.0),
        ).arrange_in_grid(2, 2, h_buff=0.5, v_buff=0.4).next_to(h, DOWN, buff=0.4)
        for c, n in zip(cards, [
            "If every drone always offloads, the road jams. The score collapses, below zero at the 60 ms deadline.",
            "We wrote two team rules. One: offload if my signal is strong and not too many teammates offloaded last time.",
            "Two: take turns, like a round-robin.",
            "And PPO gets one extra input: what share of its teammates offloaded on the last tick.",
        ]):
            self.play(FadeIn(c, shift=UP * 0.2), run_time=0.6)
            self.say(n)
        self.say("Each drone in a team replays a different loop of the real walk, starting at a random point. "
                 "So the test still uses real WiFi data.")
        self.clear_all()

        h = self.heading("Result on the real walk (teams of 3)")
        chart = margin_chart([
            ("100 ms · PPO, no teammate input", -0.003, -0.002, C_BAD, "−0.002 to −0.003"),
            ("100 ms · PPO + teammates", 0.004, 0.008, C_GOOD, "+0.004 to +0.008"),
            ("60 ms · PPO, no teammate input", -0.013, -0.010, C_BAD, "−0.010 to −0.013"),
            ("60 ms · PPO + teammates", 0.006, 0.007, C_GOOD, "+0.006 to +0.007"),
        ], scale_max=0.015, width=7.0, row_h=0.85, label_size=21).shift(UP * 0.5 + RIGHT * 1.6)
        sub = T("PPO minus the best team rule, 3 training runs each", size=20, color=GREY_B).next_to(chart, DOWN, buff=0.35)
        show_margin_chart(self, chart)
        self.play(FadeIn(sub))
        self.say("Without the teammate input, PPO lost to the team rules. With it, PPO beat the best team rule on the "
                 "real walk, on all three runs, at both deadlines.")
        self.say("Up to +0.008: the biggest real-walk margin in the whole project. In the simulator it was even larger, "
                 "up to +0.013 at 100 ms.")
        self.say("This makes sense: deciding who should use the shared road, and when, is hard to write as a simple rule, "
                 "but a learner can pick it up from experience.")
        self.clear_all()


class C12_Perception(Chapter):
    def construct(self):
        self.title_card(12, "How accurate are the models really?", "Checking our biggest guess")
        h = self.heading("Our early guess")
        g = VGroup(
            VGroup(T("onboard model", size=30, color=C_ONBOARD), T("75% correct", size=30)).arrange(RIGHT, buff=0.5),
            VGroup(T("edge model", size=30, color=C_OFFLOAD), T("95% correct", size=30)).arrange(RIGHT, buff=0.5),
        ).arrange(DOWN, buff=0.4).shift(UP * 0.8)
        self.play(FadeIn(g))
        self.say("Everything so far assumed the onboard model is right 75% of the time and the edge model 95%. "
                 "That 20-point gap is what makes offloading worth the risk. But it was only a guess.")
        self.clear_all()

        h = self.heading("Making our own camera pictures")
        rng = np.random.default_rng(1)
        frames = VGroup()
        for i, lab in enumerate(["none", "left", "centre", "right"]):
            fr = Rectangle(width=2.4, height=1.8).set_fill(GREY_E, 1).set_stroke(GREY_B, 2)
            floor = Polygon(fr.get_corner(DL), fr.get_corner(DR), fr.get_right() + LEFT * 0.0, fr.get_left()).set_fill(GREY_D, 1).set_stroke(width=0)
            grp = VGroup(fr, floor)
            if lab != "none":
                x = {"left": -0.7, "centre": 0.0, "right": 0.7}[lab]
                ob = Rectangle(width=0.5, height=1.0).set_fill(GREY_B, 1).set_stroke(width=0).move_to(fr.get_center() + RIGHT * x + DOWN * 0.1)
                grp.add(ob)
            t = T(lab, size=22, color=C_NOTE).next_to(fr, DOWN, buff=0.15)
            frames.add(VGroup(grp, t))
        frames.arrange(RIGHT, buff=0.35).shift(UP * 0.5)
        self.play(LaggedStartMap(FadeIn, frames, lag_ratio=0.25), run_time=2)
        self.say("To measure it, we rendered thousands of grey-scale camera pictures (324 by 244 pixels) of obstacles "
                 "in simulated rooms. Each is labelled: no obstacle within 2 metres, or one on the left, centre or right.")
        note = T("Isaac's own camera renderer crashed with our graphics driver,\nso we wrote a simple GPU renderer instead.",
                 size=22, color=GREY_A).shift(DOWN * 1.6)
        self.play(FadeIn(note))
        self.say("Isaac Lab's built-in camera rendering kept crashing with our graphics driver, so we wrote a simpler renderer "
                 "ourselves. Then we trained a small 'onboard-sized' model and a bigger 'edge' model, on normal and harder scenes.")
        self.clear_all()

        h = self.heading("Measured accuracy on new pictures")
        tbl = table([
            ["", "normal scenes", "hard scenes"],
            ["always guess the most common answer", "60.2%", "42.6%"],
            ["onboard-sized model", "93.4%", "84.6%"],
            ["edge model", "95.4%", "89.5%"],
            ["gap (edge − onboard)", "2.0 points", "4.9 points"],
        ], col_w=[5.6, 2.6, 2.6], size=26, row_h=0.75,
            colors=[None, None, [C_ONBOARD, None, None], [C_OFFLOAD, None, None], [C_NOTE, C_NOTE, C_NOTE]]).shift(UP * 0.3)
        self.play(LaggedStartMap(FadeIn, tbl, lag_ratio=0.2), run_time=2)
        self.say("The surprise: the small onboard-sized model was much better than we guessed: 93.4% on normal scenes. "
                 "The gap to the edge model is only 2 points (5 on hard scenes), not 20.")
        self.say("We then reran the apartment experiments with these measured accuracies.")
        self.clear_all()

        h = self.heading("With real accuracies, the stakes shrink")
        chart = margin_chart([
            ("Normal scenes, real walk", 0.001, 0.003, C_GOOD, "+0.001 to +0.003"),
            ("Hard scenes, real walk", -0.0011, 0.0013, GREY_B, "−0.001 to +0.001"),
        ], scale_max=0.006, width=7, row_h=1.0, label_size=24).shift(UP * 0.6 + RIGHT * 1.4)
        sub = T("PPO + RSSI minus the best rule (60 ms)", size=20, color=GREY_B).next_to(chart, DOWN, buff=0.35)
        show_margin_chart(self, chart)
        self.play(FadeIn(sub))
        self.say("When thinking onboard is almost as good as offloading, there is little to gain from offloading cleverly. "
                 "Always thinking onboard is only 0.006 below the best rule on normal scenes.")
        self.say("PPO and the tuned RSSI rule end up practically tied. An honest and useful finding: measure the real accuracy "
                 "gap before deciding whether offloading is worth it.")
        self.clear_all()


class C13_Summary(Chapter):
    def construct(self):
        self.title_card(15, "What we learned")
        h = self.heading("What worked, what didn't")
        tbl = table([
            ["Claim", "Result"],
            ["PPO learns a near-perfect switch from pings (simple sim)", "yes"],
            ["PPO beats a well-tuned rule, one drone, ping only", "no"],
            ["Training on random networks beats re-tuning a rule", "no"],
            ["PPO learns a location-based WiFi map (sim, Fourier features)", "yes (+0.030)"],
            ["...and beats a rule that is given the full map", "no (0.792 vs 0.795)"],
            ["...and survives a zone moved after training", "no (falls to 0.713)"],
            ["Pings miss real slow-downs (ESP32 measurements)", "yes"],
            ["PPO beats rules in many made-up worlds", "yes (+0.013 to +0.02)"],
            ["...and that transfers to the real apartment", "no (too cautious)"],
            ["Apartment-trained PPO + RSSI beats the best rule on the real walk", "yes, small (+0.005)"],
            ["Teammate-aware PPO beats team rules on the real walk (3 drones)", "yes (+0.004 to +0.008)"],
            ["...with the measured camera accuracy", "yes, small (+0.001 to +0.005)"],
            ["...with 5 drones (100 ms)", "yes (+0.022)"],
            ["Onboard vs edge accuracy gap is large", "no (2–5 points)"],
            ["Works on a real flying drone", "not tested yet"],
        ], col_w=[8.6, 3.6], size=20, row_h=0.36,
            colors=[None] + [[None, C_GOOD if r.startswith("yes") else (C_NOTE if r.startswith("not") else C_BAD)] for r in [
                "yes", "no", "no", "yes", "no", "no", "yes", "yes", "no", "yes", "yes", "yes", "yes", "no", "not"]]).next_to(h, DOWN, buff=0.3)
        tbl.set_max_height(4.8)
        rows = tbl[:-1]
        self.play(FadeIn(rows[0]), FadeIn(tbl[-1]))
        self.play(LaggedStartMap(FadeIn, rows[1:], lag_ratio=0.25), run_time=4)
        self.say("Here is the scorecard. Green: supported by our results. Red: tested and not supported. Yellow: not tested yet.")
        self.say("Notice the pattern: learning wins clearly when drones must coordinate over a shared WiFi, and the gain grows "
                 "with team size. It ties where a simple measurement already tells the story, and a learned map alone is fragile.")
        self.clear_all()

        h = self.heading("Five take-aways")
        lessons = [
            ("Calibration beats cleverness.", "A simple rule tuned to the real place is very hard to beat."),
            ("Pings can lie.", "Photo sends went from 12 ms up to 1.4 s while pings stayed at 3 ms. Signal strength is a better clue."),
            ("Learning helps most with coordination.", "Sharing one WiFi: +0.004 to +0.008 with 3 drones, +0.022 with 5. A learned map alone is fragile."),
            ("Generalists can be too careful.", "Training on many made-up worlds made PPO over-cautious in the real, easier apartment."),
            ("Measure before you optimise.", "The real onboard/edge accuracy gap was 2–5 points, not 20, which shrinks the stakes."),
        ]
        rows = VGroup()
        for i, (a, b) in enumerate(lessons):
            rows.add(VGroup(T(str(i + 1), size=34, color=C_NOTE),
                            VGroup(T(a, size=28), T(b, size=21, color=GREY_A)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
                            ).arrange(RIGHT, buff=0.35, aligned_edge=UP))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(h, DOWN, buff=0.4)
        narr = [
            "One: calibration beats cleverness. A simple rule tuned to the real place is very hard to beat.",
            "Two: pings can lie. In the real apartment, sending a photo went from 12 milliseconds up to 1.4 seconds, while the ping stayed at 3 ms.",
            "Three: learning pays off most when drones must coordinate. The more drones share one WiFi, the bigger the gain: plus 0.022 with five drones on the real walk. A learned map alone is fragile: it breaks when the layout changes.",
            "Four: a learner trained on many made-up worlds can become too careful for the real one.",
            "Five: measure before you optimise. The real accuracy gap was much smaller than we assumed.",
        ]
        for r, n in zip(rows, narr):
            self.play(FadeIn(r, shift=RIGHT * 0.2), run_time=0.6)
            self.say(n)
        self.clear_all()

        h = self.heading("What's still missing")
        todo = VGroup(
            T("• Real flights: no drone hardware is available right now,\n   so everything is simulation plus recorded WiFi.", size=26),
            T("• One apartment, one evening, a person walking, not a drone.", size=26),
            T("• Isaac's own camera rendering (blocked by a graphics-driver bug).", size=26),
            T("• Several and mobile ground stations (in progress).", size=26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).next_to(h, DOWN, buff=0.5)
        self.play(LaggedStartMap(FadeIn, todo, lag_ratio=0.3), run_time=2)
        self.say("What is still missing: real flights on real drones, more places and recordings, Isaac's own camera images, "
                 "and stations that are several or that move. Those are the next steps, and already in progress.")
        self.clear_all()

        end = VGroup(
            drone(1.0),
            T("Think for yourself, or ask for help?", size=44),
            T("Measure the real conditions first — then let learning handle what rules can't.", size=28, color=GREY_A),
            T("Sanbaj Ansari  ·  Abhijeet Pandey", size=24, color=GREY_B),
        ).arrange(DOWN, buff=0.45)
        self.play(FadeIn(end[0], scale=0.5), Write(end[1]))
        self.play(FadeIn(end[2]), FadeIn(end[3]))
        self.wait(4)
        self.play(FadeOut(end))
