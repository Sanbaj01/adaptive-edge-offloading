import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from part2_simulators import arena, a2s, ZONES

MOB = os.path.join(HERE, "data", "mobile_results.json")


class C13_StressTests(Chapter):
    def construct(self):
        self.title_card(13, "Stress-testing our results", "Do the wins survive harder questions?")

        # --- check 1: full-map rule
        h = self.heading("Check 1: what if a rule knows the whole WiFi map?")
        self.say("Remember the first clear win in Isaac Lab: PPO with wave features scored 0.792, the best rule 0.762. "
                 "But that rule only knew where the red zones were, not the full WiFi map.")
        chart = bar_chart([
            ("Probe rule", 0.762, C_RULE),
            ("Zone rule", 0.762, C_RULE),
            ("PPO (waves)", 0.792, C_PPO),
            ("Full-map rule", 0.795, C_RULE),
            ("Oracle", 0.796, C_ORACLE),
        ], vmin=0.70, vmax=0.80, height=3.6, width=9).shift(DOWN * 1.6)
        grow_chart(self, chart)
        self.play(FlashAround(chart.values[3]))
        self.say("So we gave a rule the complete map: distance, walls and zones. It scored 0.795, slightly better than PPO, "
                 "and almost as good as the cheating oracle.", t2c={"0.795": C_NOTE})
        self.say("Honest conclusion: PPO did not beat a map. Its real value is that it learned the map by itself, "
                 "from experience, without anyone measuring it first.")
        self.clear_all()

        # --- check 2: moved zone
        h = self.heading("Check 2: move one zone after training")
        center = LEFT * 3.3 + UP * 0.1
        ar = arena(center)
        self.play(FadeIn(VGroup(ar.floor, ar.walls, ar.base, ar.path, ar.zones)))
        old = ar.zones[1]
        new = Circle(radius=2.5 * 0.16).move_to(a2s(9.0, 2.5, center)).set_stroke(C_BAD, 3).set_fill(C_BAD, 0.35)
        arrow = Arrow(old.get_center(), new.get_center(), buff=0.3, fill_color=C_NOTE)
        self.play(GrowArrow(arrow))
        self.play(ReplacementTransform(old.copy(), new), old.animate.set_stroke(GREY_B, 2).set_fill(GREY_B, 0.15))
        self.say("Next we moved one interference zone to a new spot on the route, with the same signal there, "
                 "and tested the trained PPO without retraining it.")
        res = VGroup(
            T("Always onboard   0.750", size=26, color=C_ONBOARD),
            T("Probe rule       0.758", size=26, color=C_RULE),
            T("PPO (old map)    0.713", size=30, color=C_BAD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).shift(RIGHT * 3.6 + UP * 0.5)
        self.play(LaggedStartMap(FadeIn, res, lag_ratio=0.3))
        self.say("PPO kept offloading inside the new zone, because it remembered the old map. It dropped to 0.713, "
                 "worse than never offloading at all. A memorised map breaks when the world changes.",
                 t2c={"0.713": C_BAD})
        self.clear_all()

        # --- check 3: drops on
        h = self.heading("Check 3: switch the hidden slow-downs back on")
        chart = bar_chart([
            ("Always\nonboard", 0.750, C_ONBOARD),
            ("Probe rule", 0.748, C_RULE),
            ("Zone rule", 0.758, C_RULE),
            ("PPO (waves)", 0.7615, C_PPO),
            ("Oracle", 0.789, C_ORACLE),
        ], vmin=0.70, vmax=0.80, height=3.6, width=9).shift(DOWN * 1.6)
        chart.values[3].become(T("0.761–0.762", size=20).next_to(chart.bars[3], UP, buff=0.08))
        grow_chart(self, chart)
        self.say("Earlier, with the random slow-downs on, every learner gave up. With the wave features, "
                 "PPO now keeps a small win: about +0.003 over the best rule, on all three training runs.")
        self.clear_all()

        # --- teams with measured accuracy
        h = self.heading("Teams of 3, with the measured camera accuracy")
        self.say("Our biggest real-data win was teams of 3 sharing one WiFi. But it used the old accuracy guess, 75% versus 95%. "
                 "We re-ran it with the measured accuracies: 93% onboard, 95% at the edge.")
        chart = margin_chart([
            ("Normal scenes, 100 ms", 0.0007, 0.0010, C_GOOD, "+0.0007 to +0.0010"),
            ("Normal scenes, 60 ms", 0.0012, 0.0017, C_GOOD, "+0.0012 to +0.0017"),
            ("Hard scenes, 100 ms", 0.0001, 0.0009, C_GOOD, "+0.0001 to +0.0009"),
            ("Hard scenes, 60 ms", 0.0043, 0.0046, C_GOOD, "+0.0043 to +0.0046"),
        ], scale_max=0.006, width=7, row_h=0.6, label_size=21).shift(UP * 0.2 + RIGHT * 1.6)
        sub = T("PPO with teammate input minus the best team rule, real walk", size=20, color=GREY_B).next_to(chart, DOWN, buff=0.3)
        show_margin_chart(self, chart)
        self.play(FadeIn(sub))
        self.say("PPO still beats every team rule on the real walk, in all four settings. But the margins shrink, "
                 "because thinking onboard is now almost as good. The teammate input helps most with hard scenes and the tight deadline.")
        self.clear_all()

        # --- teams of 5
        h = self.heading("Bigger teams: 5 drones sharing one WiFi")
        drones = VGroup(*[drone(0.32) for _ in range(5)]).arrange(DOWN, buff=0.22).shift(LEFT * 6.0 + UP * 0.4)
        s = server(0.6).shift(LEFT * 3.6 + UP * 0.4)
        lines = VGroup(*[Line(d.get_right(), s.get_left(), stroke_width=2, color=C_OFFLOAD) for d in drones])
        self.play(FadeIn(drones), FadeIn(s), ShowCreation(lines))
        chart = margin_chart([
            ("3 drones", 0.004, 0.008, C_GOOD, "+0.004 to +0.008"),
            ("5 drones", 0.022, 0.023, C_GOOD, "+0.022 to +0.023"),
        ], scale_max=0.03, width=5.5, row_h=1.0, label_size=24).shift(RIGHT * 1.9 + UP * 0.6)
        sub = T("PPO + teammates minus best rule, real walk, 100 ms", size=20, color=GREY_B).next_to(chart, DOWN, buff=0.3)
        show_margin_chart(self, chart)
        self.play(FadeIn(sub))
        self.say("With five drones sharing one WiFi, the road gets crowded and simple rules struggle more. "
                 "PPO with teammate input beat the best rule by +0.022 on the real walk, on all three runs.")
        self.say("That is the largest real-data win of the whole project, about three times the teams-of-three margin. "
                 "At the tight 60 ms deadline, though, it was a tie: with five drones, offloading rarely pays at all.")
        self.say("The pattern is clear: the more the drones have to coordinate, the more learning helps.")
        self.clear_all()


def _mob():
    with open(MOB) as f:
        return json.load(f)


class C14_Mobile(Chapter):
    def construct(self):
        self.title_card(14, "A mobile ground station", "What if the WiFi drives to the drones?")
        m = _mob()

        h = self.heading("Put the WiFi and the edge server on a ground robot")
        center = LEFT * 3.3 + UP * 0.1
        ar = arena(center)
        self.play(FadeIn(VGroup(ar.floor, ar.walls, ar.zones, ar.path)))
        robot = Square(0.32).set_fill(C_OFFLOAD, 1).set_stroke(BLACK, 2).move_to(a2s(1, 15, center))
        rl = T("ground robot\n(WiFi + edge server)", size=18, color=C_OFFLOAD).next_to(robot, UP, buff=0.15)
        self.play(FadeIn(robot), FadeIn(rl))
        self.say("Until now the WiFi base station never moved. Here, a ground robot carries the WiFi access point and the edge server, "
                 "and five drones on patrol share it.")
        dots = VGroup(*[Dot(radius=0.09, color=C_ONBOARD) for _ in range(5)])
        for d, frac in zip(dots, [0.05, 0.25, 0.45, 0.65, 0.85]):
            d.move_to(ar.path.point_from_proportion(frac))
        self.play(FadeIn(dots))
        target = a2s(9, 12, center)
        self.play(robot.animate.move_to(target), rl.animate.next_to(target, UP, buff=0.15), run_time=2)
        expl = VGroup(
            T("Robot: up to 1 m/s, can't pass walls", size=22),
            T("Drones: 1–2 m/s on the patrol", size=22),
            T("WiFi: distance + walls to the robot", size=22),
            T("Link speed from our ESP32 measurement", size=22, color=C_NOTE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).shift(RIGHT * 3.6 + UP * 0.8)
        self.play(LaggedStartMap(FadeIn, expl, lag_ratio=0.3))
        self.say("The robot is slower than the drones and can't drive through walls. The WiFi each drone gets depends on its distance "
                 "to the robot and the walls in between. This part is simulation only: our real recordings had a fixed laptop.")
        self.clear_all()

        h = self.heading("Two ways to use the robot, and two PPOs")
        cards = VGroup(
            card("1. Robot follows by script", "It drives toward the middle of the team. The drones' PPO decides when to offload.", C_RULE, 5.6, 28, 22),
            card("2. Robot driven by its own PPO", "A second PPO learns where to drive for the best team score; then the drone PPO is retrained with it.", C_PPO, 5.6, 28, 22),
        ).arrange(RIGHT, buff=0.5).shift(UP * 0.4)
        for c in cards:
            self.play(FadeIn(c, shift=UP * 0.2))
        self.say("We tried two set-ups. In the first, the robot simply drives toward the middle of the team, and the drones' PPO "
                 "decides when to offload.")
        self.say("In the second, the robot gets its own PPO, which learns where to go to give the team the best connection. "
                 "Then we retrained the drones' PPO with that robot. Two learners working together.")
        self.clear_all()

        h = self.heading("Results (simulation, 5 drones, 100 ms)")
        items = [(lbl, v, col) for lbl, v, col in [
            ("Static\nbest rule", m["static_rule"], C_RULE),
            ("Static\nPPO", m["static_ppo"], C_PPO),
            ("Follow\nbest rule", m["follow_rule"], C_RULE),
            ("Follow\nPPO", m["follow_ppo"], C_PPO),
            ("PPO robot\n+ PPO drones", m["stppo_ppo"], C_PPO),
            ("Oracle\n(follow)", m["follow_oracle"], C_ORACLE),
        ]]
        lo = min(v for _, v, _ in items) - 0.03
        chart = bar_chart(items, vmin=round(lo, 2), vmax=max(v for _, v, _ in items) + 0.01, height=3.6, width=11,
                          label_size=18).shift(DOWN * 1.6)
        grow_chart(self, chart)
        for line in m["narration"]:
            self.say(line)
        self.clear_all()
