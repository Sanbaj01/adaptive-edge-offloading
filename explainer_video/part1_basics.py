import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


class C00_Intro(Chapter):
    def construct(self):
        d = drone(1.3).shift(LEFT * 3.5 + UP * 0.6)
        s = server(1.1).shift(RIGHT * 3.5 + UP * 0.6)
        w = wifi(1.0).move_to(UP * 0.9)
        q = T("?", size=70, color=C_NOTE).next_to(w, DOWN, buff=0.25)
        self.play(FadeIn(d, shift=RIGHT), FadeIn(s, shift=LEFT))
        self.play(FadeIn(w), Write(q))
        title = T("Think for yourself, or ask for help?", size=50).to_edge(UP, buff=0.6)
        sub = T("Adaptive edge offloading for small drones — the whole project, step by step",
                size=26, color=GREY_A).next_to(title, DOWN, buff=0.25)
        self.play(Write(title), FadeIn(sub))
        team = T("Sanbaj Ansari  ·  Abhijeet Pandey", size=26, color=GREY_B).shift(DOWN * 1.4)
        self.play(FadeIn(team))
        self.say("This video explains our project from scratch. No background in drones, "
                 "networks or machine learning is needed.")
        self.say("We will go through every step we took, what we built, what worked, "
                 "and — just as important — what did not work.")
        self.clear_all()

        h = self.heading("What's in this video")
        items = [
            ("1", "The problem: a tiny drone with a tiny brain"),
            ("2", "How we keep score"),
            ("3", "The contestants: simple rules, a cheater, and a learner"),
            ("4", "What reinforcement learning and PPO are"),
            ("5", "How we make sure the tests are fair"),
            ("6", "Stage 1: a simple simulator"),
            ("7", "Stage 2: a 3D physics simulator (Isaac Lab)"),
            ("8", "Measuring real WiFi with a $5 chip"),
            ("9", "Replaying the real WiFi, and generated worlds"),
            ("10", "The real apartment rebuilt in Isaac Lab"),
            ("11", "Teams of drones sharing one WiFi"),
            ("12", "Measuring real camera accuracy"),
            ("13", "Stress-testing our results, and bigger teams"),
            ("14", "A mobile ground station (two PPOs)"),
            ("15", "What we learned"),
        ]
        rows = VGroup(*[
            VGroup(T(n, size=24, color=C_NOTE), T(txt, size=24)).arrange(RIGHT, buff=0.3)
            for n, txt in items
        ])
        for r in rows:
            r[0].set_width(r[0].get_width())
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(h, DOWN, buff=0.25)
        rows.set_max_height(5.6)
        self.play(LaggedStartMap(FadeIn, rows, lag_ratio=0.12), run_time=3)
        self.say("Here is the plan. We start with the basic ideas, then follow the project in the order we actually did it.")
        self.clear_all()


class C01_Problem(Chapter):
    def construct(self):
        self.title_card(1, "The problem", "A tiny drone with a tiny brain")

        d = drone(1.6).shift(LEFT * 4 + UP * 0.8)
        lab = T("Crazyflie nano-drone\n(fits in your palm)", size=24, color=GREY_A).next_to(d, DOWN, buff=0.3)
        self.play(FadeIn(d, scale=0.5), FadeIn(lab))
        self.say("Our drone is a Crazyflie: a tiny quadcopter, about the size of your palm.")
        c = chip("tiny\nchip").shift(LEFT * 0.5 + UP * 0.8)
        arrow = Arrow(d.get_right(), c.get_left(), buff=0.2)
        self.play(GrowArrow(arrow), FadeIn(c))
        self.say("Because it is so small, it can only carry a very small, weak computer chip. "
                 "Think of it as a calculator, not a laptop.")

        # The camera task
        ph = photo(1.6).shift(RIGHT * 3.6 + UP * 0.8)
        self.play(FadeIn(ph, shift=LEFT))
        qs = T("Is there an obstacle?\nIf yes: left, centre or right?", size=24, color=C_NOTE).next_to(ph, DOWN, buff=0.3)
        self.play(Write(qs))
        self.say("The drone has a camera. Many times every second it must look at the picture and answer: "
                 "is something in my way, and if so, where?", t2c={"is something in my way": C_NOTE})
        self.say("We assume it gets 10 pictures per second, so it has 100 milliseconds per picture. "
                 "One millisecond (ms) is one thousandth of a second.")
        self.clear_all()

        # Two options
        h = self.heading("Each picture, the drone has two choices")
        d2 = drone(0.9).shift(LEFT * 5.2 + UP * 0.3)
        optA = card("A. Think onboard", "Run a small model on the drone's own chip. Fast (about 35 ms) "
                    "but less accurate (we first assumed 75% correct).", color=C_ONBOARD, width=4.6)
        optB = card("B. Offload", "Send the picture over WiFi to a powerful computer nearby (the 'edge server'). "
                    "More accurate (about 95%), but the answer must travel back.", color=C_OFFLOAD, width=4.6)
        optA.shift(LEFT * 1.6 + UP * 0.3)
        optB.shift(RIGHT * 3.6 + UP * 0.3)
        self.play(FadeIn(d2), FadeIn(optA, shift=UP * 0.2))
        self.say("Option A: think onboard. The drone runs a small, simple model itself. It is quick, "
                 "but makes more mistakes.", t2c={"Option A": C_ONBOARD})
        self.play(FadeIn(optB, shift=UP * 0.2))
        self.say("Option B: offload. Send the picture over WiFi to a strong computer, called an edge server, "
                 "which runs a big, accurate model and sends the answer back.", t2c={"Option B": C_OFFLOAD})
        self.say("'Offloading' just means handing work to another computer. That word is in our project title.")
        self.clear_all()

        # Analogy
        h = self.heading("An everyday comparison")
        a = T("You are in a timed quiz.", size=30).shift(UP * 1.6)
        b1 = T("Solve it in your head:  quick, sometimes wrong", size=28, color=C_ONBOARD).shift(UP * 0.6)
        b2 = T("Text a smart friend:  usually right...", size=28, color=C_OFFLOAD).shift(DOWN * 0.2)
        b3 = T("...but if their signal is bad, the answer arrives after the quiz ended", size=28, color=C_BAD).shift(DOWN * 1.0)
        self.play(FadeIn(a))
        self.play(FadeIn(b1, shift=RIGHT * 0.3))
        self.play(FadeIn(b2, shift=RIGHT * 0.3))
        self.play(FadeIn(b3, shift=RIGHT * 0.3))
        self.say("It is like a timed quiz. You can answer in your head, or text a clever friend. "
                 "The friend is better, unless the message is slow. A late answer is worth nothing.")
        self.clear_all()

        # Latency bars
        h = self.heading("Where the time goes (deadline = 100 ms)")
        scale = 0.06
        origin = LEFT * 5.0
        rows = [
            ("Onboard", [(35, C_ONBOARD, "think 35")]),
            ("Offload, good WiFi", [(8, GREY_B, ""), (28, C_OFFLOAD, "WiFi 28"), (12, TEAL_B, "")]),
            ("Offload, weak WiFi", [(8, GREY_B, ""), (77, C_OFFLOAD, "WiFi 77"), (12, TEAL_B, "")]),
            ("Offload, bad WiFi", [(8, GREY_B, ""), (150, C_OFFLOAD, "WiFi 150 ms"), (12, TEAL_B, "")]),
        ]
        dl_x = origin[0] + 100 * scale
        deadline = DashedLine([dl_x, 2.2, 0], [dl_x, -2.3, 0], color=C_BAD)
        dl_lab = T("deadline 100 ms", size=22, color=C_BAD).next_to(deadline, UP, buff=0.1)
        self.play(ShowCreation(deadline), FadeIn(dl_lab))
        bars = VGroup()
        for i, (name, segs) in enumerate(rows):
            y = 1.5 - i * 1.0
            b = latency_bar(segs, ms_scale=scale).shift(origin + UP * y)
            nm = T(name, size=22, color=GREY_A).next_to(b, UP, buff=0.08).align_to(b, LEFT)
            total = sum(s[0] for s in segs)
            ok = total <= 100
            res = T(f"{total} ms  " + ("on time" if ok else "LATE"), size=22,
                    color=C_GOOD if ok else C_BAD).next_to(b, RIGHT, buff=0.2)
            bars.add(VGroup(b, nm, res))
        legend = VGroup(
            VGroup(Square(0.25).set_fill(GREY_B, 1).set_stroke(width=0), T("prepare photo 8 ms", size=18)).arrange(RIGHT, buff=0.1),
            VGroup(Square(0.25).set_fill(C_OFFLOAD, 1).set_stroke(width=0), T("WiFi there and back", size=18)).arrange(RIGHT, buff=0.1),
            VGroup(Square(0.25).set_fill(TEAL_B, 1).set_stroke(width=0), T("big model 12 ms", size=18)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.5).to_edge(DOWN, buff=1.5)
        self.play(FadeIn(legend))
        for k, b in enumerate(bars):
            self.play(FadeIn(b[1]), GrowFromEdge(b[0], LEFT), run_time=0.8)
            self.play(FadeIn(b[2]))
            if k == 0:
                self.say("Thinking onboard always takes about 35 ms, so it is always on time.")
            elif k == 1:
                self.say("Offloading adds up three parts: preparing the photo, sending it over WiFi and back, "
                         "and running the big model. With good WiFi that is about 48 ms: on time.")
            elif k == 2:
                self.say("When the WiFi gets weaker, sending the photo takes longer. Here it just about makes it.")
            else:
                self.say("When the WiFi is bad, the answer comes back too late. A late answer is useless, "
                         "because the drone has already moved on.", t2c={"too late": C_BAD})
        self.clear_all()

        q = T("So, for every single picture:", size=34).shift(UP * 1.0)
        q2 = T("think onboard, or offload?", size=50, t2c={"onboard": C_ONBOARD, "offload": C_OFFLOAD})
        q3 = T("The right answer depends on how good the WiFi is right now —\nand the drone cannot see that directly.",
               size=28, color=GREY_A).shift(DOWN * 1.3)
        self.play(FadeIn(q))
        self.play(Write(q2))
        self.play(FadeIn(q3))
        self.say("That is the whole project: a decision maker that, for each picture, picks onboard or offload, "
                 "without knowing exactly how good the WiFi is at that moment.")
        self.clear_all()


class C02_Score(Chapter):
    def construct(self):
        self.title_card(2, "How we keep score")
        h = self.heading("Points for every picture (every 'tick')")
        rows = VGroup(
            VGroup(T("+1", size=44, color=C_GOOD), T("answer on time AND correct", size=30)).arrange(RIGHT, buff=0.5),
            VGroup(T(" 0", size=44, color=GREY_B), T("on time, but wrong", size=30)).arrange(RIGHT, buff=0.5),
            VGroup(T("−1", size=44, color=C_BAD), T("too late, or the photo got lost on the way", size=30)).arrange(RIGHT, buff=0.5),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).shift(UP * 0.5)
        self.play(LaggedStartMap(FadeIn, rows, lag_ratio=0.4), run_time=2)
        self.say("Each picture is one 'tick'. A correct answer on time earns +1 point. A wrong answer on time earns 0. "
                 "A late or lost answer costs −1, because it is dangerous.")
        self.say("We fly for 200 ticks (20 seconds), many times, and report the average points per tick. "
                 "That single number is the score you will see in every chart.")
        self.clear_all()

        h = self.heading("What the score means")
        nl = NumberLine(x_range=(0.6, 1.0, 0.05), width=11, include_numbers=False, color=GREY_B).shift(DOWN * 0.2)
        nums = VGroup(*[T(f"{v:.2f}", size=20, color=GREY_B).next_to(nl.n2p(v), DOWN, buff=0.2)
                        for v in np.arange(0.6, 1.0001, 0.05)])
        self.play(ShowCreation(nl), FadeIn(nums))

        def mark(v, text, col, up=True):
            p = nl.n2p(v)
            dot = Dot(p, color=col, radius=0.1)
            t = T(text, size=22, color=col)
            t.next_to(dot, UP if up else DOWN, buff=0.6 if up else 0.7)
            ln = Line(dot.get_center(), t.get_bottom() if up else t.get_top(), color=col, stroke_width=2)
            return VGroup(dot, ln, t)

        m1 = mark(0.75, "always think onboard\n≈ 0.75 (the floor)", C_ONBOARD)
        self.play(FadeIn(m1, shift=UP * 0.2))
        self.say("If the drone always thinks onboard, it is always on time and right 75% of the time: "
                 "a score of about 0.75. Anything worse than that is pointless.", t2c={"0.75": C_ONBOARD})
        m2 = mark(0.95, "perfect WiFi, always offload\n≈ 0.95 (the ceiling)", C_OFFLOAD)
        self.play(FadeIn(m2, shift=UP * 0.2))
        self.say("With perfect WiFi, always offloading would give about 0.95, because the big model is right 95% of the time.",
                 t2c={"0.95": C_OFFLOAD})
        self.say("Real WiFi is somewhere in between, so a good decision maker lands between 0.75 and 0.95. "
                 "Differences can be small: a gain of 0.01 means one more good answer every 100 pictures.")
        self.clear_all()


class C03_Contestants(Chapter):
    def construct(self):
        self.title_card(3, "The contestants", "Who makes the onboard-or-offload decision?")

        # What the drone can measure
        h = self.heading("First: what can the drone actually measure?")
        d = drone(0.9).shift(LEFT * 5 + UP * 0.6)
        s = server(0.8).shift(RIGHT * 5 + UP * 0.6)
        self.play(FadeIn(d), FadeIn(s))
        ping = Dot(color=C_NOTE, radius=0.12).move_to(d.get_right())
        lab = T("ping", size=24, color=C_NOTE).next_to(ping, UP)
        self.play(FadeIn(ping), FadeIn(lab))
        self.play(ping.animate.move_to(s.get_left()), lab.animate.next_to(s.get_left(), UP + LEFT * 0.2), run_time=1.2)
        self.play(ping.animate.move_to(d.get_right()), lab.animate.next_to(d.get_right(), UP + RIGHT * 0.2), run_time=1.2)
        self.say("A 'ping' is a tiny message: 'are you there?'. The time it takes to come back tells you "
                 "something about the WiFi. It costs almost nothing to send.", t2c={"ping": C_NOTE})
        self.play(FadeOut(ping), FadeOut(lab))
        bars = VGroup(*[Rectangle(width=0.3, height=0.3 + 0.3 * i).set_fill(GREEN_B if i < 3 else GREY_D, 1).set_stroke(width=0)
                        for i in range(4)]).arrange(RIGHT, buff=0.08, aligned_edge=DOWN).shift(UP * 0.6)
        rssi = T("signal strength (RSSI)\n−40 dBm = strong   ·   −80 dBm = weak", size=22).next_to(bars, DOWN, buff=0.3)
        self.play(FadeIn(bars), FadeIn(rssi))
        self.say("The WiFi chip also reports signal strength, called RSSI, the same thing as the bars on your phone. "
                 "It is measured in dBm: closer to zero is stronger, so −40 is strong and −80 is weak.")
        mem = T("and: how long its last offloaded photo took", size=24, color=C_OFFLOAD).shift(DOWN * 1.5)
        self.play(FadeIn(mem))
        self.say("And it remembers how long its own last offload took. That is all it gets. "
                 "It never sees the true WiFi speed directly.")
        self.clear_all()

        h = self.heading("The contestants")
        cards = [
            card("Always onboard", "Never offloads. Safe but never great. Score ≈ 0.75.", C_ONBOARD, 3.9),
            card("Always offload", "Always sends the photo. Great on good WiFi, terrible on bad WiFi.", C_OFFLOAD, 3.9),
            card("Ping rule", "Offload only if the ping came back quickly (below a tuned cutoff).", C_RULE, 3.9),
            card("Probe rule", "Offload if the ping is fine AND the last offload was fast. After a slow one, "
                 "stay onboard a while, then test again.", C_RULE, 3.9),
            card("Oracle (cheater)", "Secretly knows the true WiFi state. Not possible in real life: "
                 "it shows the best score anyone could get.", C_ORACLE, 3.9),
            card("PPO (learner)", "A small neural network that learns its own decision rule by trial and error.", C_PPO, 3.9),
        ]
        grid = VGroup(*cards).arrange_in_grid(2, 3, buff=0.3).next_to(h, DOWN, buff=0.3)
        grid.set_max_height(5.4)
        texts = [
            "Two simple baselines: always think onboard, or always offload. Every method should beat both.",
            None,
            "The ping rule: if the last ping was quick, offload; otherwise think onboard. "
            "The cutoff number is tuned to work best.",
            "The probe rule is the strongest hand-written rule we found. It also checks how long the last "
            "offload took, and after a slow one it waits a bit, then tries again, like testing the water.",
            "The oracle is a cheater: it can see the true WiFi state. No real drone can do this. "
            "It tells us the best possible score, so we know how much room is left.",
            "And the learner: PPO, a neural network trained with reinforcement learning. "
            "The whole question of the project is: can the learner beat the best hand-written rule?",
        ]
        for c, txt in zip(cards, texts):
            self.play(FadeIn(c, shift=UP * 0.2), run_time=0.6)
            if txt:
                self.say(txt)
        self.say("Later we add two more rules when we have new information: an RSSI rule (offload if the signal "
                 "is strong enough) and a map rule (never offload at places known to be bad).")
        self.clear_all()


class C04_RL(Chapter):
    def construct(self):
        self.title_card(4, "What is reinforcement learning?", "And what is PPO?")
        h = self.heading("Learning by trial and error")
        agent = card("Decision maker", "(the 'agent')", C_PPO, 3.4).shift(LEFT * 3.5 + UP * 0.3)
        env = card("The world", "(drone, WiFi, server)", GREY_B, 3.4).shift(RIGHT * 3.5 + UP * 0.3)
        self.play(FadeIn(agent), FadeIn(env))
        a1 = Arrow(agent.get_top() + RIGHT * 0.5, env.get_top() + LEFT * 0.5, path_arc=-0.6, buff=0.15, fill_color=C_OFFLOAD)
        t1 = T("action: onboard or offload", size=22, color=C_OFFLOAD).next_to(a1, UP, buff=0.1)
        a2 = Arrow(env.get_bottom() + LEFT * 0.5, agent.get_bottom() + RIGHT * 0.5, path_arc=-0.6, buff=0.15, fill_color=C_NOTE)
        t2 = T("what it sees next (ping, RSSI, ...) + points earned", size=22, color=C_NOTE).next_to(a2, DOWN, buff=0.1)
        self.play(GrowArrow(a1), FadeIn(t1))
        self.say("Reinforcement learning, or RL, is learning by trial and error. The decision maker picks an action.")
        self.play(GrowArrow(a2), FadeIn(t2))
        self.say("The world answers with what happens next and how many points that action earned. "
                 "Over millions of tries, it does more of what earned points and less of what lost them.")
        self.say("It is like training a dog with treats: nobody explains the rule, the dog figures it out from rewards.")
        self.clear_all()

        h = self.heading("The 'brain' is a small neural network")
        ins = ["latest ping", "average ping", "lost packets", "last offload time", "time since last offload", "time to spare"]
        in_nodes = VGroup(*[Circle(radius=0.16).set_stroke(C_NOTE, 2).set_fill(C_NOTE, 0.3) for _ in ins]).arrange(DOWN, buff=0.28)
        in_nodes.shift(LEFT * 3)
        in_labels = VGroup(*[T(t, size=18, color=GREY_A).next_to(n, LEFT, buff=0.2) for t, n in zip(ins, in_nodes)])
        hid1 = VGroup(*[Circle(radius=0.12).set_stroke(GREY_B, 2) for _ in range(8)]).arrange(DOWN, buff=0.18).shift(LEFT * 0.8)
        hid2 = VGroup(*[Circle(radius=0.12).set_stroke(GREY_B, 2) for _ in range(8)]).arrange(DOWN, buff=0.18).shift(RIGHT * 1.2)
        outs = VGroup(Circle(radius=0.22).set_stroke(C_ONBOARD, 3).set_fill(C_ONBOARD, 0.3),
                      Circle(radius=0.22).set_stroke(C_OFFLOAD, 3).set_fill(C_OFFLOAD, 0.3)).arrange(DOWN, buff=1.0).shift(RIGHT * 3.4)
        out_labels = VGroup(T("onboard", size=22, color=C_ONBOARD).next_to(outs[0], RIGHT),
                            T("offload", size=22, color=C_OFFLOAD).next_to(outs[1], RIGHT))
        edges = VGroup()
        for A, B in [(in_nodes, hid1), (hid1, hid2), (hid2, outs)]:
            for a in A:
                for b in B:
                    edges.add(Line(a.get_center(), b.get_center(), stroke_width=0.6, color=GREY_D))
        net = VGroup(edges, in_nodes, hid1, hid2, outs).shift(UP * 0.4)
        in_labels.shift(UP * 0.4)
        out_labels.shift(UP * 0.4)
        hl = T("64 + 64 hidden units\n(8 drawn)", size=18, color=GREY_B).next_to(VGroup(hid1, hid2), DOWN, buff=0.15)
        self.play(LaggedStartMap(FadeIn, in_nodes), FadeIn(in_labels))
        self.say("The decision maker is a small neural network. Numbers go in on the left: what the drone measured.")
        self.play(ShowCreation(edges), FadeIn(hid1), FadeIn(hid2), FadeIn(hl), run_time=2)
        self.play(FadeIn(outs), FadeIn(out_labels))
        self.say("They pass through two layers of 64 simple units, and come out as two numbers: "
                 "how much it prefers onboard, and how much it prefers offload.")
        self.say("Learning means slowly adjusting the strengths of all these connections, so that the preferred "
                 "action is the one that tends to earn more points.")
        self.clear_all()

        h = self.heading("PPO: learn in small, safe steps")
        name = T("PPO = Proximal Policy Optimization", size=34, t2c={"Proximal": C_NOTE, "Policy": C_PPO}).shift(UP * 1.8)
        self.play(Write(name))
        expl = VGroup(
            T("policy = the decision rule (here: the neural network)", size=26),
            T("proximal = 'nearby': each update may only change the policy a little", size=26),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).shift(UP * 0.6)
        self.play(FadeIn(expl))
        # small steps vs big jump on a hill
        axes = Axes(x_range=(0, 10, 1), y_range=(0, 5, 1), width=6, height=2.2, axis_config={"include_tip": False, "include_ticks": False})
        axes.shift(DOWN * 1.4)
        curve = axes.get_graph(lambda x: 1 + 3 * np.exp(-((x - 6.5) ** 2) / 4), color=C_PPO)
        steps = VGroup()
        xs = [1.5, 2.5, 3.4, 4.3, 5.1, 5.8, 6.4]
        for x in xs:
            steps.add(Dot(axes.c2p(x, 1 + 3 * np.exp(-((x - 6.5) ** 2) / 4)), color=WHITE, radius=0.07))
        yl = T("score", size=18, color=GREY_B).next_to(axes, LEFT, buff=0.1)
        self.play(ShowCreation(axes), ShowCreation(curve), FadeIn(yl))
        self.play(LaggedStartMap(FadeIn, steps, lag_ratio=0.3), run_time=2)
        self.say("PPO is a popular, reliable recipe for RL. Its key idea: improve the policy a little at a time, "
                 "never jumping too far from what already works, so learning does not suddenly fall apart.")
        self.say("We trained PPO with standard libraries (Stable-Baselines3 and SKRL). Training is a few minutes "
                 "on a laptop, using thousands of simulated flights.")
        self.clear_all()


class C05_FairTest(Chapter):
    def construct(self):
        self.title_card(5, "Keeping the tests fair", "Because it is easy to fool yourself")
        h = self.heading("Five habits we used for every result")
        items = [
            ("Separate practice and exam", "Rules are tuned and PPO is trained on different random flights than the ones used for testing."),
            ("Same flights for everyone", "Every method is tested on exactly the same flights and the same random luck, so we compare like with like (a 'paired' comparison)."),
            ("Error bars", "We report a 95% confidence interval: the range the true difference very likely lies in."),
            ("Three training runs", "PPO is trained 3 times from different random starts ('seeds'). A win must hold on all 3, not one lucky run."),
            ("Sanity checks", "Nothing may beat the cheating oracle; the two simple baselines must bracket the results; and a separate test checks whether the inputs even contain a useful signal."),
        ]
        rows = VGroup()
        for i, (t, b) in enumerate(items):
            num = T(str(i + 1), size=30, color=C_NOTE)
            tt = T(t, size=26, color=WHITE)
            bb = T("\n".join(textwrap.wrap(b, 70)), size=20, color=GREY_A)
            txt = VGroup(tt, bb).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            rows.add(VGroup(num, txt).arrange(RIGHT, buff=0.35, aligned_edge=UP))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.22).next_to(h, DOWN, buff=0.3)
        rows.set_max_height(5.2)
        narr = [
            "First, practice and exam are kept apart. Rules are tuned on one set of random flights, and everything is tested on another.",
            "Second, every method faces exactly the same flights with the same random luck. Then a difference in score is caused by the method, not by luck.",
            "Third, every comparison comes with error bars: a 95% confidence interval for the difference.",
            "Fourth, PPO is trained three separate times. We only call it a win if all three runs win.",
            "Fifth, sanity checks: if anything beat the cheating oracle, we would know the simulation had a bug.",
        ]
        for r, n in zip(rows, narr):
            self.play(FadeIn(r, shift=RIGHT * 0.2), run_time=0.6)
            self.say(n)
        self.say("These habits matter because many of the differences you will see are small, around 0.005, "
                 "and we only want to claim what really holds up.")
        self.clear_all()
